#  ------------------------------------------------------------------------------------------
#  Model Loader 模块
#  功能: 统一加载 ModelScope/HuggingFace 模型，分割为 Client/Server 子模型
#  ------------------------------------------------------------------------------------------

"""
Model Loader 模块

职责:
1. 从 ModelScope 或 HuggingFace 加载预训练模型
2. 应用 LoRA 微调适配器
3. 分割模型为 Client 子模型 (前 N 层) 和 Server 子模型 (后 N 层)
4. 提供 LoRA 状态字典的提取和加载接口

支持模型:
- GPT-2 (使用 splitmodel.py)
- LLaMA 系列 (使用 PEFT)
- Qwen 系列 (使用 PEFT)
"""

import os
import sys
from typing import Dict, Optional, Tuple, Any
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _unwrap_base_model(model: nn.Module) -> nn.Module:
    """
    Unwrap a PEFT / LoRA model to get the underlying CausalLM model.

    For PeftModelForCausalLM wrapping AutoModelForCausalLM (Qwen3 / LLaMA / etc.):
        PeftModel
          └─ base_model: LoraModel
               └─ model: Qwen3ForCausalLM    ← 1st unwrap
                    └─ model: Qwen3Model      ← 2nd unwrap (contains layers, embed_tokens, rotary_emb)

    For PeftModel wrapping AutoModel (no causal head):
        PeftModel
          └─ base_model: LoraModel
               └─ model: Qwen3Model          ← 1st unwrap is enough

    For non-PEFT models or GPT-2 style:
        Qwen3ForCausalLM / GPT2LMModel       ← returned as-is

    The returned object must have one of:
    - 'model' + 'lm_head' (Qwen3ForCausalLM / LlamaForCausalLM)
    - 'transformer' + 'lm_head' (GPT-2 style)
    """
    if not hasattr(model, 'base_model') or not hasattr(model.base_model, 'model'):
        return model

    layer1 = model.base_model.model  # Qwen3ForCausalLM / LlamaForCausalLM / Qwen3Model

    # Check if layer1 already looks like a CausalLM model (has lm_head directly)
    if hasattr(layer1, 'lm_head'):
        return layer1

    # Check if layer1 has a nested 'model' that is the actual CausalLM model.
    # This handles: PeftModel → LoraModel → Qwen3ForCausalLM → Qwen3Model → layers/embed_tokens/rotary_emb
    # (AutoModelForCausalLM wraps a Qwen3Model inside Qwen3ForCausalLM)
    if hasattr(layer1, 'model') and hasattr(layer1.model, 'lm_head'):
        return layer1

    return layer1


def _prepare_4d_causal_mask(
    hidden_states: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Build an additive 4-D causal attention mask.

    Shape: [batch, 1, seq_len, seq_len]
      0      → attend
      -inf   → masked (future positions or padding)

    Args:
        hidden_states:     [batch, seq_len, hidden_dim]
        attention_mask_2d: [batch, seq_len], 1=real token, 0=padding (optional)
    """
    batch_size, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype
    min_val = torch.finfo(dtype).min

    # Upper-triangle causal mask: mask future tokens
    causal = torch.triu(
        torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype),
        diagonal=1
    )
    causal = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)

    if attention_mask_2d is not None:
        # Convert [batch, seq_len] padding mask to additive [batch, 1, 1, seq_len]
        pad = (1.0 - attention_mask_2d.float()).to(dtype) * min_val
        causal = causal + pad.unsqueeze(1).unsqueeze(2)

    return causal


def detect_model_architecture(model_name: str, config: Any) -> str:
    """
    检测模型架构类型

    Args:
        model_name: 模型名称
        config: 模型配置对象

    Returns:
        架构类型字符串: 'gpt2', 'llama', 'qwen', 'baichuan', 'chatglm', 'unknown'
    """
    # 优先使用 config.model_type
    if hasattr(config, 'model_type'):
        model_type = config.model_type.lower()
        if 'gpt2' in model_type or 'gpt' in model_type:
            return 'gpt2'
        elif 'llama' in model_type:
            return 'llama'
        elif 'qwen' in model_type:
            return 'qwen'
        elif 'baichuan' in model_type:
            return 'baichuan'
        elif 'chatglm' in model_type or 'glm' in model_type:
            return 'chatglm'

    # 回退到模型名称检测
    model_lower = model_name.lower()
    if 'gpt2' in model_lower:
        return 'gpt2'
    elif 'llama' in model_lower:
        return 'llama'
    elif 'qwen' in model_lower:
        return 'qwen'
    elif 'baichuan' in model_lower:
        return 'baichuan'
    elif 'chatglm' in model_lower or 'glm' in model_lower:
        return 'chatglm'

    return 'unknown'


def get_lora_target_modules(architecture: str) -> list:
    """
    根据模型架构获取 LoRA 目标模块

    Args:
        architecture: 模型架构类型

    Returns:
        LoRA 目标模块列表
    """
    lora_targets = {
        'gpt2': ['c_attn', 'c_proj', 'c_fc'],  # GPT-2 专用模块名
        'llama': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
        'qwen': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
        'baichuan': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
        'chatglm': ['query_key_value', 'dense'],
    }
    return lora_targets.get(architecture, ['q_proj', 'v_proj'])


def load_model_from_modelscope(
    model_name: str,
    torch_dtype: torch.dtype = torch.float32,
    device: str = 'cpu',
) -> Tuple[Any, Any]:
    """
    从 ModelScope / HuggingFace 加载模型和 Tokenizer。

    使用 modelscope.AutoModelForCausalLM / AutoTokenizer，
    与 HuggingFace transformers API 兼容，无需 snapshot_download。

    设备策略：
    - GPU (cuda): 使用 device_map='cuda:0' 直接加载到 GPU，避免 RAM/页面文件溢出
    - CPU: 使用 device_map='cpu'（保守路径，但 Qwen3-0.6B 全量加载可能 OOM）

    分割后的 ClientSubModel / ServerSubModel 会在提取完成后自行 .to(device)。

    Args:
        model_name:  ModelScope 模型 ID，例如 "Qwen/Qwen3-0.6B"
        torch_dtype: 模型权重精度
        device:      目标设备，'cuda'/'cuda:0' 等 或 'cpu'

    Returns:
        (model, tokenizer) 元组
    """
    try:
        from modelscope import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError(
            "modelscope is not installed. "
            "Please run: pip install modelscope"
        )

    # Qwen3 (and other recent models) require transformers >= 4.51.0.
    # Raise early with a clear message so users know what to upgrade.
    try:
        import transformers as _tf
        _ver = tuple(int(x) for x in _tf.__version__.split('.')[:2])
        if _ver < (4, 51):
            raise RuntimeError(
                f"\n{'='*60}\n"
                f"transformers {_tf.__version__} is too old.\n"
                f"Qwen3 and other recent models require transformers >= 4.51.0.\n"
                f"Please run:  pip install 'transformers>=4.51.0'\n"
                f"{'='*60}"
            )
    except (ImportError, ValueError):
        pass  # transformers not installed or version string unparseable — let it fail naturally

    logger.info(f"Loading model from ModelScope: {model_name} ...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 设备映射策略：
    # - GPU: 直接加载到 GPU（避免 RAM/页面文件溢出）；PeftModel 本身的 hooks
    #   会在 get_peft_model() 时自动跟随 base model 的设备
    # - CPU: 使用 device_map='cpu'（Qwen3 等大模型全量加载可能 OOM）
    _is_cuda = device and device.startswith('cuda')
    _device_map = device if _is_cuda else 'cpu'
    logger.info(f"Model loading: device_map='{_device_map}', dtype={torch_dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=_device_map,
        trust_remote_code=True
    )

    logger.info(f"Model loaded from ModelScope: {model_name}")
    return model, tokenizer


def load_full_model(
    model_name: str,
    lora_rank: int = 8,
    lora_alpha: int = 128,
    lora_dropout: float = 0.0,
    device: str = 'cpu',
) -> Tuple[nn.Module, Any]:
    """
    从 ModelScope 加载完整的预训练模型并应用 LoRA

    Args:
        model_name:   ModelScope 模型 ID，例如 "Qwen/Qwen3-0.6B"
        lora_rank:    LoRA 秩
        lora_alpha:   LoRA alpha 参数
        lora_dropout: LoRA dropout 率
        device:       目标设备

    Returns:
        (model, tokenizer) 元组，非 GPT-2 模型已应用 LoRA
    """
    from peft import LoraConfig, get_peft_model

    torch_dtype = torch.float16 if device != 'cpu' else torch.float32
    model, tokenizer = load_model_from_modelscope(
        model_name, torch_dtype=torch_dtype, device=device
    )

    # 检测架构
    architecture = detect_model_architecture(model_name, model.config)
    logger.info(f"Detected model architecture: {architecture}")

    # 获取 LoRA 目标模块
    target_modules = get_lora_target_modules(architecture)

    # 如果是 GPT-2 且存在 splitmodel.py，使用旧路径
    if architecture == 'gpt2':
        try:
            # 尝试使用 splitmodel.py (保持向后兼容)
            return model, tokenizer
        except Exception as e:
            logger.warning(f"Failed to use splitmodel: {e}, falling back to PEFT")

    # 应用 LoRA (非 GPT-2 模型)
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias='none',
        task_type='CAUSAL_LM'
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


class ClientSubModel(nn.Module):
    """
    客户端子模型封装

    包含前 N 层 Transformer 和 Embedding 层
    """

    def __init__(
        self,
        base_model: nn.Module,
        cut_layer: int,
        architecture: str
    ):
        """
        初始化客户端子模型

        Args:
            base_model: 基础模型
            cut_layer: 切割层数
            architecture: 模型架构
        """
        super().__init__()
        self.cut_layer = cut_layer
        self.architecture = architecture
        self.base_model = base_model

        # 根据架构提取客户端层
        if architecture == 'gpt2':
            self._init_gpt2_client(base_model, cut_layer)
        if architecture in ['llama', 'qwen', 'baichuan']:
            self._init_hf_client(base_model, cut_layer)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

    def _init_gpt2_client(self, base_model: nn.Module, cut_layer: int):
        """GPT-2 客户端初始化"""
        # 提取 embedding 层
        if hasattr(base_model, 'transformer'):
            self.wte = base_model.transformer.wte
            self.wpe = base_model.transformer.wpe
            self.drop = base_model.transformer.drop
            # 提取前 cut_layer 层
            self.h = nn.ModuleList(base_model.transformer.h[:cut_layer])
        else:
            raise ValueError("GPT-2 model missing transformer attribute")

    def _init_hf_client(self, base_model: nn.Module, cut_layer: int):
        """HuggingFace 风格模型客户端初始化 (Qwen3 / LLaMA / Baichuan)"""
        # 透过 PeftModel 包装找到真正的 CausalLM 对象
        actual = _unwrap_base_model(base_model)

        if hasattr(actual, 'model') and hasattr(actual.model, 'embed_tokens'):
            # Qwen3ForCausalLM / LlamaForCausalLM:  actual.model = Qwen3Model/LlamaModel
            self.embed_tokens = actual.model.embed_tokens
            self.layers = nn.ModuleList(actual.model.layers[:cut_layer])
            # RoPE：Qwen3/LLaMA 的 rotary_emb 在 Qwen3Model/LlamaModel 上
            self.rotary_emb = getattr(actual.model, 'rotary_emb', None)
        elif hasattr(actual, 'transformer') and hasattr(actual.transformer, 'embed_tokens'):
            self.embed_tokens = actual.transformer.embed_tokens
            self.layers = nn.ModuleList(actual.transformer.h[:cut_layer])
            self.rotary_emb = getattr(actual.transformer, 'rotary_emb', None)
        else:
            raise ValueError(
                f"Cannot find embed_tokens in model {type(actual).__name__}. "
                "Expected 'model.embed_tokens' (Qwen3/LLaMA) or "
                "'transformer.embed_tokens' (GPT-J style)."
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Any]:
        """
        前向传播

        Args:
            input_ids:      输入 token IDs  [batch, seq_len]
            attention_mask: 2-D padding mask [batch, seq_len], 1=real, 0=pad (optional)

        Returns:
            (hidden_states, past_key_values) 元组
        """
        if self.architecture == 'gpt2':
            return self._forward_gpt2(input_ids)
        else:
            return self._forward_hf(input_ids, attention_mask)

    def _forward_gpt2(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        """GPT-2 前向"""
        import torch.nn.functional as F

        # 位置编码
        position_ids = torch.arange(
            0, input_ids.size(1),
            dtype=torch.long,
            device=input_ids.device
        ).unsqueeze(0)

        # Embedding
        hidden_states = self.wte(input_ids) + self.wpe(position_ids)
        hidden_states = self.drop(hidden_states)

        # 前 N 层
        presents = []
        for block in self.h:
            hidden_states, present = block(hidden_states)
            presents.append(present)

        return hidden_states, presents

    def _forward_hf(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Any]:
        """HuggingFace 风格前向 (Qwen3 / LLaMA)"""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Embedding
        hidden_states = self.embed_tokens(input_ids)

        # position_ids — Qwen3 RoPE needs explicit position_ids when calling layers individually
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

        # 4-D additive causal mask expected by Qwen3SdpaAttention
        causal_mask = _prepare_4d_causal_mask(hidden_states, attention_mask)

        # RoPE position embeddings (cos, sin) — Qwen3/LLaMA attention layers
        # require these pre-computed; the full model computes them in Qwen3Model.forward()
        position_embeddings = None
        if self.rotary_emb is not None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # 前 N 层
        for layer in self.layers:
            layer_out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False
            )
            # transformers 5.x returns a tensor directly;
            # older versions return a tuple (hidden_states, ...)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        return hidden_states, []


class ServerSubModel(nn.Module):
    """
    服务器端子模型封装

    包含后 N 层 Transformer 和 LM Head
    """

    def __init__(
        self,
        base_model: nn.Module,
        cut_layer: int,
        architecture: str,
        pad_token_id: Optional[int] = None,
    ):
        """
        初始化服务器端子模型

        Args:
            base_model: 基础模型
            cut_layer: 切割层数
            architecture: 模型架构
            pad_token_id: Tokenizer 的 pad_token_id，用于 loss 计算时忽略 padding
        """
        super().__init__()
        self.cut_layer = cut_layer
        self.architecture = architecture
        self.base_model = base_model
        self.pad_token_id = pad_token_id

        # 根据架构提取服务器层
        if architecture == 'gpt2':
            self._init_gpt2_server(base_model, cut_layer)
        elif architecture in ['llama', 'qwen', 'baichuan']:
            self._init_hf_server(base_model, cut_layer)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

    def _init_gpt2_server(self, base_model: nn.Module, cut_layer: int):
        """GPT-2 服务器端初始化"""
        if hasattr(base_model, 'transformer'):
            # 提取后 N 层
            self.h = base_model.transformer.h[cut_layer:]
            self.ln_f = base_model.transformer.ln_f
            self.lm_head = base_model.lm_head if hasattr(base_model, 'lm_head') else None
        else:
            raise ValueError("GPT-2 model missing transformer attribute")

    def _init_hf_server(self, base_model: nn.Module, cut_layer: int):
        """HuggingFace 风格服务器端初始化 (Qwen3 / LLaMA)"""
        # 透过 PeftModel 包装找到真正的 CausalLM 对象
        actual = _unwrap_base_model(base_model)

        if hasattr(actual, 'model') and hasattr(actual.model, 'layers'):
            # Qwen3ForCausalLM / LlamaForCausalLM
            self.layers = nn.ModuleList(actual.model.layers[cut_layer:])
            self.norm = actual.model.norm if hasattr(actual.model, 'norm') else None
            # RoPE：Qwen3/LLaMA 的 rotary_emb 在 Qwen3Model/LlamaModel 上
            self.rotary_emb = getattr(actual.model, 'rotary_emb', None)
        elif hasattr(actual, 'transformer') and hasattr(actual.transformer, 'h'):
            self.layers = nn.ModuleList(actual.transformer.h[cut_layer:])
            self.norm = actual.transformer.ln_f if hasattr(actual.transformer, 'ln_f') else None
            self.rotary_emb = getattr(actual.transformer, 'rotary_emb', None)
        else:
            raise ValueError(
                f"Cannot find layers in model {type(actual).__name__}. "
                "Expected 'model.layers' (Qwen3/LLaMA) or 'transformer.h' (GPT-J style)."
            )

        # LM Head — unwrapped actual already has lm_head for CausalLM models
        if hasattr(actual, 'lm_head'):
            self.lm_head = actual.lm_head
        elif hasattr(actual, 'output_proj'):
            self.lm_head = actual.output_proj
        elif hasattr(actual, 'model') and hasattr(actual.model, 'embed_tokens'):
            vocab_size = actual.model.embed_tokens.num_embeddings
            self.lm_head = nn.Linear(
                actual.config.hidden_size,
                vocab_size,
                bias=False
            )
        else:
            self.lm_head = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播

        Args:
            hidden_states:  来自客户端的 hidden states [batch, seq_len, hidden_dim]
            labels:         标签 (可选)
            attention_mask: 2-D padding mask [batch, seq_len], 1=real, 0=pad (optional)

        Returns:
            (logits, loss) 元组
        """
        if self.architecture == 'gpt2':
            return self._forward_gpt2(hidden_states, labels)
        else:
            return self._forward_hf(hidden_states, labels, attention_mask)

    def _forward_gpt2(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """GPT-2 服务器端前向"""
        # 后续层
        for block in self.h:
            hidden_states, _ = block(hidden_states)

        # LayerNorm
        hidden_states = self.ln_f(hidden_states)

        # LM Head
        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            logits = hidden_states

        loss = None
        if labels is not None:
            loss = self._compute_loss(logits, labels)

        return logits, loss

    def _forward_hf(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """HuggingFace 风格服务器端前向 (Qwen3 / LLaMA)"""
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        # position_ids — continue from position 0 (server doesn't know client seq offset;
        # for simplicity we use 0-based which matches the client's range since split is
        # per-token and the full sequence is passed end-to-end)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

        # 4-D additive causal mask
        causal_mask = _prepare_4d_causal_mask(hidden_states, attention_mask)

        # RoPE position embeddings (cos, sin)
        position_embeddings = None
        if self.rotary_emb is not None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # 后续层
        for layer in self.layers:
            layer_out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False
            )
            # transformers 5.x returns a tensor directly;
            # older versions return a tuple (hidden_states, ...)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        # Final LayerNorm
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)

        # LM Head
        if self.lm_head is not None:
            logits = self.lm_head(hidden_states)
        else:
            logits = hidden_states

        loss = None
        if labels is not None:
            loss = self._compute_loss(logits, labels)

        return logits, loss

    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """计算交叉熵损失

        对 Qwen/ChatGLM 等模型，tokenizer.pad_token_id 可能为 0，而 GPT-2 的 pad_token_id 为 -1 (未设置)。
        为统一处理，将 labels 中所有 == tokenizer.pad_token_id 的 token 替换为 -100，
        然后使用 ignore_index=-100 的 CrossEntropyLoss 自动忽略这些位置的 loss。

        对于 GPT-2 等无 pad_token 的 tokenizer，pad_token_id 通常为 None，
        此时不进行替换。
        """
        import torch.nn.functional as F

        # GPT-2 tokenizer.pad_token_id == None → 跳过替换
        # Qwen tokenizer.pad_token_id == 151643 → 替换为 -100
        pad_id = getattr(self, 'pad_token_id', None)
        if pad_id is not None and pad_id != -100:
            labels = labels.clone()
            labels[labels == pad_id] = -100

        # 移位计算: 预测下一个 token
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100
        )
        return loss_fct


def load_client_model(
    model_name: str,
    lora_rank: int = 8,
    lora_alpha: int = 128,
    cut_layer: int = 3,
    device: str = 'cpu',
) -> nn.Module:
    """
    从 ModelScope 加载客户端子模型

    Args:
        model_name: ModelScope 模型 ID
        lora_rank:  LoRA 秩
        lora_alpha: LoRA alpha 参数
        cut_layer:  切割层数
        device:     目标设备

    Returns:
        客户端子模型 (ClientSubModel)
    """
    # 加载完整模型
    base_model, _ = load_full_model(
        model_name=model_name,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=device,
    )

    # 检测架构
    architecture = detect_model_architecture(model_name, base_model.config)

    # GPT-2 使用 splitmodel.py (保持向后兼容)
    if architecture == 'gpt2':
        try:
            import sys
            import os
            src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
            if src_path not in sys.path:
                sys.path.insert(0, src_path)

            from splitmodel import GPT2LMModel_Client, GPT2Config

            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=lora_rank,
                lora_attn_alpha=lora_alpha,
                lora_dropout=0.0
            )

            client_model = GPT2LMModel_Client(config, num_layers=cut_layer)
            client_model.to(device)

            # 冻结所有参数
            for param in client_model.parameters():
                param.requires_grad = False
            client_model.eval()

            return client_model
        except ImportError as e:
            logger.warning(f"splitmodel not available: {e}, using PEFT path")

    # 使用 PEFT 封装
    client_model = ClientSubModel(base_model, cut_layer, architecture)
    client_model.to(device)

    # 冻结非 LoRA 参数
    for name, param in client_model.named_parameters():
        if 'lora' not in name.lower():
            param.requires_grad = False
    client_model.eval()

    return client_model


def load_active_client_model(
    model_name: str,
    lora_rank: int = 8,
    lora_alpha: int = 128,
    cut_layer: int = 3,
    device: str = 'cpu',
) -> nn.Module:
    """
    从 ModelScope 加载 ACTIVE 客户端子模型（部分层 + 可训练 LoRA）

    与 load_client_model() 的区别：
    - load_client_model(): 所有参数冻结 + eval() — 用于 FROZEN 模式
    - load_active_client_model(): LoRA 参数可训练 + train() — 用于 ACTIVE 模式

    遵循 SplitLoRA 论文设计：
    - ACTIVE 客户端只部署前 cut_layer 层 + Client LoRA
    - 前向传播产生 hidden_states，发送到 Central Server
    - Central Server 完成剩余层的前向 + loss 计算 + backward
    - 梯度回传到 Client，更新 Client LoRA

    Args:
        model_name: ModelScope 模型 ID
        lora_rank:  LoRA 秩
        lora_alpha: LoRA alpha 参数
        cut_layer:  切割层数
        device:     目标设备

    Returns:
        ACTIVE 客户端子模型 (ClientSubModel)，LoRA 参数可训练
    """
    # 加载完整模型（含 LoRA）
    base_model, _ = load_full_model(
        model_name=model_name,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=device,
    )

    # 检测架构
    architecture = detect_model_architecture(model_name, base_model.config)

    # GPT-2 使用 splitmodel.py（由 client.py 的 _init_model_from_splitmodel 处理）
    if architecture == 'gpt2':
        raise ValueError(
            "GPT-2 ACTIVE client should use _init_model_from_splitmodel() in client.py, "
            "not load_active_client_model()."
        )

    # 创建 ClientSubModel（前 cut_layer 层 + embedding）
    client_model = ClientSubModel(base_model, cut_layer, architecture)
    client_model.to(device)

    # 冻结非 LoRA 参数，保留 LoRA 可训练
    for name, param in client_model.named_parameters():
        if 'lora' not in name.lower():
            param.requires_grad = False
        # LoRA 参数保持 requires_grad=True（PEFT 默认设置）

    # 训练模式（非 eval）
    client_model.train()

    logger.info(
        f"Loaded ACTIVE client model: {model_name}, "
        f"cut_layer={cut_layer}, lora_rank={lora_rank}, "
        f"trainable LoRA params enabled"
    )

    return client_model


def load_server_model(
    model_name: str,
    lora_rank: int = 8,
    lora_alpha: int = 128,
    cut_layer: int = 3,
    device: str = 'cpu',
) -> nn.Module:
    """
    从 ModelScope 加载服务器端子模型

    Args:
        model_name: ModelScope 模型 ID
        lora_rank:  LoRA 秩
        lora_alpha: LoRA alpha 参数
        cut_layer:  切割层数
        device:     目标设备

    Returns:
        服务器端子模型 (ServerSubModel)
    """
    # 加载完整模型（同时获取 tokenizer 以便提取 pad_token_id）
    base_model, tokenizer = load_full_model(
        model_name=model_name,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=device,
    )

    # 提取 tokenizer 的 pad_token_id 用于 loss 计算
    pad_token_id = getattr(tokenizer, 'pad_token_id', None)

    # 检测架构
    architecture = detect_model_architecture(model_name, base_model.config)

    # GPT-2 使用 splitmodel.py (保持向后兼容)
    if architecture == 'gpt2':
        try:
            import sys
            import os
            src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
            if src_path not in sys.path:
                sys.path.insert(0, src_path)

            from splitmodel import GPT2LMModel_Server, GPT2Config

            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=lora_rank,
                lora_attn_alpha=lora_alpha,
                lora_dropout=0.0
            )

            server_model = GPT2LMModel_Server(config, cut_layer=cut_layer)
            server_model.to(device)

            # 标记 LoRA 参数为可训练
            try:
                import loralib as lora
                lora.mark_only_lora_as_trainable(server_model)
            except ImportError:
                logger.warning("loralib not installed")

            return server_model
        except ImportError as e:
            logger.warning(f"splitmodel not available: {e}, using PEFT path")

    # 使用 PEFT 封装
    server_model = ServerSubModel(
        base_model, cut_layer, architecture, pad_token_id=pad_token_id
    )
    server_model.to(device)

    # 冻结非 LoRA 参数
    for name, param in server_model.named_parameters():
        if 'lora' not in name.lower():
            param.requires_grad = False

    return server_model


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    从 PEFT 模型提取 LoRA 状态字典

    Args:
        model: PEFT 模型

    Returns:
        LoRA 状态字典
    """
    try:
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(model)
    except ImportError:
        logger.warning("PEFT not installed, falling back to manual extraction")

    # 手动提取 (loralib 路径)
    lora_state = {}
    for name, param in model.named_parameters():
        if 'lora' in name.lower():
            lora_state[name] = param.detach().clone()
    return lora_state


def load_lora_state_dict(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor]
) -> None:
    """
    将 LoRA 状态字典加载到模型

    Args:
        model: 目标模型
        state_dict: LoRA 状态字典
    """
    # 检查是否是 PEFT 模型
    if hasattr(model, 'peft_config'):
        try:
            from peft import set_peft_model_state_dict
            set_peft_model_state_dict(model, state_dict)
            logger.info("Loaded LoRA state via PEFT")
            return
        except ImportError:
            logger.warning("PEFT not available for loading")

    # 回退到标准加载
    try:
        model.load_state_dict(state_dict, strict=False)
        logger.info("Loaded LoRA state via standard load_state_dict")
    except Exception as e:
        logger.error(f"Failed to load LoRA state: {e}")


def load_gpt2_pretrained_weights(splitmodel_instance: nn.Module, model_name: str = 'gpt2'):
    """
    将 HuggingFace GPT-2 预训练权重加载到 splitmodel.py 的 GPT2LMModel_Client/Server 实例中。

    splitmodel.load_weight() 期望的键格式是去掉 "transformer." 前缀的裸键，
    例如 "h.0.attn.c_attn.weight"，而不是 HuggingFace 的 "transformer.h.0.attn.c_attn.weight"。
    该函数完成从 HuggingFace 格式到 splitmodel 格式的转换并调用 load_weight()。

    Args:
        splitmodel_instance: GPT2LMModel_Client 或 GPT2LMModel_Server 实例
        model_name: HuggingFace 模型名称（默认 'gpt2'）
    """
    try:
        from modelscope import AutoModelForCausalLM
    except ImportError:
        logger.warning("modelscope not installed; cannot load GPT-2 pretrained weights")
        return

    # ModelScope 要求 namespace/name 格式
    _ms_model_map = {
        'gpt2': 'AI-ModelScope/gpt2',
        'gpt2-medium': 'AI-ModelScope/gpt2-medium',
        'gpt2-large': 'AI-ModelScope/gpt2-large',
    }
    _ms_model_name = _ms_model_map.get(model_name, model_name)

    try:
        logger.info(f"Downloading pretrained weights for {_ms_model_name} from ModelScope ...")
        hf_model = AutoModelForCausalLM.from_pretrained(_ms_model_name)
        hf_state = hf_model.state_dict()

        # HuggingFace 键格式: "transformer.h.0.attn.c_attn.weight"
        # splitmodel.load_weight() 期望: "h.0.attn.c_attn.weight"（去掉 "transformer." 前缀）
        stripped = {}
        for k, v in hf_state.items():
            if k.startswith('transformer.'):
                stripped[k[len('transformer.'):]] = v
            # lm_head 和其他顶层键保持原样（load_weight 用 strict=False，会忽略不匹配的键）

        splitmodel_instance.load_weight(stripped)
        logger.info(f"Pretrained weights loaded into {type(splitmodel_instance).__name__}")
    except Exception as e:
        logger.error(f"Failed to load GPT-2 pretrained weights: {e}")


# 导出函数列表
__all__ = [
    'load_client_model',
    'load_active_client_model',
    'load_server_model',
    'get_lora_state_dict',
    'load_lora_state_dict',
    'detect_model_architecture',
    'get_lora_target_modules',
    'load_gpt2_pretrained_weights',
    'ClientSubModel',
    'ServerSubModel',
]
