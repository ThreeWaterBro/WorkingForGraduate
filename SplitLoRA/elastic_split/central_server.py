#  ------------------------------------------------------------------------------------------
#  ElasticSplit Central Server 模块
#  功能: 负责Additional Forward、损失计算、反向传播
#  ------------------------------------------------------------------------------------------

"""
Central Server 模块

职责:
1. 部署服务器端子模型 (后9层 + LM Head)
2. 接收Client Server的激活值，执行Additional Forward
3. 计算损失并反向传播，更新服务器端LoRA适配器
4. 将梯度回传给Client Server

注意: Central Server不参与聚合，仅负责训练计算

Reference:
    SplitLoRA论文第III节"Split Learning with LoRA"
    gpt2_ft_sfl.py:468-472
"""

import os
import re
import sys
import time
import copy
import threading
from typing import Dict, List, Optional, Any, Tuple
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加examples/src到路径
src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)


class CentralServer:
    """
    ElasticSplit Central Server

    职责:
    1. 部署服务器端子模型 (后9层 + LM Head)
    2. 接收Client Server的激活值，执行Additional Forward
    3. 计算损失并反向传播，更新服务器端LoRA适配器
    4. 将梯度回传给Client Server

    注意: Central Server不参与聚合，仅负责训练计算

    Attributes:
        cut_layer: 切割层索引 (Client层数)
        device: 设备
        model: 服务器端模型 (GPT2LMModel_Server)
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        cut_layer: int = 3,
        lora_rank: int = 8,
        lora_alpha: int = 128,
        device: Optional[str] = None,
        learning_rate: float = 2e-4,
    ):
        """
        初始化Central Server

        Args:
            model_name: 模型名称
            cut_layer: 切割层索引 (Client层数)
            lora_rank: LoRA秩
            lora_alpha: LoRA alpha参数
            device: 设备 (默认自动选择)
            learning_rate: 学习率
        """
        self.cut_layer = cut_layer
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.learning_rate = learning_rate

        # 日志
        self.logger = logging.getLogger(__name__)

        # 线程锁 - 用于保护 process_client_request 中的优化器更新
        self._request_lock = threading.Lock()

        # 初始化模型
        self.model: Optional[nn.Module] = None
        self.transformer_server: Optional[nn.Module] = None
        self._init_model()

        # 优化器
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._init_optimizer()

        # 统计信息 (per-round, reset each round)
        self.total_requests = 0
        self.total_loss = 0.0

        # 累计统计 (never reset, reflects entire training)
        self.cumulative_requests = 0
        self.cumulative_loss = 0.0

    def _init_model(self):
        """初始化服务器端模型 - 支持 GPT-2 和其他模型架构"""
        # 检测是否为 GPT-2
        is_gpt2 = 'gpt2' in self.model_name.lower()

        if is_gpt2:
            # GPT-2 使用 splitmodel.py
            self._init_model_gpt2()
        else:
            # 其他模型使用 model_loader
            self._init_model_peft()

    def _init_model_gpt2(self):
        """使用 splitmodel.py 初始化 GPT-2 模型"""
        try:
            from splitmodel import GPT2LMModel_Server, GPT2Config

            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=self.lora_rank,
                lora_attn_alpha=self.lora_alpha,
                lora_dropout=0.0
            )

            # 使用GPT2LMModel_Server
            self.model = GPT2LMModel_Server(config, cut_layer=self.cut_layer)

            # 加载预训练权重（在移到设备之前，节省显存）
            try:
                from .model_loader import load_gpt2_pretrained_weights
                load_gpt2_pretrained_weights(self.model, self.model_name)
            except Exception as e:
                self.logger.warning(f"Could not load GPT-2 pretrained weights: {e}")

            self.model.to(self.device)

            # 提取transformer_Server
            if hasattr(self.model, 'transformer_Server'):
                self.transformer_server = self.model.transformer_Server

            # 冻结非LoRA参数，只训练LoRA
            try:
                import loralib as lora
                lora.mark_only_lora_as_trainable(self.model)
            except ImportError:
                self.logger.warning("loralib not installed, skipping LoRA setup")

            self.logger.info(f"Central Server (GPT-2) model initialized on {self.device}")

        except ImportError as e:
            self.logger.error(f"Failed to import splitmodel: {e}")
            # 回退到使用 model_loader
            self._init_model_peft()

    def _init_model_peft(self):
        """使用 model_loader 初始化非 GPT-2 模型"""
        try:
            from .model_loader import load_server_model

            # 使用 model_loader 加载服务器端模型
            self.model = load_server_model(
                model_name=self.model_name,
                lora_rank=self.lora_rank,
                lora_alpha=128,
                cut_layer=self.cut_layer,
                device=self.device
            )

            # ServerSubModel 是自包含的，直接赋值
            self.transformer_server = self.model

            self.logger.info(f"Central Server ({self.model_name}) model initialized on {self.device}")

        except Exception as e:
            self.logger.error(f"Failed to initialize model via model_loader: {e}")
            self._init_fallback_model()

    def _init_fallback_model(self):
        """初始化简化模型 (当splitmodel不可用时)"""
        self.model = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 50257)
        ).to(self.device)
        self.transformer_server = self.model

    def _init_optimizer(self):
        """初始化优化器"""
        if self.model is not None:
            self.optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.learning_rate,
                weight_decay=0.01
            )

    def process_client_request(
        self,
        hidden_states: torch.Tensor,
        presents: Optional[List] = None,
        input_shape: Tuple[int, ...] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        client_layer_count: Optional[int] = None,
        client_type: str = 'FROZEN'
    ) -> Dict[str, Any]:
        """
        处理Client Server的请求（SplitLoRA 协议核心）

        统一处理 FROZEN 和 ACTIVE 两种客户端：

        1. FROZEN 客户端：
           - hidden_states 由冻结的前 N 层产生（无计算图）
           - Central Server: additional_forward → loss → backward → 更新 Server LoRA
           - 通过 tensor hook 捕获 grad_to_client（FROZEN 端不使用）

        2. ACTIVE 客户端（SplitLoRA 论文设计）：
           - hidden_states 由前 N 层 + Client LoRA 产生（保留计算图）
           - Central Server: additional_forward → loss → backward
             → 更新 Server LoRA（通过 Server optimizer）
             → 梯度同时通过计算图回传到 Client LoRA 参数
           - Client 随后用 .grad 更新 Client LoRA（通过 Client optimizer）
           - tensor hook 捕获 grad_to_client 作为 fallback

        关键：Server 和 Client 各有独立的 LoRA 和 optimizer。
        单次 loss.backward() 产生两端的梯度，但各自的 optimizer 独立 step()。

        Args:
            hidden_states: Client传回的hidden states
            presents: past key values (可选)
            input_shape: 输入形状
            labels: 标签 (可选)
            attention_mask: 注意力掩码 (可选)
            client_layer_count: 客户端层数 (用于Additional Forward)
            client_type: 客户端类型，'FROZEN' 或 'ACTIVE'

        Returns:
            response: {
                'grad_to_client': Tensor,  # 给Client的梯度（可能为None）
                'loss': float,             # 损失值
                'status': str
            }

        Reference:
            gpt2_ft_sfl.py:468-472
        """
        start_time = time.time()
        self.logger.debug(f"Processing {client_type} client request")

        # 移动到设备
        hidden_states = hidden_states.to(self.device)

        # === 修复（2026-03-20）：FROZEN 客户端发送 float32，Central Server 模型是 float16 ===
        # "expected mat1 and mat2 to have the same dtype, but got: float != struct c10::Half"
        # 将 hidden_states 转换为模型的 dtype 以避免矩阵乘法 dtype 不匹配
        if self.model is not None:
            model_dtype = getattr(self.model, 'dtype', None)
            if model_dtype is None:
                # fallback: 从第一个参数推断
                for p in self.model.parameters():
                    model_dtype = p.dtype
                    break
            if model_dtype is not None and hidden_states.dtype != model_dtype:
                self.logger.debug(
                    f"Converting hidden_states dtype from {hidden_states.dtype} to {model_dtype}"
                )
                hidden_states = hidden_states.to(model_dtype)

        if labels is not None:
            labels = labels.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # === hidden_states 梯度流设计 ===
        # FROZEN 客户端: hidden_states 通常无计算图（torch.no_grad 中产生），
        #   需要 requires_grad_(True) 创建叶子张量，通过 tensor hook 捕获梯度
        # ACTIVE 客户端（单节点模式）: hidden_states 保留完整计算图，
        #   backward 梯度自动流回 Client LoRA 参数；tensor hook 作为 fallback
        #
        # 对于 FROZEN 客户端，确保 requires_grad=True 以便 Server backward 可以计算梯度
        if not hidden_states.requires_grad:
            hidden_states.requires_grad_(True)

        grad_captured: List[Optional[torch.Tensor]] = [None]

        def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
            """Backward hook: 捕获传给 Client 的梯度"""
            grad_captured[0] = grad.detach().clone().cpu()
            return grad  # 不修改梯度

        # 注册 tensor backward hook（对所有客户端类型均注册）
        # - FROZEN 客户端: 需要 grad_to_client（虽然 FROZEN 端不做 backward，但可用于调试）
        # - ACTIVE 客户端: 作为 fallback，当计算图断开时使用 grad_to_client 做显式 backward
        # 注意: torch.Tensor 使用 register_hook()，不是 nn.Module 的 register_full_backward_hook()
        hook_handle = None
        if hidden_states.requires_grad:
            hook_handle = hidden_states.register_hook(_grad_hook)

        try:
            # 1. Additional Forward
            # For non-GPT2 (Qwen3/LLaMA): additional_forward 返回 (logits, [], loss)
            # - hidden_states_server = logits（用于 loss 计算）
            # - hidden_states 本身不直接参与 loss 的最终计算图
            # - ServerSubModel._forward_hf 内部完成: layers → norm → lm_head → logits → loss
            # - backward 时梯度会流经所有这些层，包括 hidden_states 的来源
            hidden_states_server, presents_server, precomputed_loss = self.additional_forward(
                hidden_states,
                presents or [],
                input_shape or hidden_states.shape[:2],
                client_layer_count,
                attention_mask=attention_mask,
                labels=labels
            )

            # 2. 计算损失
            if precomputed_loss is not None:
                loss = precomputed_loss
            else:
                loss = self._compute_loss(hidden_states_server, labels, attention_mask)

            # 3. 在锁内执行反向传播和参数更新
            # 关键：retain_graph=True 因为：
            # - FROZEN: backward_hook 需要在 backward 之后读取 grad
            # - ACTIVE: 可能有多次 backward（但目前 ACTIVE 只在 Client 端做 backward）
            with self._request_lock:
                self.optimizer.zero_grad()
                loss.backward(retain_graph=False)  # 改为 False，更安全
                self.optimizer.step()

            # === 统计（仅在成功时更新）===
            self.total_requests += 1
            self.total_loss += loss.item()
            self.cumulative_requests += 1
            self.cumulative_loss += loss.item()

            # 获取捕获的梯度
            grad_to_client = grad_captured[0]

            return {
                'grad_to_client': grad_to_client,
                'loss': loss.item(),
                'status': 'success',
                'processing_time_ms': (time.time() - start_time) * 1000
            }

        except Exception as e:
            # === 关键修复：异常时不计入统计 ===
            # 之前的代码在 try 第一行就 +1 total_requests，导致失败也计数
            self.logger.error(f"Error processing client request: {e}")
            return {
                'grad_to_client': None,
                'loss': 0.0,
                'status': f'error: {str(e)}',
                'processing_time_ms': (time.time() - start_time) * 1000
            }
        finally:
            # 清理 backward hook
            if hook_handle is not None:
                hook_handle.remove()

    def additional_forward(
        self,
        hidden_states: torch.Tensor,
        presents: List,
        input_shape: Tuple[int, ...],
        client_layer_count: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List, Optional[torch.Tensor]]:
        """
        Additional Forward: 从Client的切割点继续前向传播

        返回值语义统一为 (forward_output, presents_or_empty_list, precomputed_loss_or_None):
        - GPT-2: forward_output = hidden_states (pre lm_head), presents_server = [...], loss = None
                 loss 由调用方通过 _compute_loss() 计算
        - 非 GPT-2 (Qwen3/LLaMA 等): forward_output = logits, presents_server = [], loss = computed
                 已包含所有层 + norm + lm_head，loss 不为 None

        这样设计使得 process_client_request() 可以统一处理：
          - 若 precomputed_loss is not None → 直接使用
          - 若 precomputed_loss is None → 调用 _compute_loss()

        Args:
            hidden_states:      Client 传回的 hidden states
            presents:           past key values
            input_shape:        输入形状
            client_layer_count: 客户端层数
            attention_mask:     2-D padding mask [batch, seq_len] (optional)
            labels:            标签，用于 ServerSubModel 内部计算 loss (optional)

        Returns:
            (forward_output, presents_server, precomputed_loss_or_None)
        """
        # 检测是否为 GPT-2
        is_gpt2 = 'gpt2' in self.model_name.lower()

        if is_gpt2:
            # GPT-2: transformer_server 返回 (hidden_states, presents)
            if self.transformer_server is not None:
                hidden_states_server, presents_server = self.transformer_server(
                    hidden_states,
                    presents,
                    input_shape,
                    client_layer_count=client_layer_count or self.cut_layer
                )
            else:
                # Fallback: 走普通 forward（不应走到这里，splitmodel 通常可用）
                hidden_states_server = self.model(hidden_states)
                presents_server = []
            return hidden_states_server, presents_server, None
        else:
            # 非 GPT-2: ServerSubModel.forward() 返回 (logits, loss)
            # ServerSubModel 已内含所有层 + norm + lm_head，一次性计算完整
            if self.transformer_server is not None:
                forward_result = self.transformer_server(
                    hidden_states,
                    labels=labels,
                    attention_mask=attention_mask
                )
                if forward_result is None:
                    raise RuntimeError(
                        f"ServerSubModel.forward() returned None for model {self.model_name}. "
                        "Check model loading (load_server_model) and RoPE/GQA initialization."
                    )
                logits, loss = forward_result
            else:
                # Fallback 路径（模型未正确加载）
                # nn.Sequential.forward() 只接受 (input,)  positional 参数，
                # 不接受 labels/attention_mask，且返回 tensor 而非 (logits, loss) 元组。
                if self.model is None:
                    raise RuntimeError(
                        "Both transformer_server and model are None. "
                        "Model loading failed — check CentralServer._init_model_peft()."
                    )
                forward_result = self.model(hidden_states)
                if forward_result is None:
                    raise RuntimeError(
                        f"self.model.forward() returned None for model {self.model_name}."
                    )
                logits = forward_result
                loss = None
            return logits, [], loss

    def _compute_loss(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算损失

        Args:
            hidden_states: 服务器端hidden states
            labels: 标签
            attention_mask: 注意力掩码

        Returns:
            loss: 损失值
        """
        # 使用lm_head计算logits
        if hasattr(self.model, 'lm_head'):
            lm_logits = self.model.lm_head(hidden_states)
        else:
            # Fallback: 简单的线性层
            lm_logits = hidden_states @ hidden_states.mean(dim=-1, keepdim=True).t()

        if labels is not None:
            # 计算next-token预测损失
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        else:
            # 简化损失 (仅用于FROZEN模式)
            loss = hidden_states.mean()

        return loss

    def set_base_model(self, model: nn.Module):
        """
        设置基础模型

        Args:
            model: 基础模型
        """
        self.model = model
        if hasattr(model, 'transformer_Server'):
            self.transformer_server = model.transformer_Server
        self._init_optimizer()

    def get_lora_state(self) -> Dict:
        """获取LoRA状态字典 (供调试使用)"""
        if self.model is None:
            return {}

        try:
            import loralib as lora
            return lora.lora_state_dict(self.model)
        except ImportError:
            return {}

    def _svd_rank_reduction(
        self,
        agg_A: torch.Tensor,
        agg_B: torch.Tensor,
        model_rank_A: int,
        model_rank_B: int,
        module_name: str = '',
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        SVD 最优低秩近似 (Eckart-Young 定理)。

        HSplitLoRA noise-free aggregation 产生的全局 LoRA rank 是所有客户端 rank 之和，
        而 Central Server 使用固定 rank。直接对 ΔW = B @ A 做 SVD 可得到在
        Frobenius 范数意义下的最优 rank-r 近似，最大化保留所有客户端学到的子空间信息。

        支持两种场景：
        1. 同质聚合（标准 FedAvg）：agg_A.shape[0] == agg_B.shape[1]，直接 SVD
        2. 异构聚合（HSplitLoRA）：agg_A 和 agg_B 秩不同（如 GPT-2 MergedLinear：
           lora_A 有 2×rank 分量 → model_rank_A，lora_B 有 1×rank 分量 → model_rank_B），
           通过 delta_W 桥接后 SVD，返回的 new_A 秩 = model_rank_A，new_B 秩 = model_rank_B

        Args:
            agg_A: 聚合后的 lora_A, shape [R_agg_A, D_in]
            agg_B: 聚合后的 lora_B, shape [D_out, R_agg_B]
            model_rank_A: Central Server 模型的 lora_A 秩
            model_rank_B: Central Server 模型的 lora_B 秩
            module_name: 模块名 (用于日志)

        Returns:
            (new_A, new_B): 适配后的 LoRA 矩阵
                new_A shape [model_rank_A, D_in]
                new_B shape [D_out, model_rank_B]
        """
        compute_dtype = torch.float32
        orig_dtype = agg_A.dtype
        A_f32 = agg_A.to(compute_dtype)
        B_f32 = agg_B.to(compute_dtype)

        r_agg_A = A_f32.shape[0]  # 聚合后 A 的秩
        r_agg_B = B_f32.shape[1]   # 聚合后 B 的秩

        # 场景1：同质（标准 FedAvg），直接 B @ A
        if r_agg_A == r_agg_B:
            delta_W = B_f32 @ A_f32  # [D_out, D_in]
            effective_r = r_agg_A
        else:
            # 场景2：异构秩不匹配（如 GPT-2 MergedLinear：lora_A 有 2×rank 分量，
            # lora_B 有 1×rank 分量），通过投影桥接
            # 无论 A/B 谁更大，都用较小的秩做截断以确保兼容
            effective_r = min(r_agg_A, r_agg_B)
            self.logger.warning(
                f"[SVD] {module_name}: heterogeneous ranks "
                f"(A={r_agg_A}, B={r_agg_B}), using effective_r={effective_r}"
            )
            if r_agg_A >= r_agg_B:
                # A 秩 >= B 秩：取 A 前 r_agg_B 行
                proj_A = A_f32[:r_agg_B, :]      # [r_B, D_in]
                proj_B = B_f32                    # [D_out, r_B]
            else:
                # A 秩 < B 秩：取 B 前 r_agg_A 列
                proj_A = A_f32                    # [r_A, D_in]
                proj_B = B_f32[:, :r_agg_A]      # [D_out, r_A]
            delta_W = proj_B @ proj_A  # [D_out, D_in]

        # SVD: ΔW = U @ diag(S) @ Vh
        U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)

        # Best rank-r approximation: ΔW_r = U[:, :r] @ diag(S[:r]) @ Vh[:r, :]
        # 分解为 new_B @ new_A:
        #   new_A = Vh[:r, :]              — shape [r, D_in]
        #   new_B = U[:, :r] * S[:r]      — shape [D_out, r]
        new_A = Vh[:model_rank, :].to(orig_dtype)
        new_B = (U[:, :model_rank] * S[:model_rank]).to(orig_dtype)

        # 信息保留率
        total_energy = (S ** 2).sum()
        retained_energy = (S[:model_rank] ** 2).sum()
        retention = (retained_energy / total_energy * 100).item() if total_energy > 0 else 100.0

        self.logger.debug(
            f"SVD rank reduction for {module_name}: "
            f"rank {effective_r if r_agg_A != r_agg_B else r_agg_A} -> {model_rank}, "
            f"energy retained: {retention:.1f}%"
        )

        return new_A, new_B

    def load_lora_state(self, lora_state: Dict[str, torch.Tensor]):
        """
        从Aggregation Server加载聚合后的LoRA状态到Central Server模型。

        两遍处理：
        Pass 1 — 键名匹配：使用格式无关的查找表，将聚合键映射到模型键。
                 shape 匹配的直接加载；rank 不匹配的收集到待处理队列。
        Pass 2 — SVD rank 适配：对每个 rank 不匹配的 (A, B) 对，用 SVD 做最优
                 低秩近似 (Eckart-Young 定理)，最大化保留聚合信息。

        Args:
            lora_state: LoRA状态字典
        """
        if self.model is None:
            self.logger.warning("Cannot load LoRA state: model is None")
            return

        if not lora_state:
            self.logger.warning("Empty LoRA state provided")
            return

        try:
            model_state = self.model.state_dict()

            # Step 1: 构建查找表 (layer_idx, module_name, lora_type) -> model_key
            model_lora_lookup: Dict[tuple, str] = {}
            for model_key in model_state.keys():
                if 'lora' not in model_key.lower():
                    continue
                norm_key = re.sub(r'(\.lora_[AB])\.[^.]+\.weight', r'\1.weight', model_key)
                k = norm_key[:-len('.weight')] if norm_key.endswith('.weight') else norm_key
                parts = k.rsplit('.lora_', 1)
                if len(parts) != 2:
                    continue
                prefix = parts[0]
                lora_type = 'lora_' + parts[1]
                prefix_parts = prefix.split('.')
                for i, p in enumerate(prefix_parts):
                    if p.isdigit():
                        layer_idx = int(p)
                        module_name = '.'.join(prefix_parts[i + 1:])
                        if module_name:
                            model_lora_lookup[(layer_idx, module_name, lora_type)] = model_key
                        break

            # Step 2: Pass 1 — 键名匹配 + 收集 rank mismatch
            adapted_state: Dict[str, torch.Tensor] = {}
            unmatched_keys = []
            # rank_mismatch: (layer_idx, module_name) -> {A/B tensor, model_key, model_rank}
            rank_mismatch_pending: Dict[tuple, Dict[str, Any]] = {}

            def _parse_agg_key(agg_key: str) -> Optional[Tuple[int, str, str]]:
                """解析聚合键 → (layer_idx, module_name, lora_type) 或 None"""
                k = agg_key[:-len('.weight')] if agg_key.endswith('.weight') else agg_key
                parts = k.rsplit('.lora_', 1)
                if len(parts) != 2:
                    return None
                prefix = parts[0]
                lora_type = 'lora_' + parts[1]
                prefix_parts = prefix.split('.')
                for i, p in enumerate(prefix_parts):
                    if p.isdigit() or (p.startswith('layer_') and p.replace('layer_', '').isdigit()):
                        layer_idx = int(p.replace('layer_', '')) if p.startswith('layer_') else int(p)
                        module_name = '.'.join(prefix_parts[i + 1:])
                        return (layer_idx, module_name, lora_type)
                return None

            def _collect_rank_mismatch(
                agg_tensor: torch.Tensor, model_key: str, model_shape: torch.Size,
                layer_idx: int, module_name: str, lora_type: str
            ):
                """收集 rank 不匹配的 A/B 对，等待 SVD 联合处理。
                
                关键：GPT-2 MergedLinear 的 A/B 秩不对称（A 有 2×rank 分量，B 有 1×rank），
                必须分别记录各自的 model_rank。
                """
                group_key = (layer_idx, module_name)
                if group_key not in rank_mismatch_pending:
                    rank_mismatch_pending[group_key] = {}
                ab = 'A' if 'lora_A' in lora_type else 'B'
                rank_mismatch_pending[group_key][f'agg_{ab}'] = agg_tensor
                rank_mismatch_pending[group_key][f'model_key_{ab}'] = model_key
                # model_rank_A: lora_A 的秩 = shape[0]
                # model_rank_B: lora_B 的秩 = shape[1]
                rank_mismatch_pending[group_key][f'model_rank_{ab}'] = model_shape[0 if ab == 'A' else 1]

            for agg_key, value in lora_state.items():
                # 直接键匹配
                if agg_key in model_state:
                    if model_state[agg_key].shape == value.shape:
                        adapted_state[agg_key] = value
                    elif 'lora' in agg_key.lower():
                        parsed = _parse_agg_key(agg_key)
                        if parsed:
                            li, mn, lt = parsed
                            _collect_rank_mismatch(value, agg_key, model_state[agg_key].shape, li, mn, lt)
                        else:
                            unmatched_keys.append(agg_key)
                    else:
                        self.logger.warning(
                            f"Shape mismatch for non-lora key {agg_key}: "
                            f"expected {model_state[agg_key].shape}, got {value.shape}"
                        )
                    continue

                if 'lora' not in agg_key.lower():
                    unmatched_keys.append(agg_key)
                    continue

                # 通过查找表匹配
                parsed = _parse_agg_key(agg_key)
                if not parsed:
                    unmatched_keys.append(agg_key)
                    continue
                layer_idx, module_name, lora_type = parsed

                lookup_key = (layer_idx, module_name, lora_type)
                if lookup_key not in model_lora_lookup:
                    unmatched_keys.append(agg_key)
                    continue

                model_key = model_lora_lookup[lookup_key]
                model_shape = model_state[model_key].shape
                if model_shape == value.shape:
                    adapted_state[model_key] = value
                    self.logger.debug(f"Mapped LoRA key: {agg_key} -> {model_key}")
                else:
                    # rank 不匹配 — 收集待 SVD 处理
                    _collect_rank_mismatch(value, model_key, model_shape,
                                           layer_idx, module_name, lora_type)

            # Step 3: Pass 2 — 异构秩适配
            # 核心问题：_heterogeneous_aggregation_with_data 使用拼接（concatenation）
            # 导致 A: [N*effective_rank_A, D_in] 和 B: [D_out, N*effective_rank_B] 秩不兼容
            #
            # 正确做法：对拼接后的矩阵做 reshape-平均
            #   agg_A [N*r_A, D_in] → view [N, r_A, D_in] → mean → [r_A, D_in]
            #   agg_B [D_out, N*r_B] → view [D_out, N, r_B] → mean → [D_out, r_B]
            # 然后对 avg_ΔW = avg_B @ avg_A 做 SVD rank-r 近似
            svd_adapted = 0
            for (layer_idx, module_name), group in rank_mismatch_pending.items():
                agg_A = group.get('agg_A')
                agg_B = group.get('agg_B')
                model_key_A = group.get('model_key_A')
                model_key_B = group.get('model_key_B')
                model_rank_A = group.get('model_rank_A')
                model_rank_B = group.get('model_rank_B')

                if agg_A is None or agg_B is None:
                    self.logger.warning(
                        f"Incomplete A/B pair for layer {layer_idx}.{module_name}, "
                        f"has_A={agg_A is not None}, has_B={agg_B is not None}"
                    )
                    continue

                # 从 agg 形状推导 client 数 N
                r_A = agg_A.shape[0]
                r_B = agg_B.shape[1]
                if model_rank_A > 0 and r_A % model_rank_A == 0:
                    N_A = r_A // model_rank_A
                else:
                    N_A = 1
                if model_rank_B > 0 and r_B % model_rank_B == 0:
                    N_B = r_B // model_rank_B
                else:
                    N_B = 1
                N = max(N_A, N_B)

                # Reshape-avg A: [N*r_A_model, D_in] → [N, r_A_model, D_in] → mean → [r_A_model, D_in]
                avg_A = agg_A.view(N, model_rank_A, -1).mean(dim=0)
                # Reshape-avg B: [D_out, N*r_B_model] → [D_out, N, r_B_model] → mean → [D_out, r_B_model]
                avg_B = agg_B.view(-1, N, model_rank_B).mean(dim=1)

                # SVD on averaged ΔW
                compute_dtype = torch.float32
                orig_dtype = avg_A.dtype
                avg_A_f32 = avg_A.to(compute_dtype)
                avg_B_f32 = avg_B.to(compute_dtype)

                r_avg_A = avg_A_f32.shape[0]  # = model_rank_A
                r_avg_B = avg_B_f32.shape[1]  # = model_rank_B

                if r_avg_A == r_avg_B:
                    delta_W = avg_B_f32 @ avg_A_f32
                    effective_r = r_avg_A
                else:
                    effective_r = min(r_avg_A, r_avg_B)
                    if r_avg_A > r_avg_B:
                        proj_A = avg_A_f32[:r_avg_B, :]    # [r_B, D_in]
                        proj_B = avg_B_f32                  # [D_out, r_B]
                    else:
                        proj_A = avg_A_f32                 # [r_A, D_in]
                        proj_B = avg_B_f32[:, :r_avg_A]   # [D_out, r_A]
                    delta_W = proj_B @ proj_A  # [D_out, D_in]

                # SVD rank-r approximation
                U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
                min_r = min(r_avg_A, r_avg_B)
                new_A = Vh[:min_r, :].to(orig_dtype)                # [min_r, D_in]
                new_B = (U[:, :min_r] * S[:min_r]).to(orig_dtype)  # [D_out, min_r]

                # 信息保留率
                total_energy = (S ** 2).sum()
                retained_energy = (S[:min_r] ** 2).sum()
                retention = (retained_energy / total_energy * 100).item() if total_energy > 0 else 100.0

                # 扩展 A 到 model_rank_A（MergedLinear 有 2×rank 分量）
                if new_A.shape[0] < model_rank_A and model_rank_A % new_A.shape[0] == 0:
                    repeat_times = model_rank_A // new_A.shape[0]
                    new_A = new_A.repeat(repeat_times, 1)

                # 扩展 B 到 model_rank_B
                if new_B.shape[1] < model_rank_B and model_rank_B % new_B.shape[1] == 0:
                    repeat_times = model_rank_B // new_B.shape[1]
                    new_B = new_B.repeat(1, repeat_times)

                self.logger.debug(
                    f"[Adapt] {module_name}: N={N} avg→new_A={new_A.shape} new_B={new_B.shape} "
                    f"energy={retention:.1f}%"
                )

                adapted_state[model_key_A] = new_A
                adapted_state[model_key_B] = new_B
                svd_adapted += 1

            # Step 4: 加载适配后的状态
            if adapted_state:
                self.model.load_state_dict(adapted_state, strict=False)
                self.logger.info(
                    f"Loaded {len(adapted_state)} LoRA parameters from aggregator "
                    f"(SVD adapted: {svd_adapted} modules, unmatched: {len(unmatched_keys)})"
                )
                if unmatched_keys:
                    self.logger.warning(
                        f"Unmatched LoRA keys ({len(unmatched_keys)}): {unmatched_keys[:5]}..."
                    )
            else:
                self.logger.warning(
                    f"No matching LoRA parameters found to load. "
                    f"Unmatched keys: {unmatched_keys[:5]}..., "
                    f"Model lookup keys sample: {list(model_lora_lookup.keys())[:3]}"
                )

        except Exception as e:
            self.logger.error(f"Failed to load LoRA state: {e}", exc_info=True)

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_loss = self.total_loss / self.total_requests if self.total_requests > 0 else 0.0
        cum_avg_loss = self.cumulative_loss / self.cumulative_requests if self.cumulative_requests > 0 else 0.0
        return {
            'total_requests': self.total_requests,
            'average_loss': avg_loss,
            'cumulative_requests': self.cumulative_requests,
            'cumulative_average_loss': cum_avg_loss,
            'device': str(self.device),
            'cut_layer': self.cut_layer,
            'lora_rank': self.lora_rank
        }

    def reset_statistics(self):
        """重置统计信息"""
        self.total_requests = 0
        self.total_loss = 0.0

    def __repr__(self) -> str:
        return f"CentralServer(cut_layer={self.cut_layer}, lora_rank={self.lora_rank}, device={self.device})"
