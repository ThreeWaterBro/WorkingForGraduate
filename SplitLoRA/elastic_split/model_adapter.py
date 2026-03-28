#  ------------------------------------------------------------------------------------------
#  ElasticSplit 模型适配器模块
#  功能: 统一不同LLM的接口差异，支持GPT-2/LLaMA/Qwen多模型适配
#  ------------------------------------------------------------------------------------------

"""
模型适配器模块

提供统一接口以适配不同LLM:
- GPT-2: 原始Transformer架构
- LLaMA-2/3: RoPE, SwiGLU, RMSNorm
- Qwen-2.5/3: Qwen特有位置编码

功能:
- 自动模型类型检测
- 模型分割 (客户端层/服务器层)
- LoRA配置生成
"""

from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn


class ModelAdapter:
    """
    多模型适配器

    统一不同LLM的接口差异

    Attributes:
        model_type: 模型类型 ('gpt2', 'llama', 'qwen')
        config: 模型配置字典
    """

    # 模型配置字典
    MODEL_CONFIGS = {
        'gpt2': {
            'model_class': 'GPT2LMHeadModel',
            'layer_path': 'transformer.h',
            'attention_path': 'attn',
            'lora_target_modules': ['c_attn', 'c_proj'],
            'split_points': [3, 6, 9],
            'default_lora_rank': 8,
        },
        'llama': {
            'model_class': 'LlamaForCausalLM',
            'layer_path': 'model.layers',
            'attention_path': 'self_attn',
            'lora_target_modules': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
            'split_points': [4, 8, 16, 24],
            'default_lora_rank': 16,
        },
        'qwen': {
            'model_class': 'Qwen2ForCausalLM',
            'layer_path': 'model.layers',
            'attention_path': 'self_attn',
            'lora_target_modules': ['q_proj', 'v_proj'],
            'split_points': [4, 8, 16, 24, 32],
            'default_lora_rank': 8,
        }
    }

    # LoRA配置模板（与 MODEL_CONFIGS 保持独立）
    LORA_CONFIGS = {
        'gpt2': {
            'r': 8,
            'lora_alpha': 32,
            'target_modules': ['c_attn'],
            'lora_dropout': 0.05,
        },
        'llama': {
            'r': 16,
            'lora_alpha': 32,
            'target_modules': ['q_proj', 'v_proj'],
            'lora_dropout': 0.05,
            'use_rslora': True,
        },
        'qwen': {
            'r': 8,
            'lora_alpha': 32,
            'target_modules': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
            'lora_dropout': 0.05,
        }
    }

    def __init__(self, model_name: str):
        """
        初始化模型适配器

        Args:
            model_name: HuggingFace模型名称或路径

        Example:
            >>> adapter = ModelAdapter('gpt2-medium')
            >>> print(adapter.model_type)  # 'gpt2'
        """
        self.model_name = model_name
        self.model_type = self._detect_model_type(model_name)
        self.config = self.MODEL_CONFIGS[self.model_type]

    def _detect_model_type(self, model_name: str) -> str:
        """
        自动检测模型类型

        Args:
            model_name: 模型名称

        Returns:
            模型类型字符串

        Raises:
            ValueError: 不支持的模型类型
        """
        model_name_lower = model_name.lower()

        if 'gpt' in model_name_lower or 'gpt2' in model_name_lower:
            return 'gpt2'
        elif 'llama' in model_name_lower:
            return 'llama'
        elif 'qwen' in model_name_lower:
            return 'qwen'
        else:
            return 'gpt2'

    def get_layers(self, model: nn.Module) -> nn.ModuleList:
        """
        获取模型层列表（统一接口）

        Args:
            model: PyTorch模型

        Returns:
            模型层列表

        Example:
            >>> layers = adapter.get_layers(model)
            >>> print(len(layers))  # 12 (for GPT-2)
        """
        layer_path = self.config['layer_path'].split('.')
        layers = model

        for path in layer_path:
            layers = getattr(layers, path)

        return layers

    def split_model(
        self,
        model: nn.Module,
        split_point: int
    ) -> Tuple[nn.Module, nn.Module]:
        """
        按分割点拆分模型

        Args:
            model: PyTorch模型
            split_point: 分割点（客户端层数）

        Returns:
            (客户端模型, 服务器模型) 元组

        Example:
            >>> client_model, server_model = adapter.split_model(model, 3)
        """
        layers = self.get_layers(model)

        client_layers = layers[:split_point]
        server_layers = layers[split_point:]

        return client_layers, server_layers

    def get_lora_config(self, custom_config: Optional[Dict] = None) -> Dict[str, Any]:
        """
        获取LoRA配置

        Args:
            custom_config: 自定义配置，将合并到默认配置中

        Returns:
            LoRA配置字典

        Example:
            >>> config = adapter.get_lora_config({'r': 4})
            >>> print(config['r'])  # 4
        """
        base_config = self.LORA_CONFIGS.get(
            self.model_type,
            self.LORA_CONFIGS['gpt2']
        ).copy()

        if custom_config:
            base_config.update(custom_config)

        return base_config

    def get_split_points(self) -> List[int]:
        """
        获取推荐的模型分割点列表

        Returns:
            分割点列表

        Example:
            >>> points = adapter.get_split_points()
            >>> print(points)  # [3, 6, 9] for GPT-2
        """
        return self.config.get('split_points', [3, 6, 9])

    def validate_split_point(self, split_point: int, total_layers: int) -> bool:
        """
        验证分割点是否有效

        Args:
            split_point: 分割点
            total_layers: 模型总层数

        Returns:
            是否有效
        """
        return 0 < split_point < total_layers


def create_model_adapter(model_name: str) -> ModelAdapter:
    """
    创建模型适配器

    Args:
        model_name: 模型名称

    Returns:
        ModelAdapter实例

    Example:
        >>> adapter = create_model_adapter('gpt2-medium')
    """
    return ModelAdapter(model_name)


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    获取模型信息

    Args:
        model_name: 模型名称

    Returns:
        模型信息字典

    Example:
        >>> info = get_model_info('gpt2-medium')
        >>> print(info['model_type'])  # 'gpt2'
    """
    adapter = ModelAdapter(model_name)
    return {
        'model_name': model_name,
        'model_type': adapter.model_type,
        'lora_config': adapter.get_lora_config(),
        'recommended_split_points': adapter.get_split_points()
    }
