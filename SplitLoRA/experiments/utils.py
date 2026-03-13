#  ------------------------------------------------------------------------------------------
#  ElasticSplit 实验工具模块
#  功能: 公共实验工具函数
#  ------------------------------------------------------------------------------------------

"""
实验工具模块

提供公共实验工具函数:
- 随机种子设置
- 数据生成
- 结果分析
- 可视化
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List, Optional
import json
import os


def set_seed(seed: int = 42):
    """
    设置随机种子，确保实验可复现性

    Args:
        seed: 随机种子值

    Example:
        >>> set_seed(42)
        >>> # 后续随机操作结果可复现
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate_synthetic_data(
    num_samples: int,
    vocab_size: int = 50257,
    seq_len: int = 512,
    batch_size: int = 4
) -> Dict[str, torch.Tensor]:
    """
    生成合成数据用于实验

    Args:
        num_samples: 样本数量
        vocab_size: 词表大小
        seq_len: 序列长度
        batch_size: 批次大小

    Returns:
        包含 input_ids, labels, mask 的字典

    Example:
        >>> data = generate_synthetic_data(100)
        >>> print(data['input_ids'].shape)  # torch.Size([4, 512])
    """
    num_batches = num_samples // batch_size

    input_ids = torch.randint(0, vocab_size, (num_batches, seq_len))
    labels = torch.randint(0, vocab_size, (num_batches, seq_len))
    mask = torch.ones(num_batches, seq_len)

    return {
        'input_ids': input_ids,
        'labels': labels,
        'mask': mask
    }


def compute_gradient_norm(grad: torch.Tensor) -> float:
    """
    计算梯度范数

    Args:
        grad: 梯度张量

    Returns:
        梯度范数

    Example:
        >>> norm = compute_gradient_norm(grad)
        >>> print(norm)  # 0.1234
    """
    return torch.norm(grad).item()


def load_experiment_results(result_dir: str) -> List[Dict]:
    """
    加载实验结果

    Args:
        result_dir: 结果目录路径

    Returns:
        实验结果列表

    Example:
        >>> results = load_experiment_results('./results')
    """
    results = []
    for file in os.listdir(result_dir):
        if file.endswith('.json'):
            with open(os.path.join(result_dir, file), 'r') as f:
                results.append(json.load(f))
    return results


def compare_results(
    baseline: Dict[str, Any],
    experiment: Dict[str, Any],
    metrics: List[str]
) -> Dict[str, Dict]:
    """
    对比基准和实验结果

    Args:
        baseline: 基准结果
        experiment: 实验结果
        metrics: 要对比的指标列表

    Returns:
        对比结果字典

    Example:
        >>> comparison = compare_results(baseline, experiment, ['loss', 'accuracy'])
    """
    comparison = {}
    for metric in metrics:
        if metric in baseline and metric in experiment:
            base_val = baseline[metric]
            exp_val = experiment[metric]
            improvement = (base_val - exp_val) / (base_val + 1e-8) * 100
            comparison[metric] = {
                'baseline': base_val,
                'experiment': exp_val,
                'improvement_pct': improvement
            }
    return comparison


def print_comparison_table(comparison: Dict[str, Dict]):
    """
    打印对比结果表格

    Args:
        comparison: 对比结果字典

    Example:
        >>> print_comparison_table(comparison)
    """
    print("=" * 70)
    print(f"{'Metric':<20} {'Baseline':<15} {'Experiment':<15} {'Improvement':<15}")
    print("-" * 70)
    for metric, values in comparison.items():
        print(f"{metric:<20} {values['baseline']:<15.4f} "
              f"{values['experiment']:<15.4f} {values['improvement_pct']:+.2f}%")
    print("=" * 70)


def save_config(config: Dict[str, Any], output_path: str):
    """
    保存实验配置

    Args:
        config: 配置字典
        output_path: 输出文件路径

    Example:
        >>> save_config(config, './config.json')
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载实验配置

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典

    Example:
        >>> config = load_config('./config.json')
    """
    with open(config_path, 'r') as f:
        return json.load(f)


class MetricsTracker:
    """
    指标跟踪器

    用于在实验过程中跟踪各项指标
    """

    def __init__(self):
        """初始化跟踪器"""
        self.metrics = {}
        self.history = {}

    def update(self, name: str, value: float):
        """
        更新指标

        Args:
            name: 指标名称
            value: 指标值
        """
        if name not in self.history:
            self.history[name] = []
        self.history[name].append(value)
        self.metrics[name] = value

    def get(self, name: str) -> float:
        """
        获取当前指标值

        Args:
            name: 指标名称

        Returns:
            指标值
        """
        return self.metrics.get(name)

    def get_history(self, name: str) -> List[float]:
        """
        获取指标历史

        Args:
            name: 指标名称

        Returns:
            指标历史列表
        """
        return self.history.get(name, [])

    def get_average(self, name: str) -> float:
        """
        获取指标平均值

        Args:
            name: 指标名称

        Returns:
            平均值
        """
        history = self.get_history(name)
        return sum(history) / len(history) if history else 0.0

    def reset(self):
        """重置所有指标"""
        self.metrics = {}
        self.history = {}

    def summary(self) -> Dict[str, Any]:
        """
        获取指标摘要

        Returns:
            包含各指标摘要的字典
        """
        summary = {}
        for name, history in self.history.items():
            if history:
                summary[name] = {
                    'current': history[-1],
                    'mean': sum(history) / len(history),
                    'min': min(history),
                    'max': max(history),
                    'count': len(history)
                }
        return summary
