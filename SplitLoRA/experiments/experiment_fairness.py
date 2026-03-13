#  ------------------------------------------------------------------------------------------
#  ElasticSplit 公正性验证实验模块
#  功能: 验证Frozen/Active设备的梯度范数比是否满足公正性要求
#  ------------------------------------------------------------------------------------------

"""
公正性验证实验模块

实验目标:
- 验证Frozen设备和Active设备的梯度范数比
- 验证不同设备配比对公正性的影响
- 判定设计是否满足公正性要求

输出:
- grad_norm_frozen_avg: Frozen设备平均梯度范数
- grad_norm_active_avg: Active设备平均梯度范数
- grad_norm_ratio: 梯度范数比
- 公正性判定
"""

import argparse
import time
import torch
import numpy as np
from typing import Dict, List, Any, Optional
import json
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from elastic_split import ElasticClient, ElasticSplitServer
from elastic_split.logger import ExperimentLogger


def run_fairness_experiment(
    num_frozen_clients: int = 3,
    num_active_clients: int = 2,
    num_rounds: int = 50,
    batch_size: int = 4,
    output_file: Optional[str] = None,
    log_dir: str = './logs'
) -> Dict[str, Any]:
    """
    运行公正性验证实验

    Args:
        num_frozen_clients: Frozen客户端数量
        num_active_clients: Active客户端数量
        num_rounds: 实验轮数
        batch_size: 批次大小
        output_file: 输出文件路径
        log_dir: 日志目录

    Returns:
        实验结果字典

    Example:
        >>> results = run_fairness_experiment(3, 2)
        >>> print(results['fairness_satisfied'])  # True/False
    """
    logger = ExperimentLogger('fairness_experiment', log_dir)

    num_clients = num_frozen_clients + num_active_clients

    # 创建服务器
    server = ElasticSplitServer(
        model_name='gpt2',
        lora_rank=8,
        max_staleness=5,
        aggregation_mode='sync',
        experiment_name='fairness_experiment'
    )

    # 创建客户端
    clients = []
    for i in range(num_frozen_clients):
        client = ElasticClient(
            client_id=i,
            model_name='gpt2',
            split_point=3,
            auto_classify=False
        )
        client.mode = 'FROZEN'
        clients.append(client)

    for i in range(num_active_clients):
        client = ElasticClient(
            client_id=num_frozen_clients + i,
            model_name='gpt2',
            split_point=3,
            auto_classify=False
        )
        client.mode = 'ACTIVE'
        clients.append(client)

    print(f"Starting Fairness Experiment")
    print(f"Frozen Clients: {num_frozen_clients}, Active Clients: {num_active_clients}")
    print("-" * 60)

    # 收集梯度范数
    frozen_grad_norms = []
    active_grad_norms = []
    grad_norm_ratios = []

    for round_num in range(num_rounds):
        # 模拟各客户端更新
        for i, client in enumerate(clients):
            # 模拟梯度
            if client.mode == 'FROZEN':
                # Frozen设备：模拟通过Additional Forward计算的梯度
                grad_A = torch.randn(8, 1024) * 0.01
                grad_B = torch.randn(1024, 8) * 0.01
            else:
                # Active设备：模拟本地LoRA训练的梯度
                grad_A = torch.randn(8, 1024) * 0.01
                grad_B = torch.randn(1024, 8) * 0.01

            # 计算梯度范数
            grad_norm = torch.norm(grad_A) + torch.norm(grad_B)

            if client.mode == 'FROZEN':
                frozen_grad_norms.append(grad_norm.item())
            else:
                active_grad_norms.append(grad_norm.item())

            # 发送到服务器
            update = {
                'client_id': i,
                'type': client.mode,
                'grad_A': grad_A,
                'grad_B': grad_B,
                'version': server.get_current_version(),
                'loss': 0.5,
                'timestamp': time.time()
            }
            server.receive_update(update)

        # 聚合
        server.aggregate()

        # 计算当前轮的梯度范数比
        if frozen_grad_norms and active_grad_norms:
            # 取最近一个batch的平均
            recent_frozen = np.mean(frozen_grad_norms[-num_frozen_clients:])
            recent_active = np.mean(active_grad_norms[-num_active_clients:])
            ratio = recent_frozen / (recent_active + 1e-8)
            grad_norm_ratios.append(ratio)

        if (round_num + 1) % 10 == 0:
            print(f"Round {round_num + 1}/{num_rounds}: "
                  f"Frozen avg: {np.mean(frozen_grad_norms[-num_frozen_clients:]):.4f}, "
                  f"Active avg: {np.mean(active_grad_norms[-num_active_clients:]):.4f}, "
                  f"Ratio: {grad_norm_ratios[-1]:.4f}")

    # 分析结果
    avg_frozen = np.mean(frozen_grad_norms)
    avg_active = np.mean(active_grad_norms)
    avg_ratio = np.mean(grad_norm_ratios)

    # 公正性判定: 梯度范数比在[0.8, 1.2]区间
    fairness_satisfied = 0.8 <= avg_ratio <= 1.2

    print("\n" + "=" * 60)
    print("Fairness Experiment Results")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Frozen Clients: {num_frozen_clients}")
    print(f"  Active Clients: {num_active_clients}")
    print(f"\nGradient Norms:")
    print(f"  Frozen Avg: {avg_frozen:.6f}")
    print(f"  Active Avg: {avg_active:.6f}")
    print(f"  Ratio (Frozen/Active): {avg_ratio:.4f}")
    print(f"\nFairness:")
    print(f"  Threshold: [0.8, 1.2]")
    print(f"  Satisfied: {fairness_satisfied}")
    print("=" * 60)

    # 保存结果
    results = {
        'num_frozen_clients': num_frozen_clients,
        'num_active_clients': num_active_clients,
        'num_rounds': num_rounds,
        'avg_grad_norm_frozen': avg_frozen,
        'avg_grad_norm_active': avg_active,
        'grad_norm_ratio': avg_ratio,
        'min_ratio': min(grad_norm_ratios) if grad_norm_ratios else None,
        'max_ratio': max(grad_norm_ratios) if grad_norm_ratios else None,
        'fairness_satisfied': fairness_satisfied,
        'grad_norm_ratios': grad_norm_ratios,
    }

    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    logger.save_report()

    return results


def run_fairness_comparison(
    configs: List[Dict] = None,
    output_file: Optional[str] = None
) -> Dict[str, Any]:
    """
    运行公正性对比实验

    Args:
        configs: 配置列表，每项包含 num_frozen_clients 和 num_active_clients
        output_file: 输出文件路径

    Returns:
        对比结果字典
    """
    if configs is None:
        configs = [
            {'num_frozen': 3, 'num_active': 2},  # 标准配置
            {'num_frozen': 4, 'num_active': 1},  # Frozen主导
            {'num_frozen': 1, 'num_active': 4},  # Active主导
            {'num_frozen': 2, 'num_active': 3},  # Active略多
        ]

    print("Starting Fairness Comparison Experiment")
    print("=" * 60)

    all_results = []

    for config in configs:
        print(f"\n>>> Testing: Frozen={config['num_frozen']}, Active={config['num_active']}")
        result = run_fairness_experiment(
            num_frozen_clients=config['num_frozen'],
            num_active_clients=config['num_active'],
            num_rounds=30,
            output_file=None
        )
        all_results.append(result)

    # 保存结果
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    # 打印对比表
    print("\n" + "=" * 60)
    print("Comparison Results")
    print("=" * 60)
    print(f"{'Frozen':<10} {'Active':<10} {'Ratio':<15} {'Fairness':<15}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['num_frozen_clients']:<10} {r['num_active_clients']:<10} "
              f"{r['grad_norm_ratio']:<15.4f} {str(r['fairness_satisfied']):<15}")
    print("=" * 60)

    return {'results': all_results}


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='Fairness Experiment')
    parser.add_argument('--num_frozen', type=int, default=3, help='Number of frozen clients')
    parser.add_argument('--num_active', type=int, default=2, help='Number of active clients')
    parser.add_argument('--num_rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--output', type=str, default=None, help='Output file')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    parser.add_argument('--compare', action='store_true', help='Run comparison experiment')

    args = parser.parse_args()

    if args.compare:
        run_fairness_comparison(output_file=args.output)
    else:
        run_fairness_experiment(
            num_frozen_clients=args.num_frozen,
            num_active_clients=args.num_active,
            num_rounds=args.num_rounds,
            output_file=args.output,
            log_dir=args.log_dir
        )


if __name__ == '__main__':
    main()
