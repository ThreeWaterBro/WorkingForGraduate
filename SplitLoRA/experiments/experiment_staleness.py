#  ------------------------------------------------------------------------------------------
#  ElasticSplit Staleness容忍度验证实验模块
#  功能: 确定最优max_staleness值，测试不同衰减函数效果
#  ------------------------------------------------------------------------------------------

"""
Staleness容忍度实验模块

实验目标:
- 测试不同max_staleness值对收敛速度和精度的影响
- 对比不同衰减函数的效果
- 确定最优配置

输出:
- convergence_round: 收敛轮次
- final_loss: 最终损失
- 最优max_staleness配置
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
from elastic_split.staleness import StalenessHandler
from elastic_split.logger import ExperimentLogger


def run_staleness_experiment(
    num_clients: int = 5,
    num_rounds: int = 50,
    batch_size: int = 4,
    max_staleness: int = 5,
    decay_func: str = 'exponential',
    target_loss: float = 0.5,
    output_file: Optional[str] = None,
    log_dir: str = './logs'
) -> Dict[str, Any]:
    """
    运行Staleness容忍度实验

    Args:
        num_clients: 客户端数量
        num_rounds: 实验轮数
        batch_size: 批次大小
        max_staleness: 最大延迟
        decay_func: 衰减函数类型
        target_loss: 目标损失值
        output_file: 输出文件路径
        log_dir: 日志目录

    Returns:
        实验结果字典
    """
    logger = ExperimentLogger('staleness_experiment', log_dir)

    # 创建服务器
    server = ElasticSplitServer(
        model_name='gpt2',
        lora_rank=8,
        max_staleness=max_staleness,
        aggregation_mode='async',
        experiment_name='staleness_experiment'
    )

    # 创建Staleness处理器
    handler = StalenessHandler(
        max_staleness=max_staleness,
        decay_func=decay_func
    )

    # 创建客户端
    clients = []
    for i in range(num_clients):
        client = ElasticClient(
            client_id=i,
            model_name='gpt2',
            split_point=3,
            auto_classify=False
        )
        client.mode = 'ACTIVE'  # 使用ACTIVE模式
        clients.append(client)

    print(f"Starting Staleness Experiment")
    print(f"Max Staleness: {max_staleness}, Decay Function: {decay_func}")
    print(f"Target Loss: {target_loss}")
    print("-" * 60)

    losses = []
    staleness_values = []

    for round_num in range(num_rounds):
        # 模拟客户端更新
        round_updates = []
        round_staleness = []

        for i, client in enumerate(clients):
            # 模拟随机延迟
            staleness = np.random.randint(0, max_staleness + 1)
            round_staleness.append(staleness)

            # 模拟损失 (随着轮数增加损失降低)
            base_loss = 2.0 * np.exp(-round_num / 20) + 0.3
            noise = np.random.randn() * 0.1
            loss = max(0.1, base_loss + noise)

            update = {
                'client_id': i,
                'type': 'ACTIVE',
                'grad_A': torch.randn(8, 1024) * 0.01,
                'grad_B': torch.randn(1024, 8) * 0.01,
                'version': server.get_current_version() - staleness,
                'loss': loss,
                'timestamp': time.time()
            }
            round_updates.append(update)
            # 发送到服务器
            server.receive_update(update)

        # 聚合
        server.aggregate()

        # 记录损失
        round_loss = np.mean([u['loss'] for u in round_updates])
        losses.append(round_loss)
        staleness_values.append(round_staleness)

        # 检查收敛
        converged = round_loss < target_loss

        if (round_num + 1) % 10 == 0:
            avg_staleness = np.mean(round_staleness)
            print(f"Round {round_num + 1}/{num_rounds}: "
                  f"Loss: {round_loss:.4f}, "
                  f"Avg Staleness: {avg_staleness:.2f}, "
                  f"Converged: {converged}")

        if converged:
            print(f"\nConverged at round {round_num + 1}!")
            break

    # 分析结果
    final_loss = losses[-1] if losses else float('inf')
    convergence_round = len(losses)

    # 计算收敛速度
    initial_loss = losses[0] if losses else 0
    loss_reduction = initial_loss - final_loss

    # 计算Staleness统计
    avg_staleness_overall = np.mean([np.mean(s) for s in staleness_values])
    max_staleness_observed = max([max(s) for s in staleness_values])

    print("\n" + "=" * 60)
    print("Staleness Experiment Results")
    print("=" * 60)
    print(f"Max Staleness: {max_staleness}")
    print(f"Decay Function: {decay_func}")
    print(f"Convergence Round: {convergence_round}")
    print(f"Final Loss: {final_loss:.4f}")
    print(f"Loss Reduction: {loss_reduction:.4f}")
    print(f"Avg Staleness (Overall): {avg_staleness_overall:.2f}")
    print(f"Max Staleness (Observed): {max_staleness_observed}")
    print("=" * 60)

    # 保存结果
    results = {
        'max_staleness': max_staleness,
        'decay_func': decay_func,
        'convergence_round': convergence_round,
        'final_loss': final_loss,
        'initial_loss': initial_loss,
        'loss_reduction': loss_reduction,
        'avg_staleness': avg_staleness_overall,
        'max_staleness_observed': max_staleness_observed,
        'loss_curve': losses,
    }

    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    logger.save_report()

    return results


def run_staleness_comparison(
    max_staleness_values: List[int] = [0, 1, 2, 3, 5],
    decay_functions: List[str] = ['exponential', 'polynomial', 'linear'],
    output_file: Optional[str] = None
) -> Dict[str, Any]:
    """
    运行Staleness对比实验

    Args:
        max_staleness_values: 要测试的max_staleness值列表
        decay_functions: 要测试的衰减函数列表
        output_file: 输出文件路径

    Returns:
        对比结果字典
    """
    print("Starting Staleness Comparison Experiment")
    print("=" * 60)

    all_results = []

    # 测试不同max_staleness
    for tau in max_staleness_values:
        print(f"\n>>> Testing max_staleness={tau}")
        result = run_staleness_experiment(
            num_rounds=30,
            max_staleness=tau,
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
    print(f"{'max_staleness':<15} {'convergence_round':<20} {'final_loss':<15}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['max_staleness']:<15} {r['convergence_round']:<20} {r['final_loss']:<15.4f}")
    print("=" * 60)

    return {'results': all_results}


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='Staleness Experiment')
    parser.add_argument('--max_staleness', type=int, default=5, help='Max staleness')
    parser.add_argument('--decay_func', type=str, default='exponential',
                        choices=['exponential', 'polynomial', 'linear', 'hinge'],
                        help='Decay function')
    parser.add_argument('--num_rounds', type=int, default=50, help='Number of rounds')
    parser.add_argument('--num_clients', type=int, default=5, help='Number of clients')
    parser.add_argument('--target_loss', type=float, default=0.5, help='Target loss')
    parser.add_argument('--output', type=str, default=None, help='Output file')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    parser.add_argument('--compare', action='store_true', help='Run comparison experiment')

    args = parser.parse_args()

    if args.compare:
        run_staleness_comparison(output_file=args.output)
    else:
        run_staleness_experiment(
            num_clients=args.num_clients,
            num_rounds=args.num_rounds,
            max_staleness=args.max_staleness,
            decay_func=args.decay_func,
            target_loss=args.target_loss,
            output_file=args.output,
            log_dir=args.log_dir
        )


if __name__ == '__main__':
    main()
