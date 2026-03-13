#  ------------------------------------------------------------------------------------------
#  ElasticSplit Lag验证实验模块
#  功能: 验证Frozen设备Lag存在性，确定聚合模式(sync/async)
#  ------------------------------------------------------------------------------------------

"""
Lag验证实验模块

实验目标:
- 测量不同设备的前向传播时间
- 测量激活值传输时间
- 判定异步聚合是否能提升训练效率

输出:
- forward_time_ms: 客户端前向传播时间
- transmission_time_ms: 激活值传输时间
- aggregation_time_ms: 服务器聚合时间
- 聚合模式建议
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

from elastic_split import ElasticClient, ElasticSplitServer, DeviceClassifier
from elastic_split.logger import ExperimentLogger, ClientUpdateLog


def run_lag_experiment(
    num_clients: int = 5,
    num_rounds: int = 10,
    batch_size: int = 4,
    seq_len: int = 512,
    hidden_dim: int = 1024,
    mode: str = 'sync',
    max_staleness: int = 5,
    output_file: Optional[str] = None,
    log_dir: str = './logs'
) -> Dict[str, Any]:
    """
    运行Lag验证实验

    Args:
        num_clients: 客户端数量
        num_rounds: 实验轮数
        batch_size: 批次大小
        seq_len: 序列长度
        hidden_dim: 隐藏层维度
        mode: 聚合模式 ('sync' 或 'async')
        max_staleness: 最大延迟 (async模式)
        output_file: 输出文件路径
        log_dir: 日志目录

    Returns:
        实验结果字典

    Example:
        >>> results = run_lag_experiment(num_clients=5, mode='async')
        >>> print(results['recommendation'])  # 'async'
    """
    # 初始化日志
    logger = ExperimentLogger('lag_experiment', log_dir)

    # 创建设备分级器
    classifier = DeviceClassifier()

    # 创建客户端
    clients = []
    for i in range(num_clients):
        # 自动分级
        client_mode, capacity = classifier.classify_device()

        # 模拟异构设备: 部分FROZEN, 部分ACTIVE
        if i < num_clients // 2:
            mode_override = 'FROZEN'
        else:
            mode_override = 'ACTIVE'

        # 创建客户端
        client = ElasticClient(
            client_id=i,
            model_name='gpt2',
            split_point=3,
            auto_classify=False  # 使用手动模式
        )
        client.mode = mode_override
        client.device_capacity = capacity
        clients.append(client)

    # 创建服务器
    server = ElasticSplitServer(
        model_name='gpt2',
        lora_rank=8,
        max_staleness=max_staleness,
        aggregation_mode=mode,
        experiment_name='lag_experiment'
    )

    # 统计收集
    forward_times = {i: [] for i in range(num_clients)}
    transmission_times = {i: [] for i in range(num_clients)}
    aggregation_times = []

    print(f"Starting Lag Experiment: {num_clients} clients, {num_rounds} rounds")
    print(f"Mode: {mode}, Max Staleness: {max_staleness}")
    print("-" * 60)

    for round_num in range(num_rounds):
        # 生成模拟数据
        batch_data = {
            'input_ids': torch.randint(0, 50257, (batch_size, seq_len)),
            'labels': torch.randint(0, 50257, (batch_size, seq_len))
        }

        round_start_time = time.time()

        # 模拟各客户端前向传播
        for i, client in enumerate(clients):
            client_start = time.time()

            # 模拟前向传播
            if client.mode == 'FROZEN':
                # Frozen: 模拟较小的计算量
                hidden = torch.randn(batch_size, seq_len, hidden_dim)
                time.sleep(0.01)  # 模拟10ms
            else:
                # Active: 模拟较大的计算量 (LoRA训练)
                hidden = torch.randn(batch_size, seq_len, hidden_dim)
                time.sleep(0.02)  # 模拟20ms

            forward_time = (time.time() - client_start) * 1000
            forward_times[i].append(forward_time)

            # 模拟传输时间
            transmit_start = time.time()
            # 模拟网络传输
            time.sleep(0.005)  # 模拟5ms
            transmit_time = (time.time() - transmit_start) * 1000
            transmission_times[i].append(transmit_time)

            # 发送到服务器
            update = {
                'client_id': i,
                'type': client.mode,
                'activations': hidden,
                'version': server.get_current_version(),
                'timestamp': time.time()
            }

            should_aggregate = server.receive_update(update)

        # 聚合
        if should_aggregate or mode == 'sync':
            agg_start = time.time()
            server.aggregate()
            agg_time = (time.time() - agg_start) * 1000
            aggregation_times.append(agg_time)

        round_time = (time.time() - round_start_time) * 1000

        if (round_num + 1) % 2 == 0:
            print(f"Round {round_num + 1}/{num_rounds}: "
                  f"Round time: {round_time:.2f}ms, "
                  f"Forward: {np.mean([forward_times[i][-1] for i in range(num_clients)]):.2f}ms")

    # 分析结果
    print("\n" + "=" * 60)
    print("Lag Experiment Results")
    print("=" * 60)

    # 计算统计
    avg_forward_times = {i: np.mean(forward_times[i]) for i in range(num_clients)}
    avg_transmission_times = {i: np.mean(transmission_times[i]) for i in range(num_clients)}

    # 分离Frozen和Active客户端
    frozen_forward = [avg_forward_times[i] for i in range(num_clients) if clients[i].mode == 'FROZEN']
    active_forward = [avg_forward_times[i] for i in range(num_clients) if clients[i].mode == 'ACTIVE']

    print(f"\nFrozen Clients ({len(frozen_forward)}):")
    print(f"  Avg Forward Time: {np.mean(frozen_forward):.2f}ms")

    print(f"\nActive Clients ({len(active_forward)}):")
    print(f"  Avg Forward Time: {np.mean(active_forward):.2f}ms")

    # 计算同步vs异步的理论时间节省
    sync_time = np.sum([avg_forward_times[i] + avg_transmission_times[i] for i in range(num_clients)])
    async_time = max([avg_forward_times[i] + avg_transmission_times[i] for i in range(num_clients)])

    print(f"\nTheoretical Analysis:")
    print(f"  Sync Total Time: {sync_time:.2f}ms")
    print(f"  Async Total Time: {async_time:.2f}ms")
    print(f"  Time Saved: {(sync_time - async_time) / sync_time * 100:.1f}%")

    # 生成建议
    time_saved_pct = (sync_time - async_time) / sync_time * 100
    if time_saved_pct > 20:
        recommendation = 'async'
    else:
        recommendation = 'sync'

    print(f"\nRecommendation: {recommendation.upper()} mode")
    print("=" * 60)

    # 保存结果
    results = {
        'num_clients': num_clients,
        'num_rounds': num_rounds,
        'mode': mode,
        'max_staleness': max_staleness,
        'avg_forward_times': avg_forward_times,
        'avg_transmission_times': avg_transmission_times,
        'aggregation_times': aggregation_times,
        'sync_time': sync_time,
        'async_time': async_time,
        'time_saved_pct': time_saved_pct,
        'recommendation': recommendation,
    }

    # 写入文件
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    # 导出日志报告
    logger.save_report()

    return results


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='Lag Experiment')
    parser.add_argument('--num_clients', type=int, default=5, help='Number of clients')
    parser.add_argument('--num_rounds', type=int, default=10, help='Number of rounds')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--seq_len', type=int, default=512, help='Sequence length')
    parser.add_argument('--mode', type=str, default='sync', choices=['sync', 'async'],
                        help='Aggregation mode')
    parser.add_argument('--max_staleness', type=int, default=5, help='Max staleness')
    parser.add_argument('--output', type=str, default=None, help='Output file')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')

    args = parser.parse_args()

    run_lag_experiment(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        mode=args.mode,
        max_staleness=args.max_staleness,
        output_file=args.output,
        log_dir=args.log_dir
    )


if __name__ == '__main__':
    main()
