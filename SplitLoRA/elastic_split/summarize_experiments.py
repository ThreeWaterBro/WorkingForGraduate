#!/usr/bin/env python3
"""
实验结果汇总脚本

扫描 SplitLoRA/elastic_split/exp/ 目录下的所有实验，
收集关键指标生成 summary.csv 文件。

用法:
    python summarize_experiments.py [--output OUTPUT_DIR]

输出:
    summary.csv - 包含所有实验的关键指标
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# 实验根目录
EXP_ROOT = Path(__file__).parent.parent / 'elastic_split' / 'exp'

# 需要收集的指标
METRIC_KEYS = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'ROUGE-L', 'METEOR', 'NIST', 'CIDEr']

# CSV 列定义
CSV_COLUMNS = [
    'exp_name', 'model', 'dataset', 'num_clients', 'cut_layer',
    'lora_rank', 'heterogeneous', 'heterogeneous_ranks',
    'finetuned_BLEU-4', 'finetuned_ROUGE-L', 'finetuned_METEOR', 'finetuned_CIDEr',
    'baseline_BLEU-4', 'baseline_ROUGE-L',
    'num_samples', 'has_finetuned_eval', 'has_baseline_eval',
    'checkpoint_complete', 'exp_timestamp'
]


def load_json(filepath: Path) -> Optional[Dict]:
    """安全加载 JSON 文件"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  Warning: Failed to load {filepath}: {e}")
        return None


def extract_metrics(metrics: Dict, prefix: str) -> Dict[str, Any]:
    """从 metrics 字典中提取关键指标"""
    result = {}
    for key in METRIC_KEYS:
        result[f'{prefix}_{key}'] = metrics.get(key, '')
    result[f'{prefix}_num_samples'] = metrics.get('num_samples', '')
    return result


def check_checkpoint_complete(exp_dir: Path) -> bool:
    """检查 checkpoint 是否完整"""
    ckpt_dir = exp_dir / 'checkpoint_final'
    required_files = ['central_server_model.pt', 'training_config.json']
    return all((ckpt_dir / f).exists() for f in required_files)


def parse_exp_name(exp_name: str) -> Dict[str, str]:
    """从实验名解析配置信息"""
    result = {
        'model': '',
        'dataset': '',
        'num_clients': '',
        'cut_layer': '',
        'heterogeneous_ranks': '',
    }

    parts = exp_name.split('_')
    for i, part in enumerate(parts):
        if part in ['gpt2', 'Qwen', 'Qwen3', 'gpt2.sm', 'gpt2-sm']:
            result['model'] = part
        elif part in ['e2e', 'e2e_nlg', 'dart', 'webnlg']:
            result['dataset'] = part
        elif part == 'cut' and i + 1 < len(parts):
            result['cut_layer'] = parts[i + 1]
        elif part == 'clients' and i > 0:
            result['num_clients'] = parts[i - 1]
        elif part == 'r' and i + 1 < len(parts):
            result['lora_rank'] = parts[i + 1]
        elif part == 'heterogeneous' or 'heter' in part.lower():
            result['heterogeneous'] = 'true'

    return result


def summarize_experiment(exp_dir: Path) -> Optional[Dict[str, Any]]:
    """汇总单个实验的结果"""
    exp_name = exp_dir.name
    print(f"Processing: {exp_name}")

    result = {'exp_name': exp_name}

    # 解析实验名获取配置
    parsed = parse_exp_name(exp_name)
    result.update(parsed)

    # 尝试从目录名中提取时间戳
    timestamp_match = []
    for part in exp_name.split('_'):
        if len(part) == 12 and part.isdigit():
            timestamp_match.append(part)
    result['exp_timestamp'] = timestamp_match[0] if timestamp_match else ''

    # 加载 training_config.json
    config_path = exp_dir / 'checkpoint_final' / 'training_config.json'
    config = load_json(config_path)
    if config:
        result['model'] = config.get('model_name', result.get('model', ''))
        result['dataset'] = config.get('dataset', result.get('dataset', ''))
        result['num_clients'] = config.get('num_clients', result.get('num_clients', ''))
        result['cut_layer'] = config.get('cut_layer', result.get('cut_layer', ''))
        result['lora_rank'] = config.get('lora_rank', result.get('lora_rank', ''))
        result['heterogeneous'] = str(config.get('enable_heterogeneous', ''))
        result['heterogeneous_ranks'] = config.get('heterogeneous_ranks', '')

    # 加载微调模型评估结果
    finetuned_path = exp_dir / 'eval_finetuned.json'
    finetuned_exists = finetuned_path.exists()
    result['has_finetuned_eval'] = finetuned_exists

    if finetuned_exists:
        finetuned = load_json(finetuned_path)
        if finetuned:
            result.update(extract_metrics(finetuned, 'finetuned'))
            result['num_samples'] = finetuned.get('num_samples', '')
        else:
            for key in METRIC_KEYS:
                result[f'finetuned_{key}'] = ''
    else:
        for key in METRIC_KEYS:
            result[f'finetuned_{key}'] = ''

    # 加载基线模型评估结果
    baseline_path = exp_dir / 'eval_baseline.json'
    baseline_exists = baseline_path.exists()
    result['has_baseline_eval'] = baseline_exists

    if baseline_exists:
        baseline = load_json(baseline_path)
        if baseline:
            result.update(extract_metrics(baseline, 'baseline'))
        else:
            for key in METRIC_KEYS:
                result[f'baseline_{key}'] = ''
    else:
        for key in METRIC_KEYS:
            result[f'baseline_{key}'] = ''

    # 检查 checkpoint 完整性
    result['checkpoint_complete'] = check_checkpoint_complete(exp_dir)

    return result


def main():
    parser = argparse.ArgumentParser(description='汇总实验结果')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出 CSV 文件路径 (默认: exp/summary.csv)')
    parser.add_argument('--exp-root', '-e', type=str, default=None,
                        help='实验目录根路径')
    args = parser.parse_args()

    # 确定输出路径
    if args.output:
        output_path = Path(args.output)
    else:
        exp_root = Path(args.exp_root) if args.exp_root else EXP_ROOT
        output_path = exp_root / 'summary.csv'

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 确定实验根目录
    if args.exp_root:
        exp_root = Path(args.exp_root)
    else:
        exp_root = EXP_ROOT

    print(f"Scanning experiments in: {exp_root}")
    print(f"Output will be saved to: {output_path}")
    print("-" * 60)

    # 扫描所有实验目录
    experiments = []
    if not exp_root.exists():
        print(f"Error: Experiment root directory not found: {exp_root}")
        sys.exit(1)

    for exp_dir in sorted(exp_root.iterdir()):
        if exp_dir.is_dir():
            result = summarize_experiment(exp_dir)
            if result:
                experiments.append(result)

    print("-" * 60)
    print(f"Found {len(experiments)} experiments")

    if not experiments:
        print("No experiments found!")
        sys.exit(1)

    # 写入 CSV
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for exp in experiments:
            # 确保所有列都存在
            row = {col: exp.get(col, '') for col in CSV_COLUMNS}
            writer.writerow(row)

    print(f"\nSummary saved to: {output_path}")

    # 打印汇总表
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)
    print(f"{'Exp Name':<50} {'BLEU-4':>10} {'ROUGE-L':>10} {'Complete':>8}")
    print("-" * 80)
    for exp in experiments:
        bleu4 = exp.get('finetuned_BLEU-4', '')
        rouge = exp.get('finetuned_ROUGE-L', '')
        complete = '✓' if exp.get('checkpoint_complete') else '✗'
        print(f"{exp['exp_name']:<50} {bleu4:>10} {rouge:>10} {complete:>8}")

    print("=" * 80)


if __name__ == '__main__':
    main()
