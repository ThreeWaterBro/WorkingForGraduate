#!/usr/bin/env python3
"""
批量评估脚本

对所有有 checkpoint 但缺失评估文件的实验，运行 eval_from_checkpoint.py 生成评估

用法:
    python batch_eval.py [--exp-dir EXP_DIR]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def run_eval_for_exp(exp_dir: Path, device: str = 'cuda:0') -> bool:
    """运行评估脚本"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {exp_dir.name}")
    print(f"{'='*60}")

    # 检查是否有 checkpoint_final 目录
    ckpt_dir = exp_dir / 'checkpoint_final'
    if not ckpt_dir.exists():
        print(f"  ERROR: No checkpoint_final directory")
        return False

    # 检查必要的文件
    required_files = ['central_server_model.pt', 'training_config.json']
    missing = [f for f in required_files if not (ckpt_dir / f).exists()]
    if missing:
        print(f"  ERROR: Missing files: {missing}")
        return False

    # 加载 training_config 获取设备信息
    import json
    config_path = ckpt_dir / 'training_config.json'
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 获取设备
    if 'device' in config:
        device = config['device']
    else:
        device = 'cuda:0'

    # 获取模型名
    model_name = config.get('model_name', 'gpt2')

    print(f"  Model: {model_name}")
    print(f"  Dataset: {config.get('dataset', 'e2e_nlg')}")
    print(f"  Device: {device}")

    # 构建命令
    script_dir = Path(__file__).parent
    eval_script = script_dir / 'eval_from_checkpoint.py'

    if not eval_script.exists():
        print(f"  ERROR: eval_from_checkpoint.py not found")
        return False

    cmd = [
        sys.executable,  # 使用当前 Python 解释器
        str(eval_script),
        '--exp_dir', str(exp_dir),
        '--device', device,
        '--beam', str(config.get('beam', 10)),
    ]

    print(f"  Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=14400,  # 4 小时超时
        )

        if result.returncode == 0:
            print(f"  SUCCESS: Evaluation completed")
            print(f"  stdout: {result.stdout[-500:] if len(result.stdout) > 500 else result.stdout}")
            return True
        else:
            print(f"  ERROR: Evaluation failed with code {result.returncode}")
            print(f"  stderr: {result.stderr[-500:] if len(result.stderr) > 500 else result.stderr}")
            return False

    except subprocess.TimeoutExpired:
        print(f"  ERROR: Evaluation timed out (4 hours)")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='批量评估脚本')
    parser.add_argument('--exp-dir', '-e', type=str, default=None,
                        help='指定实验目录')
    parser.add_argument('--all', '-a', action='store_true',
                        help='处理所有有 checkpoint 但缺失评估的实验')
    parser.add_argument('--device', '-d', type=str, default='cuda:0',
                        help='GPU 设备')
    args = parser.parse_args()

    # 实验根目录
    exp_root = Path(__file__).parent.parent / 'elastic_split' / 'exp'

    if args.exp_dir:
        exp_dirs = [Path(args.exp_dir)]
    elif args.all:
        exp_dirs = [d for d in exp_root.iterdir() if d.is_dir()]
    else:
        # 默认处理有 checkpoint 但缺失评估文件的实验
        exp_dirs = []
        for d in exp_root.iterdir():
            if not d.is_dir():
                continue

            # 检查是否有 checkpoint_final
            ckpt_dir = d / 'checkpoint_final'
            if not ckpt_dir.exists():
                continue

            # 检查是否缺失评估文件
            finetuned_file = d / 'eval_finetuned.json'
            if not finetuned_file.exists():
                exp_dirs.append(d)

    print(f"Found {len(exp_dirs)} experiments to evaluate")

    success = 0
    failed = 0

    for exp_dir in sorted(exp_dirs):
        if run_eval_for_exp(exp_dir, args.device):
            success += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"Evaluation Summary:")
    print(f"  Success: {success}")
    print(f"  Failed: {failed}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
