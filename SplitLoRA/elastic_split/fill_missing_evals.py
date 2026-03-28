#!/usr/bin/env python3
"""
补充缺失的评估文件

对于已完成训练但缺失评估文件的实验，生成标准的 eval_finetuned.json 和 eval_baseline.json

用法:
    python fill_missing_evals.py [--exp-dir EXP_DIR]
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


def compute_bleu_n(references_list: List[List[str]], hypotheses: List[str], max_n: int = 4) -> Dict[str, float]:
    """计算 BLEU-1 到 BLEU-4"""
    def _ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    clipped_counts = [0] * max_n
    total_counts = [0] * max_n

    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        hyp_len = len(hyp_tokens)
        hyp_ngrams_list = [_ngrams(hyp_tokens, n) for n in range(1, max_n + 1)]

        ref_ngrams = Counter()
        for ref in refs:
            rt = ref.lower().split()
            for n in range(1, max_n + 1):
                for ng in _ngrams(rt, n):
                    ref_ngrams[ng] = max(ref_ngrams[ng], _ngrams(rt, n).count(ng))

        for n in range(max_n):
            hyp_ngrams = Counter(hyp_ngrams_list[n])
            for ng, cnt in hyp_ngrams.items():
                max_ref_ngrams = Counter()
                for ref in refs:
                    rt = ref.lower().split()
                    max_ref_ngrams[ng] = max(max_ref_ngrams[ng], _ngrams(rt, n).count(ng))
                clipped = {ng: min(cnt, max_ref_ngrams.get(ng, 0)) for ng in hyp_ngrams.keys()}
                clipped_counts[n] += sum(clipped.values())
                total_counts[n] += sum(hyp_ngrams.values())

    precisions = []
    for n in range(max_n):
        if total_counts[n] == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped_counts[n] / total_counts[n])

    hyp_lens = [len(h.lower().split()) for h in hypotheses]
    ref_lens = [min(len(ref.lower().split()) for ref in refs) for refs in references_list]

    avg_hyp_len = sum(hyp_lens) / len(hyp_lens) if hyp_lens else 0
    avg_ref_len = sum(ref_lens) / len(ref_lens) if ref_lens else 0

    if avg_hyp_len >= avg_ref_len:
        bp = 1.0
    else:
        bp = min(1.0, avg_hyp_len / avg_ref_len) if avg_ref_len > 0 else 0.0

    results = {}
    for n in range(1, max_n + 1):
        log_avg = 0.0
        for k in range(n):
            if precisions[k] == 0:
                log_avg = float('-inf')
                break
            log_avg += (1.0 / n) * (0.0 if precisions[k] <= 0 else __import__('math').log(precisions[k]))
        bleu_n = bp * __import__('math').exp(log_avg) if log_avg != float('-inf') else 0.0
        results[f'BLEU-{n}'] = round(bleu_n * 100, 2)

    return results


def compute_rouge_l(references_list: List[List[str]], hypotheses: List[str]) -> float:
    """计算 ROUGE-L"""
    def _lcs_len(x: List[str], y: List[str]) -> int:
        m, n = len(x), len(y)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if x[i - 1] == y[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(curr[j - 1], prev[j])
            prev = curr
        return prev[n]

    scores = []
    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        best_f1 = 0.0
        for ref in refs:
            ref_tokens = ref.lower().split()
            lcs = _lcs_len(ref_tokens, hyp_tokens)
            if lcs == 0:
                continue
            p = lcs / len(hyp_tokens) if hyp_tokens else 0
            r = lcs / len(ref_tokens) if ref_tokens else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            best_f1 = max(best_f1, f1)
        scores.append(best_f1)

    return round(sum(scores) / len(scores) * 100, 2) if scores else 0.0


def compute_meteor(references_list: List[List[str]], hypotheses: List[str]) -> float:
    """计算 METEOR"""
    scores = []
    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        best_score = 0.0
        for ref in refs:
            ref_tokens = ref.lower().split()
            hyp_set = Counter(hyp_tokens)
            ref_set = Counter(ref_tokens)
            matches = sum((hyp_set & ref_set).values())
            if matches == 0:
                continue
            precision = matches / max(len(hyp_tokens), 1)
            recall = matches / max(len(ref_tokens), 1)
            f_mean = 2 * precision * recall / max(precision + recall, 1e-8)
            best_score = max(best_score, f_mean)
        scores.append(best_score)
    return round(sum(scores) / max(len(scores), 1), 4)


def decode_predictions_from_jsonl(predictions: Dict, test_file: str) -> Tuple[List, List, List]:
    """从 predictions.jsonl 解码预测结果"""
    from transformers import GPT2Tokenizer

    # 加载 tokenizer
    _ckpt_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'examples', 'pretrained_checkpoints'))
    _local_tok_dir = os.path.join(_ckpt_dir, 'gpt2-tokenizer')
    if os.path.isdir(_local_tok_dir):
        tokenizer = GPT2Tokenizer.from_pretrained(_local_tok_dir)
    else:
        from modelscope import snapshot_download
        _tok_dir = snapshot_download('AI-ModelScope/gpt2')
        tokenizer = GPT2Tokenizer.from_pretrained(_tok_dir)

    # 读取测试数据
    contexts = []
    references_dict = {}
    with open(test_file, 'r', encoding='utf-8') as f:
        for line_id, line in enumerate(f):
            items = json.loads(line.strip())
            context = items['context']
            completion = items['completion']
            contexts.append(context)

            if isinstance(context, list):
                _key = tuple(context)
            else:
                _key = context

            if _key not in references_dict:
                references_dict[_key] = []

            if isinstance(completion, list):
                ref_text = tokenizer.decode(completion, skip_special_tokens=True).strip()
            else:
                ref_text = completion.strip()
            ref_text = ref_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            references_dict[_key].append(ref_text)

    # 解码预测
    hypotheses = []
    references_list = []
    for sample_id in range(len(contexts)):
        ctx = contexts[sample_id]
        if isinstance(ctx, list):
            _key = tuple(ctx)
        else:
            _key = ctx

        if sample_id in predictions:
            pred_tokens = predictions[sample_id]['predict']
            clean_tokens = []
            for tok in pred_tokens:
                if tok in (50256, 0):
                    break
                clean_tokens.append(tok)
            hyp_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
            hyp_text = hyp_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
        else:
            hyp_text = ""

        hypotheses.append(hyp_text)
        references_list.append(references_dict.get(_key, []))

    return contexts, references_list, hypotheses


def load_predictions(pred_file: Path) -> Dict:
    """加载 predictions.jsonl 文件"""
    predictions = {}
    with open(pred_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            predictions[item['id']] = item
    return predictions


def find_test_file(exp_dir: Path) -> Path:
    """查找测试数据文件"""
    # 尝试常见的测试文件路径
    possible_paths = [
        exp_dir / 'test.jsonl',
        exp_dir.parent / 'examples' / 'data' / 'e2e' / 'test.jsonl',
        exp_dir.parent.parent / 'examples' / 'data' / 'e2e' / 'test.jsonl',
        Path('/home/liuweicai/code/SplitFM-main/SplitLoRA/examples/data/e2e/test.jsonl'),
    ]

    for path in possible_paths:
        if path.exists():
            print(f"  Found test file: {path}")
            return path

    return None


def process_cenlora_exp(exp_dir: Path) -> bool:
    """处理 cenlora 格式的实验"""
    pred_file = exp_dir / 'predictions.jsonl'
    eval_metrics_file = exp_dir / 'eval_metrics.json'

    if not pred_file.exists() or not eval_metrics_file.exists():
        print(f"  Skipping {exp_dir.name}: missing predictions or metrics")
        return False

    print(f"  Processing {exp_dir.name}: has predictions.jsonl and eval_metrics.json")

    # 加载已有指标
    with open(eval_metrics_file, 'r', encoding='utf-8') as f:
        existing_metrics = json.load(f)

    # 查找测试文件
    test_file = find_test_file(exp_dir)
    if not test_file:
        print(f"  Warning: test file not found for {exp_dir.name}")
        return False

    # 解码预测
    predictions = load_predictions(pred_file)
    contexts, refs, hyps = decode_predictions_from_jsonl(predictions, test_file)

    # 构建标准格式的评估结果
    metrics = {
        'BLEU-1': existing_metrics.get('BLEU-1', ''),
        'BLEU-2': existing_metrics.get('BLEU-2', ''),
        'BLEU-3': existing_metrics.get('BLEU-3', ''),
        'BLEU-4': existing_metrics.get('BLEU-4', ''),
        'ROUGE-L': existing_metrics.get('ROUGE-L', ''),
        'METEOR': existing_metrics.get('METEOR', ''),
        'NIST': existing_metrics.get('NIST', ''),
        'CIDEr': existing_metrics.get('CIDEr', ''),
        'num_samples': existing_metrics.get('num_samples', len(refs)),
        'samples': [
            {'context': c, 'references': r, 'hypothesis': h}
            for c, r, h in zip(contexts, refs, hyps)
        ]
    }

    # 保存
    output_file = exp_dir / 'eval_finetuned.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"  Saved: {output_file}")
    return True


def main():
    parser = argparse.ArgumentParser(description='补充缺失的评估文件')
    parser.add_argument('--exp-dir', '-e', type=str, default=None,
                        help='指定实验目录')
    parser.add_argument('--all', '-a', action='store_true',
                        help='处理所有实验')
    args = parser.parse_args()

    # 实验根目录
    exp_root = Path(__file__).parent.parent / 'elastic_split' / 'exp'

    if args.exp_dir:
        exp_dirs = [Path(args.exp_dir)]
    elif args.all:
        exp_dirs = [d for d in exp_root.iterdir() if d.is_dir()]
    else:
        # 默认处理缺失评估文件的实验
        exp_dirs = []
        for d in exp_root.iterdir():
            if not d.is_dir():
                continue
            finetuned_file = d / 'eval_finetuned.json'
            if not finetuned_file.exists():
                exp_dirs.append(d)

    print(f"Found {len(exp_dirs)} experiments to process")

    processed = 0
    for exp_dir in sorted(exp_dirs):
        print(f"\nProcessing: {exp_dir.name}")

        # 检查实验类型
        if (exp_dir / 'predictions.jsonl').exists() and (exp_dir / 'eval_metrics.json').exists():
            if process_cenlora_exp(exp_dir):
                processed += 1
        else:
            print(f"  Skipping: unrecognized experiment format")

    print(f"\n{'='*60}")
    print(f"Processed {processed} experiments")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
