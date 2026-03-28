#!/usr/bin/env python3
"""
快速评估脚本 - 只评估前 N 个样本
"""
import json
import os
import sys
import time
import argparse
import torch
from torch.utils.data import DataLoader

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), 'examples', 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_utils import FT_Dataset
from peft import PeftModel
from modelscope import AutoModelForCausalLM, AutoTokenizer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger('QuickEval')

def collate_fn(batch):
    return {
        'id': torch.stack([item['id'] for item in batch]),
        'input': torch.stack([item['input'] for item in batch]),
        'target': torch.stack([item['target'] for item in batch]),
        'mask': torch.stack([item['mask'] for item in batch]),
        'query': torch.stack([item['query'] for item in batch]),
        'query_len': torch.stack([item['query_len'] for item in batch]),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max_samples', type=int, default=100)
    parser.add_argument('--beam', type=int, default=1)
    parser.add_argument('--eval_len', type=int, default=128)
    args = parser.parse_args()

    # 本地模型路径
    local_model_path = os.path.expanduser('~/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B')
    
    log.info(f'Loading base model from: {local_model_path}')
    base_model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        torch_dtype=torch.float16,
        device_map=args.device,
        trust_remote_code=True
    )
    
    log.info(f'Loading tokenizer from: {local_model_path}')
    tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info(f'Loading LoRA adapter from: {args.checkpoint}')
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.to(args.device)
    model.eval()

    # 加载测试数据（限制样本数）
    data_dir = os.path.join(_SCRIPT_DIR, '..', 'examples', 'data', 'e2e')
    # 关键修复：Qwen 使用 test_formatted.jsonl（原始文本），与训练时的 tokenization 保持一致。
    # test.jsonl 是 GPT-2 预分词格式，与 Qwen tokenizer 不兼容。
    test_formatted_file = os.path.join(data_dir, 'test_formatted.jsonl')
    if os.path.isfile(test_formatted_file):
        test_file = test_formatted_file
        log.info(f'Using text-formatted test file for Qwen eval: {test_file}')
    else:
        test_file = os.path.join(data_dir, 'test.jsonl')
        log.warning(f'test_formatted.jsonl not found, falling back to test.jsonl')
    test_data = FT_Dataset(test_file, 1, 512, args.eval_len)
    
    # 只取前 N 个样本
    indices = list(range(min(args.max_samples, len(test_data))))
    test_data_subset = torch.utils.data.Subset(test_data, indices)
    
    test_loader = DataLoader(
        test_data_subset, batch_size=1, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    
    log.info(f'Evaluating {len(test_data_subset)} samples...')

    # 生成预测
    all_predictions = {}
    t0 = time.time()
    
    for idx, data in enumerate(test_loader):
        _id = data['id'].to(args.device)
        _query = data['query'].to(args.device)
        
        for b in range(_id.size(0)):
            query = _query[b:b+1]
            
            outputs = model.generate(
                input_ids=query,
                max_new_tokens=args.eval_len,
                num_beams=args.beam,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=False,
            )
            
            if hasattr(outputs, 'sequences'):
                generated = outputs.sequences[0].tolist()
            else:
                generated = outputs[0]
            
            input_len = query[0].ne(0).sum().item()
            output_tokens = [t for t in generated[input_len:] if t != tokenizer.pad_token_id]
            
            sample_id = int(_id[b].item())
            all_predictions[sample_id] = {'id': sample_id, 'predict': output_tokens}
        
        if (idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            log.info(f'  batch {idx+1}/{len(test_loader)}, {elapsed:.1f}s elapsed')
    
    log.info(f'Generation done in {time.time() - t0:.1f}s')

    # 解码并计算指标
    from collections import OrderedDict
    
    from transformers import AutoTokenizer as HFAutoTokenizer
    _gpt2_local = os.path.join(_SCRIPT_DIR, '..', 'examples', 'pretrained_checkpoints', 'gpt2-tokenizer')
    if os.path.isdir(_gpt2_local):
        gpt2_tokenizer = HFAutoTokenizer.from_pretrained(_gpt2_local)
    else:
        try:
            from modelscope import snapshot_download as _ms_dl
            _tok_dir = _ms_dl('AI-ModelScope/gpt2')
            gpt2_tokenizer = HFAutoTokenizer.from_pretrained(_tok_dir)
            try:
                gpt2_tokenizer.save_pretrained(_gpt2_local)
            except Exception:
                pass
        except Exception:
            gpt2_tokenizer = HFAutoTokenizer.from_pretrained('gpt2')

    context_list = []
    refer_dict = OrderedDict()

    # 读取测试文件，建立 context → references 映射
    # 对于 test.jsonl（GPT-2 token ID 列表）：用 GPT-2 tokenizer 解码
    # 对于 test_formatted.jsonl（原始文本）：直接使用
    with open(test_file, 'r', encoding='utf-8') as f:
        for line_id, line in enumerate(f):
            if line_id >= args.max_samples:
                break
            items = json.loads(line.strip())
            context = items['context']
            completion = items['completion']

            # 处理 context：GPT-2 token ID → raw text → Qwen token ID → 用于生成
            if isinstance(context, list):
                ctx_raw = gpt2_tokenizer.decode(context, skip_special_tokens=True).strip()
            else:
                ctx_raw = context.strip()
            context_list.append(ctx_raw)

            _key = ctx_raw  # 始终使用解码后的 raw text 作为 key
            if _key not in refer_dict:
                refer_dict[_key] = {'references': [], 'sample': ''}

            # 处理 reference：GPT-2 token ID → raw text
            if isinstance(completion, list):
                ref_text = gpt2_tokenizer.decode(completion, skip_special_tokens=True).strip()
            else:
                ref_text = completion.strip()
            ref_text = ref_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['references'].append(ref_text)

    for sample_id, pred_data in all_predictions.items():
        if sample_id >= len(context_list):
            continue
        ctx = context_list[sample_id]
        _key = tuple(ctx) if isinstance(ctx, list) else ctx
        if _key in refer_dict:
            pred_tokens = pred_data['predict']
            clean_tokens = []
            for tok in pred_tokens:
                if tok in (tokenizer.eos_token_id, tokenizer.pad_token_id, 0):
                    break
                clean_tokens.append(tok)
            pred_text = tokenizer.decode(clean_tokens, skip_special_tokens=True)
            pred_text = pred_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['sample'] = pred_text

    references_list = []
    hypotheses = []
    for _key, v in refer_dict.items():
        references_list.append(v['references'])
        hypotheses.append(v.get('sample', ''))

    # 计算 BLEU
    import math
    from collections import Counter
    
    def _ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    
    max_n = 4
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    
    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        for n in range(1, max_n + 1):
            hyp_ngrams = Counter(_ngrams(hyp_tokens, n))
            for ng, cnt in hyp_ngrams.items():
                max_cnt = 0
                for ref in refs:
                    ref_tokens = ref.lower().split()
                    ref_ngrams = Counter(_ngrams(ref_tokens, n))
                    max_cnt = max(max_cnt, ref_ngrams.get(ng, 0))
                clipped_counts[n-1] += min(cnt, max_cnt)
                total_counts[n-1] += cnt
    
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
    
    bp = 1.0 if avg_hyp_len >= avg_ref_len else min(1.0, avg_hyp_len / avg_ref_len) if avg_ref_len > 0 else 0.0
    
    metrics = {}
    for n in range(1, max_n + 1):
        log_avg = 0.0
        for k in range(n):
            if precisions[k] == 0:
                log_avg = float('-inf')
                break
            log_avg += (1.0 / n) * math.log(precisions[k])
        bleu_n = bp * math.exp(log_avg) if log_avg != float('-inf') else 0.0
        metrics[f'BLEU-{n}'] = round(bleu_n * 100, 2)
    
    # ROUGE-L
    def _lcs_len(x, y):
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
    
    rouge_scores = []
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
        rouge_scores.append(best_f1)
    metrics['ROUGE-L'] = round(sum(rouge_scores) / len(rouge_scores) * 100, 2)
    metrics['num_samples'] = len(references_list)

    # 打印结果
    log.info('=' * 60)
    log.info(' Quick Eval Results')
    log.info('=' * 60)
    log.info(f' BLEU-1: {metrics.get("BLEU-1", 0):.2f}')
    log.info(f' BLEU-2: {metrics.get("BLEU-2", 0):.2f}')
    log.info(f' BLEU-3: {metrics.get("BLEU-3", 0):.2f}')
    log.info(f' BLEU-4: {metrics.get("BLEU-4", 0):.2f}')
    log.info(f' ROUGE-L: {metrics.get("ROUGE-L", 0):.2f}')
    log.info(f' Samples: {metrics["num_samples"]}')
    
    # 保存结果
    output_dir = os.path.dirname(args.checkpoint)
    result_file = os.path.join(output_dir, 'quick_eval_metrics.json')
    with open(result_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    log.info(f'Results saved to: {result_file}')

if __name__ == '__main__':
    main()
