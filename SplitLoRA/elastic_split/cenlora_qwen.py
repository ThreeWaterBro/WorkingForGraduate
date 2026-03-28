#!/usr/bin/env python3
"""
CenLoRA Qwen3 Sanity Check — Qwen3-0.6B 集中式 LoRA 微调

目的:
    在单机上用标准集中式 LoRA 微调 Qwen3-0.6B，验证数据加载、训练、评估管线是否正确。
    直接复用 examples/src 的 FT_Dataset 进行数据加载。

用法:
    python cenlora_qwen.py --data_dir ../examples/data/e2e
    python cenlora_qwen.py --lora_rank 8 --lora_alpha 128 --max_step 5000
    python cenlora_qwen.py --eval_only --init_checkpoint <path>
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---- 添加 examples/src 到路径，复用 FT_Dataset ----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), 'examples', 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_utils import FT_Dataset, QwenFT_Dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
log = logging.getLogger('CenLoRA-Qwen')


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='CenLoRA Qwen3 Sanity Check')

    # Model
    p.add_argument('--model_name', default='Qwen/Qwen3-0.6B',
                   help='ModelScope/HuggingFace model name')
    p.add_argument('--init_checkpoint', default=None, type=str,
                   help='预训练权重路径')

    # LoRA
    p.add_argument('--lora_rank', type=int, default=8,
                   help='LoRA rank')
    p.add_argument('--lora_alpha', type=int, default=128,
                   help='LoRA alpha')
    p.add_argument('--lora_dropout', type=float, default=0.0)

    # Data
    p.add_argument('--data_dir', type=str, default=None,
                   help='E2E data directory (含 train.jsonl, valid.jsonl, test.jsonl)')
    p.add_argument('--seq_len', type=int, default=512,
                   help='训练序列长度')
    p.add_argument('--eval_len', type=int, default=128,
                   help='生成最大长度')

    # Training
    p.add_argument('--epochs', type=int, default=None,
                   help='训练 epoch 数 (与 --max_step 二选一)')
    p.add_argument('--max_step', type=int, default=5000,
                   help='最大训练步数')
    p.add_argument('--train_batch_size', type=int, default=4)
    p.add_argument('--valid_batch_size', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4, help='学习率')
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup_step', type=int, default=500,
                   help='warmup 步数')
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--eval_interval', type=int, default=1000,
                   help='每隔多少步做一次验证')
    p.add_argument('--log_interval', type=int, default=100,
                   help='日志打印间隔')
    p.add_argument('--seed', type=int, default=42)

    # Generation
    p.add_argument('--beam', type=int, default=10, help='Beam size for generation')
    p.add_argument('--no_repeat_ngram_size', type=int, default=4)
    p.add_argument('--length_penalty', type=float, default=1.0)

    # Output
    p.add_argument('--output_dir', type=str, default=None)

    # Eval only
    p.add_argument('--eval_only', action='store_true')

    # Device
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')

    return p.parse_args()


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_data_dir() -> str:
    """Auto-detect E2E data directory."""
    for candidate in [
        os.path.join(_SCRIPT_DIR, '..', 'examples', 'data', 'e2e'),
        os.path.join(_SCRIPT_DIR, 'examples', 'data', 'e2e'),
    ]:
        c = os.path.normpath(candidate)
        if os.path.isdir(c):
            return c
    raise FileNotFoundError('Cannot find E2E data directory. Use --data_dir.')


# ---------------------------------------------------------------------------
#  Model Loading with LoRA
# ---------------------------------------------------------------------------

def build_lora_model(args) -> Tuple[Any, Any]:
    """
    构建带 LoRA 的 Qwen3-0.6B 模型

    Returns:
        (model, tokenizer) 元组
    """
    from peft import LoraConfig, get_peft_model
    from modelscope import AutoModelForCausalLM, AutoTokenizer

    log.info(f'Loading model: {args.model_name}')

    # 确定本地路径
    local_model_path = os.path.expanduser(f'~/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B')
    if os.path.isdir(local_model_path):
        model_path = local_model_path
        log.info(f'Using local model: {model_path}')
    else:
        model_path = args.model_name
        log.info(f'Using remote model: {model_path}')

    # 设置 ModelScope 离线模式，避免联网校验 SSL 错误
    os.environ.setdefault('MODELSCOPE_SKIP_CHECK', 'True')

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载基础模型
    torch_dtype = torch.float16 if 'cuda' in args.device else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=args.device if 'cuda' in args.device else 'cpu',
        trust_remote_code=True
    )

    # LoRA 配置
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=['q_proj', 'v_proj', 'k_proj', 'o_proj'],
        bias='none',
        task_type='CAUSAL_LM'
    )

    # 应用 LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------

def collate_fn(batch):
    """自定义 collate 函数，处理 batch 数据"""
    return {
        'id': torch.stack([item['id'] for item in batch]),
        'input': torch.stack([item['input'] for item in batch]),
        'target': torch.stack([item['target'] for item in batch]),
        'mask': torch.stack([item['mask'] for item in batch]),
        'query': torch.stack([item['query'] for item in batch]),
        'query_len': torch.stack([item['query_len'] for item in batch]),
    }


def train_loop(model, train_loader, valid_loader, optimizer, scheduler, args, tokenizer):
    """
    Step-based 训练循环
    """
    import itertools

    model.train()
    avg_loss = AverageMeter()
    best_val_loss = None
    train_step = 0
    t0 = time.time()

    for epoch in itertools.count(start=1):
        for data in train_loader:
            _input = data['input'].to(args.device)
            _target = data['target'].to(args.device)
            _msk = data['mask'].to(args.device)

            # 前向传播 - 只计算 completion 部分的 loss
            outputs = model(_input, labels=_target)
            loss = outputs.loss

            if loss is None:
                log.warning(f'Step {train_step}: loss is None, skipping')
                continue

            loss = loss.mean()

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

            train_step += 1
            avg_loss.update(loss.item())

            # Log
            if train_step % args.log_interval == 0:
                lr = optimizer.param_groups[0]['lr']
                log.info(
                    f'  step {train_step}/{args.max_step} (epoch {epoch}) | '
                    f'loss {avg_loss.avg:.4f} | '
                    f'lr {lr:.2e} | {time.time() - t0:.1f}s'
                )
                avg_loss.reset()

            # Eval
            if train_step % args.eval_interval == 0:
                val_loss = validate(model, valid_loader, args)
                log.info(f'  [Eval @ step {train_step}] val_loss={val_loss:.4f}')

                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_path = os.path.join(args.output_dir, 'best_model.pt')
                    try:
                        # 保存 PEFT adapter
                        model.save_pretrained(save_path)
                        # 同时保存 tokenizer
                        tokenizer.save_pretrained(save_path + '_tokenizer')
                        log.info(f'  New best model saved (step {train_step}, loss={val_loss:.4f})')
                    except Exception as e:
                        log.error(f'  Failed to save best model: {e}')

                model.train()

            if train_step >= args.max_step:
                break
        if train_step >= args.max_step:
            break

    log.info(f'Training done: {train_step} steps, best_val_loss={best_val_loss:.4f}, {time.time() - t0:.1f}s')
    return train_step, best_val_loss


@torch.no_grad()
def validate(model, valid_loader, args):
    """验证集 loss"""
    model.eval()
    total_loss = 0
    total_samples = 0

    for data in valid_loader:
        _input = data['input'].to(args.device)
        _target = data['target'].to(args.device)

        outputs = model(_input, labels=_target)
        if outputs.loss is not None:
            total_loss += outputs.loss.mean().item() * _input.size(0)
            total_samples += _input.size(0)

    return total_loss / max(total_samples, 1)


# ---------------------------------------------------------------------------
#  Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_batch(model, tokenizer, queries, args):
    """
    批量生成文本

    Args:
        model: PEFT model
        tokenizer: Qwen tokenizer
        queries: list of tokenized query tensors
        args: generation arguments

    Returns:
        list of generated token lists
    """
    model.eval()

    # 找到最大长度
    max_len = max(q.size(0) for q in queries)
    batch_size = len(queries)

    # Pad queries
    padded = torch.zeros(batch_size, max_len, dtype=torch.long, device=args.device)
    for i, q in enumerate(queries):
        padded[i, :q.size(0)] = q

    # 生成
    num_beams = args.beam
    gen_len = args.eval_len

    outputs = model.generate(
        input_ids=padded,
        max_new_tokens=gen_len,
        num_beams=num_beams,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        length_penalty=args.length_penalty,
        early_stopping=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    results = []
    for i in range(batch_size):
        # 去掉 input 部分，只保留生成的 token
        input_len = padded[i].ne(0).sum().item()
        generated = outputs[i, input_len:].tolist()
        # 去掉 EOS 和 padding
        tokens = []
        for tok in generated:
            if tok == tokenizer.eos_token_id:
                break
            if tok != tokenizer.pad_token_id:
                tokens.append(tok)
        results.append(tokens)

    return results


@torch.no_grad()
def beam_search_generate(model, data_iter, args, tokenizer, eos_token_id=50256):
    """
    Beam search generation for PEFT models

    Returns:
        all_predictions: {sample_id: {'id': int, 'predict': [token_ids]}}
    """
    model.eval()
    all_predictions = {}

    for idx, data in enumerate(data_iter):
        _id = data['id'].to(args.device)
        _query = data['query'].to(args.device)

        batch_size = _id.size(0)

        # 批量生成（PEFT 模型完全支持 batch，不需要逐条处理）
        outputs = model.generate(
            input_ids=_query,
            max_new_tokens=args.eval_len,
            num_beams=args.beam,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            length_penalty=args.length_penalty,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=False,
        )

        # 提取每个样本的生成 token
        generated = outputs.sequences  # [batch_size, seq_len]
        for b in range(batch_size):
            sample_id = int(_id[b].item())
            input_len = _query[b].ne(0).sum().item()
            output_tokens = [t for t in generated[b, input_len:].tolist()
                           if t != tokenizer.pad_token_id]
            all_predictions[sample_id] = {
                'id': sample_id,
                'predict': output_tokens,
            }

        if idx % 50 == 0:
            log.info(f'  generation: batch {idx}/{len(data_iter)}')

    return all_predictions


# ---------------------------------------------------------------------------
#  Decode & Evaluate
# ---------------------------------------------------------------------------

def decode_predictions(predictions: dict, test_file: str, qwen_tokenizer) -> tuple:
    """
    解码预测结果并与 E2E 多参考测试数据对齐。

    test.jsonl 存的是 GPT2 token ID，而模型是 Qwen。
    策略：
      1. 用 GPT2 tokenizer 把 GPT2 token ID → raw text（references）
      2. 用 Qwen tokenizer 把 Qwen token ID → raw text（predictions）
      3. reference text 用 Qwen tokenizer.encode() 转为 Qwen token space
      4. hypothesis text 直接用 Qwen tokenizer.encode() 转为 Qwen token space
      5. BLEU 在 Qwen token space 上计算

    返回: contexts, references_list, hypotheses（raw text）
    """
    # GPT2 tokenizer 用于解码 test.jsonl 里的 GPT2 token ID
    from transformers import AutoTokenizer as HFAutoTokenizer

    # 优先级: 1) 本地缓存  2) ModelScope  3) HuggingFace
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

    # 读测试集，建立 context → references 映射
    context_list = []
    refer_dict = OrderedDict()

    with open(test_file, 'r', encoding='utf-8') as f:
        for line_id, line in enumerate(f):
            items = json.loads(line.strip())
            context = items['context']
            completion = items['completion']
            context_list.append(context)

            # 用 GPT2 token ID tuple 作为 key（decode 前先用 GPT2 tokenizer）
            _key = tuple(context) if isinstance(context, list) else context
            if _key not in refer_dict:
                refer_dict[_key] = {'references': [], 'sample': ''}

            # 解码 reference（GPT2 token ID → raw text）
            if isinstance(completion, list):
                ref_text = gpt2_tokenizer.decode(completion, skip_special_tokens=True).strip()
            else:
                ref_text = completion.strip()
            ref_text = ref_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['references'].append(ref_text)

    # 解码 predictions（Qwen token ID → raw text）
    for sample_id, pred_data in predictions.items():
        if sample_id >= len(context_list):
            continue
        ctx = context_list[sample_id]
        _key = tuple(ctx) if isinstance(ctx, list) else ctx
        if _key in refer_dict:
            pred_tokens = pred_data['predict']
            # strip EOS and padding
            clean_tokens = []
            for tok in pred_tokens:
                if tok in (qwen_tokenizer.eos_token_id, qwen_tokenizer.pad_token_id, 0):
                    break
                clean_tokens.append(tok)
            pred_text = qwen_tokenizer.decode(clean_tokens, skip_special_tokens=True)
            pred_text = pred_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['sample'] = pred_text

    # 提取对齐后的结果
    contexts = []
    references_list = []
    hypotheses = []
    for _key, v in refer_dict.items():
        if isinstance(_key, tuple):
            ctx_text = gpt2_tokenizer.decode(list(_key), skip_special_tokens=True).strip()
        else:
            ctx_text = _key
        contexts.append(ctx_text)
        references_list.append(v['references'])
        hypotheses.append(v.get('sample', ''))

    log.info(f'Decoded: {len(contexts)} unique MRs, '
             f'{sum(len(r) for r in references_list)} total refs')
    return contexts, references_list, hypotheses


def evaluate_metrics(references_list: List[List[str]], hypotheses: List[str]) -> Dict[str, float]:
    """计算 BLEU 和 ROUGE-L"""
    from collections import Counter

    def _ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    max_n = 4
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n

    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        hyp_len = len(hyp_tokens)

        for n in range(1, max_n + 1):
            hyp_ngrams = Counter(_ngrams(hyp_tokens, n))
            for ng, cnt in hyp_ngrams.items():
                max_cnt = 0
                for ref in refs:
                    ref_tokens = ref.lower().split()
                    ref_ngrams = Counter(_ngrams(ref_tokens, n))
                    max_cnt = max(max_cnt, ref_ngrams.get(ng, 0))
                clipped = min(cnt, max_cnt)
                clipped_counts[n-1] += clipped
                total_counts[n-1] += cnt

    # 计算 BLEU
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

    bleu_results = {}
    for n in range(1, max_n + 1):
        log_avg = 0.0
        for k in range(n):
            if precisions[k] == 0:
                log_avg = float('-inf')
                break
            log_avg += (1.0 / n) * math.log(precisions[k])
        bleu_n = bp * math.exp(log_avg) if log_avg != float('-inf') else 0.0
        bleu_results[f'BLEU-{n}'] = round(bleu_n * 100, 2)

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
    bleu_results['ROUGE-L'] = round(sum(rouge_scores) / len(rouge_scores) * 100, 2)

    return bleu_results


def evaluate_model(model, tokenizer, test_loader, test_file, args):
    """评估模型"""
    log.info('=' * 60)
    log.info(' Model Evaluation')
    log.info('=' * 60)

    predictions = beam_search_generate(model, test_loader, args, tokenizer)
    contexts, refs, hyps = decode_predictions(predictions, test_file, tokenizer)
    metrics = evaluate_metrics(refs, hyps)
    metrics['num_samples'] = len(refs)

    log.info(f'BLEU-4={metrics.get("BLEU-4", 0):.2f} '
             f'ROUGE-L={metrics.get("ROUGE-L", 0):.2f} '
             f'n={metrics["num_samples"]}')

    return metrics


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 确定数据目录
    if args.data_dir is None:
        args.data_dir = find_data_dir()

    # 确定输出目录
    if args.output_dir is None:
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        model_short = args.model_name.replace('/', '_')
        args.output_dir = os.path.join(
            _SCRIPT_DIR, 'exp',
            f'{model_short}_cenlora_{timestamp}'
        )
    os.makedirs(args.output_dir, exist_ok=True)
    log.info(f'Output directory: {args.output_dir}')

    # 解析 device
    if 'cuda' in args.device and torch.cuda.is_available():
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.device = device

    # 训练模式
    if not args.eval_only:
        # 加载数据
        train_file = os.path.join(args.data_dir, 'train.jsonl')
        valid_file = os.path.join(args.data_dir, 'valid.jsonl')
        test_file = os.path.join(args.data_dir, 'test.jsonl')

        log.info(f'Loading data from: {args.data_dir}')
        train_data = FT_Dataset(train_file, args.train_batch_size, args.seq_len)
        valid_data = FT_Dataset(valid_file, args.valid_batch_size, args.seq_len)

        train_loader = DataLoader(
            train_data, batch_size=1, shuffle=True,
            collate_fn=collate_fn, num_workers=0
        )
        valid_loader = DataLoader(
            valid_data, batch_size=1, shuffle=False,
            collate_fn=collate_fn, num_workers=0
        )

        log.info(f'Train: {len(train_data)} samples, '
                 f'Valid: {len(valid_data)} samples')

        # 构建模型
        model, tokenizer = build_lora_model(args)
        model.to(args.device)

        # 优化器
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.max_step
        )

        # 训练循环
        train_loop(model, train_loader, valid_loader, optimizer, scheduler, args, tokenizer)

        log.info('Training completed!')

    # 评估模式
    log.info('Loading model for evaluation...')
    from peft import PeftModel
    from modelscope import AutoModelForCausalLM, AutoTokenizer

    # 设置 ModelScope 离线模式，避免联网校验 SSL 错误
    os.environ.setdefault('MODELSCOPE_SKIP_CHECK', 'True')

    # 确定本地路径
    local_model_path = os.path.expanduser(f'~/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B')
    if os.path.isdir(local_model_path):
        model_path = local_model_path
        log.info(f'Using local model: {model_path}')
    else:
        model_path = args.model_name
        log.info(f'Using remote model: {model_path}')

    # 加载基础模型和 tokenizer（直接用本地路径，不再 fallback 到远程）
    torch_dtype = torch.float16 if 'cuda' in args.device else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=args.device if 'cuda' in args.device else 'cpu',
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载 LoRA adapter
    if args.eval_only and args.init_checkpoint:
        checkpoint_path = args.init_checkpoint
    else:
        checkpoint_path = os.path.join(args.output_dir, 'best_model.pt')

    if os.path.exists(checkpoint_path):
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        log.info(f'Loaded LoRA adapter from: {checkpoint_path}')
    else:
        log.warning(f'Checkpoint not found: {checkpoint_path}, using base model')
        model = base_model

    model.to(args.device)
    model.eval()

    # 加载测试数据
    if args.data_dir is None:
        args.data_dir = find_data_dir()
    # 关键修复：Qwen 使用 test_formatted.jsonl（原始文本），与训练时的 tokenization 保持一致。
    # test.jsonl 是 GPT-2 预分词格式，与 Qwen tokenizer 不兼容。
    test_formatted_file = os.path.join(args.data_dir, 'test_formatted.jsonl')
    if os.path.isfile(test_formatted_file):
        test_file = test_formatted_file
        log.info(f'Using text-formatted test file for Qwen eval: {test_file}')
    else:
        test_file = os.path.join(args.data_dir, 'test.jsonl')
        log.warning(f'test_formatted.jsonl not found, falling back to test.jsonl')
    test_data = FT_Dataset(test_file, 8, args.seq_len, args.eval_len)
    test_loader = DataLoader(
        test_data, batch_size=8, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )

    # 评估
    metrics = evaluate_model(model, tokenizer, test_loader, test_file, args)

    # 保存结果
    result_file = os.path.join(args.output_dir, 'eval_metrics.json')
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info(f'Results saved to: {result_file}')

    # 打印最终结果
    log.info('=' * 60)
    log.info(' Final Results')
    log.info('=' * 60)
    log.info(f' BLEU-1: {metrics.get("BLEU-1", 0):.4f}')
    log.info(f' BLEU-2: {metrics.get("BLEU-2", 0):.4f}')
    log.info(f' BLEU-3: {metrics.get("BLEU-3", 0):.4f}')
    log.info(f' BLEU-4: {metrics.get("BLEU-4", 0):.4f}')
    log.info(f' ROUGE-L: {metrics.get("ROUGE-L", 0):.4f}')
    log.info(f' Samples: {metrics.get("num_samples", 0)}')


if __name__ == '__main__':
    main()
