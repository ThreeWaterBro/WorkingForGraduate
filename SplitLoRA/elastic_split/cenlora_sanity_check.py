#!/usr/bin/env python
"""
CenLoRA Sanity Check — 集中式 LoRA 微调基线验证

目的:
    在单机上用标准集中式 LoRA 微调 GPT-2，验证数据加载、训练、评估管线是否正确。
    直接复用 examples/src 的 FT_Dataset (预分词 token ID) 和 GPT2LMModel + loralib。

    如果 CenLoRA 结果能对齐文献 (GPT2-S BLEU-4 ≈ 67-69)，则基础设施无误。

用法:
    python cenlora_sanity_check.py --data_dir ../examples/data/e2e
    python cenlora_sanity_check.py --model_card gpt2.md --lora_dim 4
    python cenlora_sanity_check.py --eval_only --init_checkpoint <path>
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---- 添加 examples/src 到路径，复用 FT_Dataset / GPT2LMModel / optimizer ----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), 'examples', 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_utils import FT_Dataset
from model import GPT2Config, GPT2LMModel
import loralib as lora

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
log = logging.getLogger('CenLoRA')


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='CenLoRA Sanity Check')

    # Model — 与 gpt2_ft.py 对齐
    p.add_argument('--model_card', default='gpt2.sm',
                   choices=['gpt2.sm', 'gpt2.md', 'gpt2.lg'],
                   help='GPT-2 模型规格')
    p.add_argument('--init_checkpoint', default=None, type=str,
                   help='预训练权重路径 (GPT-2 .pt 文件)')

    # LoRA — 与 gpt2_ft.py 对齐
    p.add_argument('--lora_dim', type=int, default=4,
                   help='LoRA attention dimension (rank)')
    p.add_argument('--lora_alpha', type=int, default=32,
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
                   help='最大训练步数 (LoRA 论文 E2E 默认 5000)')
    p.add_argument('--train_batch_size', type=int, default=8)
    p.add_argument('--valid_batch_size', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4, help='学习率')
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup_step', type=int, default=500,
                   help='warmup 步数 (LoRA 论文默认 500)')
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--label_smooth', type=float, default=0.0)
    p.add_argument('--obj', default='clm', choices=['jlm', 'clm'],
                   help='clm=completion only loss; jlm=joint LM (loss on all tokens)')
    p.add_argument('--eval_interval', type=int, default=1000,
                   help='每隔多少步做一次验证')
    p.add_argument('--log_interval', type=int, default=100,
                   help='日志打印间隔')
    p.add_argument('--seed', type=int, default=42)

    # Generation — 与 gpt2_beam.py 对齐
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


def build_model(args) -> GPT2LMModel:
    """构建 GPT2LMModel + LoRA，与 gpt2_ft.py 完全一致。"""
    if args.model_card == 'gpt2.sm':
        config = GPT2Config(
            n_embd=768, n_layer=12, n_head=12,
            lora_attn_dim=args.lora_dim,
            lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    elif args.model_card == 'gpt2.md':
        config = GPT2Config(
            n_embd=1024, n_layer=24, n_head=16,
            lora_attn_dim=args.lora_dim,
            lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    elif args.model_card == 'gpt2.lg':
        config = GPT2Config(
            n_embd=1280, n_layer=36, n_head=20,
            lora_attn_dim=args.lora_dim,
            lora_attn_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
    else:
        raise ValueError(f'Unknown model_card: {args.model_card}')

    model = GPT2LMModel(config)
    return model, config


def load_pretrained_weights(model: GPT2LMModel, checkpoint_path: str):
    """加载预训练权重。"""
    log.info(f'Loading pretrained weights from {checkpoint_path}')
    cp = torch.load(checkpoint_path, map_location='cpu')
    model.load_weight(cp)


def try_load_hf_weights(model: GPT2LMModel, model_card: str, device: str):
    """
    如果没有提供 init_checkpoint，按以下顺序加载 GPT-2 权重：
    1. 检测本地 examples/pretrained_checkpoints/ 目录下的 .bin 文件
    2. 从 ModelScope (AI-ModelScope/gpt2) 加载
    不使用 HuggingFace 下载。
    """
    modelscope_name_map = {
        'gpt2.sm': 'AI-ModelScope/gpt2',
        'gpt2.md': 'AI-ModelScope/gpt2-medium',
        'gpt2.lg': 'AI-ModelScope/gpt2-large',
    }
    local_bin_map = {
        'gpt2.sm': 'gpt2-pytorch_model.bin',
        'gpt2.md': 'gpt2-medium-pytorch_model.bin',
        'gpt2.lg': 'gpt2-large-pytorch_model.bin',
    }

    ms_name = modelscope_name_map.get(model_card)
    if ms_name is None:
        raise ValueError(f'Cannot map {model_card} to ModelScope model name')

    from transformers import GPT2LMHeadModel

    # --- Step 1: try local pretrained_checkpoints dir ---
    ckpt_dir = os.path.join(_SCRIPT_DIR, '..', 'examples', 'pretrained_checkpoints')
    ckpt_dir = os.path.normpath(ckpt_dir)
    local_bin = os.path.join(ckpt_dir, local_bin_map[model_card])

    if os.path.isfile(local_bin):
        log.info(f'[Weight Loading] Found local checkpoint: {local_bin}')
        print(f'[Weight Loading] Loading weights from local file: {local_bin}')
        hf_state = torch.load(local_bin, map_location='cpu')
        # flat format: prepend "transformer."
        sample_key = next(iter(hf_state))
        if not sample_key.startswith('transformer.') and not sample_key.startswith('lm_head'):
            hf_state = {f'transformer.{k}': v for k, v in hf_state.items()}
        log.info(f'[Weight Loading] Loaded {len(hf_state)} keys from local file')
    else:
        # --- Step 2: load from ModelScope ---
        from modelscope import snapshot_download
        model_dir = snapshot_download(ms_name)
        log.info(f'[Weight Loading] ModelScope model dir: {model_dir}')
        print(f'[Weight Loading] Loading model from ModelScope: {ms_name}')
        hf_model = GPT2LMHeadModel.from_pretrained(model_dir)
        hf_state = hf_model.state_dict()
        del hf_model

    # HuggingFace key format: "transformer.h.0.attn.c_attn.weight" etc.
    # Our model key format:   "transformer.h.0.attn.c_attn.weight"
    # 两者基本一致，但 HF 有 "transformer." 前缀在 lm_head 部分不同
    # 我们的 GPT2LMModel:
    #   - self.transformer = GPT2Model(...)
    #   - self.lm_head = GPT2LMHead(...)  (tied to transformer.wte.weight)
    #
    # HuggingFace GPT2LMHeadModel:
    #   - self.transformer = GPT2Model(...)
    #   - self.lm_head = nn.Linear(...)

    # 只加载 transformer 部分的权重
    our_state = model.transformer.state_dict()
    loaded_keys = []
    for key in our_state:
        hf_key = f'transformer.{key}'
        if hf_key in hf_state:
            our_state[key] = hf_state[hf_key]
            loaded_keys.append(key)

    model.transformer.load_state_dict(our_state, strict=False)
    model.set_tied()  # 重新绑定 lm_head 权重
    log.info(f'[Weight Loading] Loaded {len(loaded_keys)}/{len(our_state)} keys into model ({model_card})')

    del hf_state
    return model


def count_parameters(model):
    """统计参数量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------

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


def train_loop(model, train_loader, valid_loader, optimizer, scheduler, args):
    """
    Step-based 训练循环，与 gpt2_ft.py 对齐。

    按 max_step 控制总步数，跨 epoch 循环 DataLoader。
    每 eval_interval 步做一次验证并保存最佳模型。
    """
    import itertools

    model.train()
    avg_loss = AverageMeter()
    best_val_ppl = None
    train_step = 0
    t0 = time.time()

    for epoch in itertools.count(start=1):
        for data in train_loader:
            _input = data['input'].to(args.device)
            _target = data['target'].to(args.device)
            _msk = data['mask'].to(args.device)

            _, loss = model(
                _input, lm_labels=_target, lm_mask=_msk,
                label_smooth=args.label_smooth
            )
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
                    f'loss {avg_loss.avg:.4f} | ppl {math.exp(min(avg_loss.avg, 20)):.2f} | '
                    f'lr {lr:.2e} | {time.time() - t0:.1f}s'
                )
                avg_loss.reset()

            # Eval
            if train_step % args.eval_interval == 0:
                val_loss = validate(model, valid_loader, args)
                val_ppl = math.exp(min(val_loss, 20))
                log.info(f'  [Eval @ step {train_step}] val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}')

                if best_val_ppl is None or val_ppl < best_val_ppl:
                    best_val_ppl = val_ppl
                    save_path = os.path.join(args.output_dir, 'best_model.pt')
                    try:
                        torch.save({'model_state_dict': model.state_dict()}, save_path)
                        log.info(f'  New best model saved (step {train_step}, ppl={val_ppl:.2f})')
                    except Exception as e:
                        log.error(f'  Failed to save best model: {e}')

                model.train()

            if train_step >= args.max_step:
                break
        if train_step >= args.max_step:
            break

    log.info(f'Training done: {train_step} steps, best_val_ppl={best_val_ppl:.2f}, {time.time() - t0:.1f}s')
    return train_step, best_val_ppl


@torch.no_grad()
def validate(model, valid_loader, args):
    """验证集 loss。"""
    model.eval()
    avg_loss = AverageMeter()
    for data in valid_loader:
        _input = data['input'].to(args.device)
        _target = data['target'].to(args.device)
        _msk = data['mask'].to(args.device)
        _, loss = model(_input, lm_labels=_target, lm_mask=_msk)
        avg_loss.update(loss.mean().item())
    return avg_loss.avg


# ---------------------------------------------------------------------------
#  Generation — 基于 gpt2_beam.py 的 beam search
# ---------------------------------------------------------------------------

def _calc_banned_ngram_tokens(prev_input_ids, num_hypos, no_repeat_ngram_size, cur_len):
    if cur_len + 1 < no_repeat_ngram_size:
        return [[] for _ in range(num_hypos)]
    generated_ngrams = [{} for _ in range(num_hypos)]
    for idx in range(num_hypos):
        gen_tokens = prev_input_ids[idx].tolist()
        generated_ngram = generated_ngrams[idx]
        for ngram in zip(*[gen_tokens[i:] for i in range(no_repeat_ngram_size)]):
            prev_ngram_tuple = tuple(ngram[:-1])
            generated_ngram[prev_ngram_tuple] = generated_ngram.get(prev_ngram_tuple, []) + [ngram[-1]]

    def _get_generated_ngrams(hypo_idx):
        start_idx = cur_len + 1 - no_repeat_ngram_size
        ngram_idx = tuple(prev_input_ids[hypo_idx, start_idx:cur_len].tolist())
        return generated_ngrams[hypo_idx].get(ngram_idx, [])

    return [_get_generated_ngrams(i) for i in range(num_hypos)]


def _reorder_cache(past, beam_idx):
    return tuple(layer_past.index_select(1, beam_idx).contiguous().detach() for layer_past in past)


@torch.no_grad()
def beam_search_generate(model, data_iter, args, eos_token_id=50256):
    """
    Beam search generation，直接复用 gpt2_beam.py 的逻辑。

    Returns:
        all_predictions: {sample_id: {'id': int, 'predict': [token_ids]}}
    """
    model.eval()
    all_predictions = {}

    for idx, data in enumerate(data_iter):
        _id = data['id'].to(args.device)
        _query = data['query'].to(args.device)
        _query_len = data['query_len'].to(args.device)

        batch_size = _id.size(0)
        num_beams = args.beam

        _batch = torch.arange(0, batch_size, device=args.device, dtype=torch.long)

        past = None
        len_past = None

        _query = _query.repeat(1, num_beams).view(batch_size * num_beams, -1)
        _query_len = _query_len.unsqueeze(-1).repeat(1, num_beams).view(-1)
        _bbatch = _batch.unsqueeze(-1).repeat(1, num_beams).view(-1)

        beam_scores = torch.zeros(
            (batch_size, num_beams), dtype=torch.float, device=args.device
        )
        best_sequence = torch.zeros(
            (batch_size, args.eval_len), dtype=torch.long, device=args.device
        )
        best_score = {}
        history = None

        for i in range(args.eval_len):
            if i == 0:
                logits, past = model(_query)
                logits = logits[_bbatch, (_query_len - 1).long(), :]
            else:
                logits, past = model(token_id, past=past, len_past=len_past)
                logits = logits[:, -1, :]

            # no_repeat_ngram
            if args.no_repeat_ngram_size > 0 and history is not None:
                banned = _calc_banned_ngram_tokens(
                    history, batch_size * num_beams,
                    args.no_repeat_ngram_size, i
                )
                for bi, banned_tokens in enumerate(banned):
                    logits[bi, banned_tokens] = -float('inf')

            # EOS suppression for very short sequences (min_length=0 by default)
            softmax_probs = F.softmax(logits, dim=-1)
            vocab_size = softmax_probs.shape[-1]
            _logprob = torch.log(softmax_probs)

            if i == 0:
                next_scores = _logprob.view(batch_size, num_beams, -1)[:, 0, :]
            else:
                next_scores = beam_scores.unsqueeze(-1) + _logprob.view(batch_size, num_beams, -1)
                next_scores = next_scores.view(batch_size, -1)

            next_scores, next_tokens = torch.topk(
                next_scores, num_beams, dim=1, largest=True, sorted=True
            )

            beam_id = (next_tokens // vocab_size).view(-1)
            token_id = (next_tokens % vocab_size).view(-1).unsqueeze(-1)

            beam_idx = beam_id.view(batch_size, num_beams) + (_batch * num_beams).unsqueeze(-1)
            past = _reorder_cache(past, beam_idx.view(-1))
            beam_scores = next_scores
            len_past = (_query_len + i).long()

            if history is None:
                history = token_id.detach()
            else:
                history = torch.cat(
                    (history[beam_idx.view(-1)], token_id.detach()), dim=1
                ).detach()

            # Check for completed beams
            last_tokens = history[:, -1]
            for bi in range(batch_size * num_beams):
                if last_tokens[bi] == eos_token_id:
                    cur_len = history.shape[-1]
                    _score = beam_scores.view(-1)[bi] / cur_len ** args.length_penalty
                    batch_id = bi // num_beams
                    if batch_id not in best_score or best_score[batch_id] < _score:
                        best_score[batch_id] = _score
                        best_sequence[batch_id][:cur_len] = history[bi]
                    beam_scores.view(-1)[bi] = -float('inf')

        # Final check for incomplete beams
        for bi in range(batch_size * num_beams):
            cur_len = history.shape[-1]
            _score = beam_scores.view(-1)[bi] / cur_len ** args.length_penalty
            batch_id = bi // num_beams
            if batch_id not in best_score or best_score[batch_id] < _score:
                best_score[batch_id] = _score
                best_sequence[batch_id][:cur_len] = history[bi]

        # Collect predictions
        _id = _id.cpu()
        best_sequence = best_sequence.cpu()
        for b in range(batch_size):
            sample_id = int(_id[b].item())
            all_predictions[sample_id] = {
                'id': sample_id,
                'predict': best_sequence[b].tolist(),
            }

        if idx % 10 == 0:
            log.info(f'  beam search: batch {idx}/{len(data_iter)}')

    return all_predictions


# ---------------------------------------------------------------------------
#  Decode & Evaluate
# ---------------------------------------------------------------------------

def decode_predictions(predictions: dict, test_file: str) -> tuple:
    """
    解码预测结果并与 E2E 多参考测试数据对齐。
    返回: contexts, references_list, hypotheses
    """
    from transformers import GPT2Tokenizer
    # 优先级: 1) 本地缓存  2) ModelScope
    _ckpt_dir = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', 'examples', 'pretrained_checkpoints'))
    _local_tok_dir = os.path.join(_ckpt_dir, 'gpt2-tokenizer')
    if os.path.isdir(_local_tok_dir):
        tokenizer = GPT2Tokenizer.from_pretrained(_local_tok_dir)
    else:
        from modelscope import snapshot_download as _ms_dl
        _tok_dir = _ms_dl('AI-ModelScope/gpt2')
        tokenizer = GPT2Tokenizer.from_pretrained(_tok_dir)
        try:
            tokenizer.save_pretrained(_local_tok_dir)
        except Exception:
            pass

    # 读测试集，建立 context → references 映射
    context_list = []
    refer_dict = OrderedDict()
    with open(test_file, 'r', encoding='utf-8') as f:
        for line_id, line in enumerate(f):
            items = json.loads(line.strip())
            context = items['context']
            completion = items['completion']
            context_list.append(context)

            # 用 token id list 作为 key (转 tuple)
            _key = tuple(context) if isinstance(context, list) else context
            if _key not in refer_dict:
                refer_dict[_key] = {'references': [], 'sample': ''}

            # 解码 reference
            if isinstance(completion, list):
                ref_text = tokenizer.decode(completion, skip_special_tokens=True).strip()
            else:
                ref_text = completion.strip()
            ref_text = ref_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['references'].append(ref_text)

    # 解码 predictions
    for sample_id, pred_data in predictions.items():
        if sample_id >= len(context_list):
            continue
        ctx = context_list[sample_id]
        _key = tuple(ctx) if isinstance(ctx, list) else ctx
        if _key in refer_dict:
            pred_tokens = pred_data['predict']
            # strip EOS (50256) and zero-padding before decoding
            clean_tokens = []
            for tok in pred_tokens:
                if tok in (50256, 0):
                    break
                clean_tokens.append(tok)
            pred_text = tokenizer.decode(clean_tokens, skip_special_tokens=True)
            pred_text = pred_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()
            refer_dict[_key]['sample'] = pred_text

    # 提取对齐后的结果
    contexts = []
    references_list = []
    hypotheses = []
    for _key, v in refer_dict.items():
        if isinstance(_key, tuple):
            ctx_text = tokenizer.decode(list(_key), skip_special_tokens=True).strip()
        else:
            ctx_text = _key
        contexts.append(ctx_text)
        references_list.append(v['references'])
        hypotheses.append(v.get('sample', ''))

    log.info(f'Decoded: {len(contexts)} unique MRs, '
             f'{sum(len(r) for r in references_list)} total refs')
    return contexts, references_list, hypotheses


# ---------------------------------------------------------------------------
#  Metrics  (corpus-level)
# ---------------------------------------------------------------------------

def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def compute_bleu(references_list, hypotheses, max_n=4):
    """Corpus-level BLEU-1..4."""
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = ref_len = 0

    for refs, hyp in zip(references_list, hypotheses):
        ht = hyp.lower().split()
        hyp_len += len(ht)
        rts = [r.lower().split() for r in refs]
        closest = min(rts, key=lambda r: abs(len(r) - len(ht)))
        ref_len += len(closest)

        for n in range(1, max_n + 1):
            h_ng = Counter(_ngrams(ht, n))
            max_ref: Counter = Counter()
            for rt in rts:
                for ng, c in Counter(_ngrams(rt, n)).items():
                    max_ref[ng] = max(max_ref[ng], c)
            for ng, c in h_ng.items():
                clipped[n - 1] += min(c, max_ref.get(ng, 0))
            total[n - 1] += sum(h_ng.values())

    prec = [clipped[i] / total[i] if total[i] else 0 for i in range(max_n)]

    if hyp_len == 0:
        bp = 0.0
    elif hyp_len >= ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)

    results = {}
    for n in range(1, max_n + 1):
        log_avg = 0.0
        for k in range(n):
            if prec[k] == 0:
                log_avg = float('-inf')
                break
            log_avg += math.log(prec[k]) / n
        bleu_n = bp * math.exp(log_avg) if log_avg != float('-inf') else 0.0
        results[f'BLEU-{n}'] = round(bleu_n * 100, 2)
    return results


def compute_rouge_l(references_list, hypotheses):
    """Sentence-level ROUGE-L F1, averaged."""
    def _lcs(x, y):
        m, n = len(x), len(y)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                curr[j] = prev[j - 1] + 1 if x[i - 1] == y[j - 1] else max(curr[j - 1], prev[j])
            prev = curr
        return prev[n]

    scores = []
    for refs, hyp in zip(references_list, hypotheses):
        ht = hyp.lower().split()
        best = 0.0
        for ref in refs:
            rt = ref.lower().split()
            lcs = _lcs(rt, ht)
            if lcs == 0:
                continue
            p = lcs / len(ht) if ht else 0
            r = lcs / len(rt) if rt else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            best = max(best, f1)
        scores.append(best)
    return round(sum(scores) / len(scores) * 100, 2) if scores else 0.0


def evaluate_metrics(references_list, hypotheses):
    metrics = compute_bleu(references_list, hypotheses)
    metrics['ROUGE-L'] = compute_rouge_l(references_list, hypotheses)
    metrics['num_samples'] = len(references_list)
    return metrics


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)

    # ---- Output directory (提前创建，确保崩溃时也能定位) ----
    if args.output_dir is None:
        ts = time.strftime('%Y%m%d_%H%M%S')
        args.output_dir = os.path.join(
            _SCRIPT_DIR, 'exp',
            f'cenlora_{args.model_card}_{ts}'
        )
    os.makedirs(args.output_dir, exist_ok=True)
    log.info(f'Output directory: {args.output_dir}')

    try:
        # ---- Data directory ----
        data_dir = args.data_dir or find_data_dir()
        log.info(f'E2E data directory: {data_dir}')

        train_file = os.path.join(data_dir, 'train.jsonl')
        valid_file = os.path.join(data_dir, 'valid.jsonl')
        test_file = os.path.join(data_dir, 'test.jsonl')

        for f in [train_file, valid_file, test_file]:
            if not os.path.isfile(f):
                raise FileNotFoundError(f'Data file not found: {f}')

        # ---- Build model ----
        log.info(f'Building model: {args.model_card}, LoRA rank={args.lora_dim}')
        model, config = build_model(args)

        # ---- Load pretrained weights ----
        if args.init_checkpoint is not None:
            load_pretrained_weights(model, args.init_checkpoint)
        else:
            try_load_hf_weights(model, args.model_card, args.device)

        model = model.to(args.device)

        # ---- LoRA: 冻结非 LoRA 参数 ----
        if args.lora_dim > 0:
            lora.mark_only_lora_as_trainable(model)

        total_params, trainable_params = count_parameters(model)
        log.info(f'Total params: {total_params:,} | Trainable: {trainable_params:,} '
                 f'({trainable_params / total_params * 100:.4f}%)')

        # ---- Load datasets (使用 FT_Dataset，与 gpt2_ft.py 完全一致) ----
        log.info('Loading datasets...')
        train_data = FT_Dataset(
            train_file, args.train_batch_size, args.seq_len,
            joint_lm=(args.obj == 'jlm'),
        )
        valid_data = FT_Dataset(
            valid_file, args.valid_batch_size, args.seq_len,
        )
        test_data = FT_Dataset(
            test_file, args.valid_batch_size, args.seq_len, args.eval_len,
        )

        train_loader = DataLoader(
            train_data, batch_size=args.train_batch_size,
            shuffle=True, drop_last=True, num_workers=0,
        )
        valid_loader = DataLoader(
            valid_data, batch_size=args.valid_batch_size,
            shuffle=False, drop_last=False, num_workers=0,
        )
        test_loader = DataLoader(
            test_data, batch_size=args.valid_batch_size,
            shuffle=False, drop_last=False, num_workers=0,
        )

        log.info(f'Train: {train_data.num_examples} samples, {len(train_loader)} batches')
        log.info(f'Valid: {valid_data.num_examples} samples')
        log.info(f'Test:  {test_data.num_examples} samples')

        # ---- 确定 max_step ----
        if args.epochs is not None:
            args.max_step = len(train_loader) * args.epochs
            log.info(f'Using --epochs={args.epochs} → max_step={args.max_step}')

        # ---- Optimizer & Scheduler (复用 optimizer.py 的 linear warmup) ----
        from optimizer import AdamW as CustomAdamW
        from optimizer import get_linear_schedule_with_warmup

        optimizer = CustomAdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr, weight_decay=args.weight_decay,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, args.warmup_step, args.max_step
        )

        log.info(f'Training: max_step={args.max_step}, warmup={args.warmup_step}, '
                 f'eval_interval={args.eval_interval}, lr={args.lr}')

        if args.eval_only:
            log.info('=== Eval-only mode ===')
            _run_eval(model, test_loader, test_file, args)
            return

        # ---- Step-based 训练循环 ----
        total_steps, best_val_ppl = train_loop(
            model, train_loader, valid_loader, optimizer, scheduler, args
        )

        # ---- Load best model for final evaluation ----
        best_path = os.path.join(args.output_dir, 'best_model.pt')
        if os.path.isfile(best_path):
            log.info('=' * 60)
            log.info(f'Loading best model for final evaluation...')
            log.info('=' * 60)
            try:
                best_cp = torch.load(best_path, map_location='cpu')
                model.load_state_dict(best_cp['model_state_dict'])
                model = model.to(args.device)
            except Exception as e:
                log.error(f'Failed to load best model checkpoint: {e}')

        metrics = _run_eval(model, test_loader, test_file, args)

        # ---- Summary ----
        _print_summary(args, metrics, total_steps, best_val_ppl)

        # ---- 保存完整的最终报告 ----
        _save_final_report(args, metrics, total_steps, best_val_ppl)

    except Exception:
        log.error('Experiment failed (see traceback above)', exc_info=True)
        log.info(f'Output directory (partial results may be here): {args.output_dir}')

    finally:
        log.info(f'Experiment finished. Output directory: {args.output_dir}')


def _save_final_report(args, metrics, total_steps, best_val_ppl):
    """保存最终实验报告 JSON，含所有关键指标和配置。"""
    report_path = os.path.join(args.output_dir, 'final_report.json')
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump({
                'model_card': args.model_card,
                'lora_dim': args.lora_dim,
                'lora_alpha': args.lora_alpha,
                'max_step': total_steps,
                'lr': args.lr,
                'train_batch_size': args.train_batch_size,
                'beam': args.beam,
                'best_val_ppl': best_val_ppl,
                'metrics': metrics,
                'output_dir': args.output_dir,
            }, f, indent=2, ensure_ascii=False)
        log.info(f'Final report saved to {report_path}')
    except Exception as e:
        log.error(f'Failed to save final report: {e}')


def _run_eval(model, test_loader, test_file, args):
    """执行完整评估: beam search → decode → metrics。

    每个步骤独立 try-except 保护，任一步骤失败不影响其他步骤的保存。
    即使中间某步失败，也会尽力保存已生成的输出文件。
    """
    log.info('Running beam search generation...')
    predictions = {}
    try:
        predictions = beam_search_generate(model, test_loader, args)
        log.info(f'Generated {len(predictions)} predictions')
    except Exception as e:
        log.error(f'Beam search generation failed: {e}', exc_info=True)
        return {}

    # 1. 保存 raw predictions (独立保护)
    pred_path = os.path.join(args.output_dir, 'predictions.jsonl')
    try:
        with open(pred_path, 'w', encoding='utf-8') as f:
            for _id in sorted(predictions.keys()):
                f.write(json.dumps(predictions[_id], ensure_ascii=False) + '\n')
        log.info(f'Predictions saved to {pred_path}')
    except Exception as e:
        log.error(f'Failed to save predictions: {e}')

    # 2. Decode (独立保护)
    contexts, references_list, hypotheses = [], [], []
    try:
        contexts, references_list, hypotheses = decode_predictions(predictions, test_file)
    except Exception as e:
        log.error(f'Decode predictions failed: {e}', exc_info=True)
        return {'_predictions_saved': os.path.exists(pred_path)}

    # 3. Compute metrics (独立保护)
    metrics = {}
    try:
        metrics = evaluate_metrics(references_list, hypotheses)
    except Exception as e:
        log.error(f'Metrics evaluation failed: {e}', exc_info=True)
        return {'_predictions_saved': os.path.exists(pred_path)}

    # 4. 打印结果 (失败不影响保存)
    try:
        metrics_str = ' | '.join(f'{k}: {v}' for k, v in metrics.items())
        log.info(f'Metrics: {metrics_str}')
    except Exception:
        pass

    # 5. 打印示例 (失败不影响保存)
    try:
        log.info('--- Sample outputs ---')
        for i in range(min(5, len(contexts))):
            ctx = contexts[i]
            ref = references_list[i][0] if references_list[i] else ''
            hyp = hypotheses[i] if i < len(hypotheses) else ''
            log.info(f'  MR:  {ctx[:100]}...' if len(ctx) > 100 else f'  MR:  {ctx}')
            log.info(f'  REF: {ref}')
            log.info(f'  GEN: {hyp}')
            log.info('')
    except Exception as e:
        log.warning(f'Failed to print sample outputs: {e}')

    # 6. 保存 results.json (独立保护)
    result_path = os.path.join(args.output_dir, 'results.json')
    try:
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump({
                'model_card': args.model_card,
                'lora_dim': args.lora_dim,
                'lora_alpha': args.lora_alpha,
                'max_step': args.max_step,
                'lr': args.lr,
                'beam': args.beam,
                'metrics': metrics,
            }, f, indent=2, ensure_ascii=False)
        log.info(f'Results saved to {result_path}')
    except Exception as e:
        log.error(f'Failed to save results: {e}')

    return metrics


def _print_summary(args, metrics, total_steps, best_val_ppl):
    W = 60
    log.info('=' * W)
    log.info('  CenLoRA Sanity Check — Summary')
    log.info('=' * W)
    log.info(f'  Model:       {args.model_card}')
    log.info(f'  LoRA:        rank={args.lora_dim}, alpha={args.lora_alpha}')
    log.info(f'  Training:    {total_steps} steps, lr={args.lr}, bs={args.train_batch_size}')
    log.info(f'  Best val_ppl: {best_val_ppl:.2f}')
    log.info(f'  Beam:        size={args.beam}')
    log.info('')

    for key in ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'ROUGE-L']:
        val = metrics.get(key, 0)
        log.info(f'  {key:>10s}: {val:.2f}')

    log.info('=' * W)

    bleu4 = metrics.get('BLEU-4', 0)
    if bleu4 >= 60:
        log.info('  VERDICT: PASS')
        log.info('  BLEU-4 >= 60, infrastructure is working correctly.')
        log.info('  Proceed to Step 2: debug distributed training.')
    elif bleu4 >= 30:
        log.info('  VERDICT: PARTIAL')
        log.info('  Training is learning but not converging well.')
        log.info('  Check: epochs, learning rate, beam size.')
    else:
        log.info('  VERDICT: FAIL')
        log.info('  Training is not working.')
        log.info('  Check: data loading, weight loading, loss computation.')
    log.info('=' * W)


if __name__ == '__main__':
    main()
