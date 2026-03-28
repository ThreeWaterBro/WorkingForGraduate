#!/usr/bin/env python3
"""
从 ElasticSplit checkpoint 恢复训练后的模型，直接评估（无需重新训练）。

修复说明（对比旧版）：
1. Server LoRA：central_server_model.pt 的 c_attn.weight 存的是 merged 形式
   (eval() 模式下 merge_AB 后 copy_ 进去的)。直接 copy_ 即可得到 W_base + ΔW_server。
2. Client LoRA：异构 checkpoint（5-client, heterogeneous_ranks=4,8,12）场景下，
   global_lora_state.pt 保存的是拼接原始状态（rank=24），不是 SVD 后的 rank=4，
   直接用会 shape 不匹配。改用 client_*_lora.pt：每个 client 用自己的 rank 计算
   ΔW = B @ A * (alpha/r)，再对所有 client 取平均。
3. DataLoader 包裹 FT_Dataset（batch_size=1），保证 beam_search_generate 的 _id.size(0) 有维度。
4. 补齐 METEOR / NIST / CIDEr 指标。

用法:
    python eval_from_checkpoint.py \
        --exp_dir exp/gpt2_e2e_nlg_20260326_210345_cut3_r4_5clients \
        --device cuda:2 --beam 10
"""
import argparse
import json
import logging
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

# ── setup path ──────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_PATH = os.path.join(_SCRIPT_DIR, '..', 'examples', 'src')
for _p in [_SRC_PATH, _SCRIPT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cenlora_sanity_check import (
    beam_search_generate as _bsg,
    decode_predictions as _dp,
    evaluate_metrics as _em,
)
from data_utils import FT_Dataset
from model import GPT2LMModel
from splitmodel import GPT2Config
from model_loader import load_gpt2_pretrained_weights

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _print_section(title: str, width: int = 70) -> None:
    logger.info('=' * width)
    logger.info(f' {title}')
    logger.info('=' * width)


def _print_kv(key: str, value: Any) -> None:
    logger.info(f'  {key:<30s} {value}')


# ── LoRA delta helpers ──────────────────────────────────────────────────────

def _lora_delta_from_checkpoint(
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    alpha: int,
    lora_ind: torch.Tensor,
) -> torch.Tensor:
    """
    Compute LoRA ΔW = B @ A * (alpha/r) and zero-pad to [out_features, in_features].

    Corresponds to MergedLinear.merge_AB() + zero_pad().

    F.conv1d with groups=G:
      - lora_A.unsqueeze(0):  [1, groups*r,  in_features]
      - lora_B.unsqueeze(-1): [groups*out_group, r, 1]
      - groups=G splits input/output channels per group
      - result: [1, groups*out_group, in_features]
    """
    # conv1d: output [1, groups*out_group, in_features]
    delta = torch.nn.functional.conv1d(
        lora_A.unsqueeze(0),    # [1, groups*r, in_features]
        lora_B.unsqueeze(-1),  # [groups*out_group, r, 1]
        groups=2,
    ).squeeze(0)                # [groups*out_group, in_features] = [1536, 768]

    out_features = lora_ind.shape[0]
    in_features = lora_A.shape[1]

    # zero_pad: assign 2D delta rows into lora_ind True positions
    # lora_ind is [out_features]; delta is [groups*out_group, in_features]
    # PyTorch boolean indexing: padded[lora_ind] = delta places delta's row 0..N-1
    # into padded's rows where lora_ind is True (matching order)
    padded = torch.zeros(out_features, in_features, device=delta.device, dtype=delta.dtype)
    padded[lora_ind] = delta  # 2D direct assignment, NOT .view(-1)

    # T(w) = w.T for fan_in_fan_out=True (matches GPT-2 Conv1D convention)
    delta_W = padded.t()   # [out_features, in_features]
    return delta_W * (alpha / lora_B.shape[1])


def _build_lora_ind_from_lora_A(
    lora_A: torch.Tensor,
    out_features: int = 2304,
) -> torch.Tensor:
    """
    Build lora_ind mask for GPT-2's MergedLinear with enable_lora=[True, False, True].

    lora_A shape: [groups * r, in_features] where groups=2 (Q and V active).
    The actual lora_ind mask has ALL rows within Q and V groups set to True
    (NOT just r rows per group). This is because conv1d with groups=2 produces
    output for ALL out_group rows (Q: rows 0..767, K: rows 768..1535, V: rows 1536..2303),
    and zero_pad then maps those full group outputs back.

    For r=4:  lora_ind[0..767]=True (Q, all 768 rows), lora_ind[768..1535]=False (K),
              lora_ind[1536..2303]=True (V, all 768 rows). Total: 1536 True.

    For r=12: lora_ind[0..767]=True (Q, all 768 rows), lora_ind[768..1535]=False (K),
              lora_ind[1536..2303]=True (V, all 768 rows). Total: 1536 True.

    Returns lora_ind: [out_features] boolean mask with 1536 True positions.
    """
    out_group = 768  # GPT-2 hidden size per attention head group

    lora_ind = torch.zeros(out_features, dtype=torch.bool, device=lora_A.device)
    lora_ind[:out_group] = True        # Q group (rows 0..767)
    lora_ind[2*out_group:] = True      # V group (rows 1536..2303)
    # K group (rows 768..1535) is left False
    return lora_ind


def _detect_lora_ind(
    W_eff: torch.Tensor,    # merged weight [in_features, out_features]
    W_base: torch.Tensor,   # pretrained base weight [in_features, out_features]
    threshold: float = 1e-5,
) -> torch.Tensor:
    """
    Detect which output rows are modified by LoRA (non-zero delta).
    W_eff and W_base are both [in_features, out_features].
    Returns lora_ind: [out_features] boolean mask, True where delta is non-zero.

    NOTE: This is only reliable for SERVER layers where the merged weight was produced
    by MergedLinear.eval() with merge_AB(). For CLIENT layers, prefer
    _build_lora_ind_from_lora_A() using the checkpoint's actual lora_A shape.
    """
    delta = W_eff - W_base               # [in_features, out_features]
    delta_padded = delta.T                # [out_features, in_features]
    row_magnitude = delta_padded.abs().max(dim=1)[0]  # [out_features]
    lora_ind = row_magnitude > threshold
    return lora_ind


def _inject_server_lora_into_model(model, central_server_sd, lora_alpha):
    """
    For each server layer:
      1. Detect lora_ind from SERVER delta (first layer only)
      2. Copy checkpoint's merged c_attn.weight directly (W_base + ΔW_server)
    Returns lora_ind for the c_attn layer.
    """
    lora_ind = None

    for ckpt_layer_idx in range(12):
        model_layer_idx = ckpt_layer_idx
        w_key = f'transformer_Server.h.{ckpt_layer_idx}.attn.c_attn.weight'
        b_key = f'transformer_Server.h.{ckpt_layer_idx}.attn.c_attn.bias'

        if w_key not in central_server_sd:
            continue

        W_eff = central_server_sd[w_key]        # [768, 2304] — already merged
        bias_eff = central_server_sd[b_key]     # [2304]

        block = model.transformer.h[model_layer_idx]
        W_base = block.attn.c_attn.weight.data   # [768, 2304]

        # Detect lora_ind from first available layer
        if lora_ind is None:
            lora_ind = _detect_lora_ind(W_eff, W_base)
            n_active = lora_ind.sum().item()
            logger.info(f'  Detected lora_ind: {n_active}/{lora_ind.numel()} active rows '
                        f'(Q+V groups, ~{n_active * 100 // lora_ind.numel()}%)')

        # checkpoint c_attn.weight is already in eval()-merged form:
        # W_eff = W_base + ΔW_server (delta already applied in central_server.eval())
        block.attn.c_attn.weight.data.copy_(W_eff)
        block.attn.c_attn.bias.data.copy_(bias_eff)

    return lora_ind


def _inject_client_lora_into_model(
    model,
    client_lora_list: List[Dict[str, torch.Tensor]],
    cut_layer: int,
    lora_alpha: int,
    lora_ind: torch.Tensor,
):
    """
    Average per-client deltas and inject into client layers (model layers 0..cut_layer-1).

    Each client checkpoint (client_*_lora.pt) contains LoRA with its own rank
    (hetero: 12 / 4 / 8). We compute ΔW_i = B_i @ A_i * (alpha/r_i) for each client,
    average them, then add to base weights.
    """
    if not client_lora_list:
        logger.warning('  No client checkpoints found; skipping Client LoRA injection.')
        return

    client_delta_sum = None
    n_clients = 0

    for client_sd in client_lora_list:
        layer_delta_sum = None
        n_layers = 0

        # Build lora_ind from this client's lora_A shape (Q+V groups, not K)
        sample_lora_A = None
        for k, v in client_sd.items():
            if 'lora_A' in k:
                sample_lora_A = v
                break
        if sample_lora_A is None:
            logger.warning(f'  Client with no lora_A key found, skipping')
            continue
        client_lora_ind = _build_lora_ind_from_lora_A(sample_lora_A)  # [2304]

        for model_layer_idx in range(cut_layer):
            lora_A_key = f'transformer_Client.h.{model_layer_idx}.attn.c_attn.lora_A'
            lora_B_key = f'transformer_Client.h.{model_layer_idx}.attn.c_attn.lora_B'

            if lora_A_key not in client_sd or lora_B_key not in client_sd:
                continue

            lora_A = client_sd[lora_A_key]
            lora_B = client_sd[lora_B_key]
            client_rank = lora_B.shape[1]  # actual rank for this client

            # Compute delta using per-client lora_ind (built from lora_A shape)
            delta_W = _lora_delta_from_checkpoint(
                lora_A, lora_B, lora_alpha, client_lora_ind
            )  # [out_features, in_features]

            if layer_delta_sum is None:
                layer_delta_sum = delta_W
            else:
                layer_delta_sum = layer_delta_sum + delta_W

            n_layers += 1

        if layer_delta_sum is not None:
            if client_delta_sum is None:
                client_delta_sum = layer_delta_sum
            else:
                client_delta_sum = client_delta_sum + layer_delta_sum
            n_clients += 1
            logger.debug(f'  Client {n_clients}: {n_layers} layers, '
                         f'lora_A shape={sample_lora_A.shape}, client_rank={sample_lora_A.shape[0] // 2}')

    if n_clients == 0 or client_delta_sum is None:
        logger.warning('  No valid client LoRA keys found.')
        return

    client_delta_avg = client_delta_sum / n_clients
    # delta_W from _lora_delta_from_checkpoint is already [out_features, in_features] = [768, 2304]
    # (same shape as W_base, matching MergedLinear's T(zero_pad(delta)) output)
    # No .t() needed here — it's already in the correct orientation.

    for model_layer_idx in range(cut_layer):
        block = model.transformer.h[model_layer_idx]
        W_base = block.attn.c_attn.weight.data  # [768, 2304]
        block.attn.c_attn.weight.data.copy_(W_base + client_delta_avg)

    # Derive average client rank from first client's lora_B
    avg_rank = lora_B.shape[1] if lora_B.numel() > 0 else lora_alpha
    logger.info(f'  Client LoRA injected: avg of {n_clients} clients '
                f'(delta scale=alpha/{avg_rank}={lora_alpha}/{avg_rank})')


# ── metric helpers (from main.py) ─────────────────────────────────────────

def _compute_meteor(references_list: List[List[str]], hypotheses: List[str]) -> float:
    """Simplified METEOR: unigram precision/recall harmonic mean."""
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


def _ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def _compute_nist(
    references_list: List[List[str]],
    hypotheses: List[str],
    max_n: int = 5,
) -> float:
    """NIST MT metric."""
    all_ref_ngram_count = Counter()
    total_ref_words = 0
    for refs in references_list:
        for ref in refs:
            tokens = ref.lower().split()
            total_ref_words += len(tokens)
            for n in range(1, max_n + 1):
                for ng in _ngrams(tokens, n):
                    all_ref_ngram_count[ng] += 1

    nist_scores = []
    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        hyp_len = len(hyp_tokens)
        nist_score = 0.0
        for n in range(1, max_n + 1):
            hyp_ng = Counter(_ngrams(hyp_tokens, n))
            num = 0.0
            den = 0.0
            for ng, cnt in hyp_ng.items():
                ref_cnt = all_ref_ngram_count.get(ng, 0)
                if ref_cnt > 0:
                    weight = 1.0 / min(n, max_n)
                    info = max(0, math.log(ref_cnt) - n * math.log(total_ref_words))
                    num += cnt * weight * info
                    den += cnt
            if den > 0:
                nist_score += num / den
        L_ref = max(sum(len(r.lower().split()) for r in refs) / max(len(refs), 1), 1)
        beta = math.log(2) / (math.log(L_ref) ** 2) if L_ref > 1 else 0
        L_sys = max(hyp_len, 1)
        bp = math.exp(beta * min(0, L_sys - L_ref) ** 2)
        nist_scores.append(round(nist_score * bp, 4))

    return round(sum(nist_scores) / max(len(nist_scores), 1), 4)


def _compute_cider(
    references_list: List[List[str]],
    hypotheses: List[str],
    max_n: int = 4,
) -> float:
    """Simplified CIDEr-D: TF-IDF weighted n-gram cosine similarity."""
    num_docs = len(references_list)

    def _tfidf(tokens, n, doc_freq):
        tf = Counter(_ngrams(tokens, n))
        total = sum(tf.values()) or 1
        vec = {}
        for ng, cnt in tf.items():
            tf_val = cnt / total
            idf_val = math.log(max(num_docs, 1) / max(doc_freq.get(ng, 0), 1))
            vec[ng] = tf_val * idf_val
        return vec

    def _cosine(v1, v2):
        keys = set(v1) | set(v2)
        dot = sum(v1.get(k, 0) * v2.get(k, 0) for k in keys)
        n1 = math.sqrt(sum(v ** 2 for v in v1.values())) or 1
        n2 = math.sqrt(sum(v ** 2 for v in v2.values())) or 1
        return dot / (n1 * n2)

    total_score = 0.0
    for n in range(1, max_n + 1):
        doc_freq: Counter = Counter()
        for refs in references_list:
            seen = set()
            for ref in refs:
                for ng in set(_ngrams(ref.lower().split(), n)):
                    seen.add(ng)
            for ng in seen:
                doc_freq[ng] += 1

        n_score = 0.0
        for refs, hyp in zip(references_list, hypotheses):
            hyp_vec = _tfidf(hyp.lower().split(), n, doc_freq)
            ref_scores = []
            for ref in refs:
                ref_vec = _tfidf(ref.lower().split(), n, doc_freq)
                ref_scores.append(_cosine(hyp_vec, ref_vec))
            n_score += max(ref_scores) if ref_scores else 0
        total_score += n_score / max(num_docs, 1)

    return round(total_score / max_n * 10, 4)  # CIDEr convention: multiply by 10


def evaluate_all_metrics(
    references_list: List[List[str]],
    hypotheses: List[str],
) -> Dict:
    """Compute all 8 metrics: BLEU-1..4, ROUGE-L, METEOR, NIST, CIDEr."""
    metrics = _em(references_list, hypotheses)     # BLEU-1..4, ROUGE-L
    metrics['METEOR'] = _compute_meteor(references_list, hypotheses)
    metrics['NIST'] = _compute_nist(references_list, hypotheses)
    metrics['CIDEr'] = _compute_cider(references_list, hypotheses)
    return metrics


# ── model building ──────────────────────────────────────────────────────────

def build_full_model(
    central_server_sd: Dict[str, torch.Tensor],
    client_lora_list: List[Dict[str, torch.Tensor]],
    config: Dict[str, Any],
    device: str,
) -> torch.nn.Module:
    """
    Build full 12-layer GPT2LMModel (lora_attn_dim=0), inject Server + Client LoRA.

    Injection strategy:
    - model.eval() first (MergedLinear.merged=False, no merge on weight)
    - Copy server merged weight directly (W_base + ΔW_server already baked in)
    - Compute per-client ΔW from client_*_lora.pt at each client's own rank,
      average, then add to base weights for client layers
    - Set merged=True for all MergedLinear to block future double-merge
    """
    lora_alpha = config.get('lora_alpha', 128)
    cut_layer = config.get('cut_layer', 3)

    gpt2_cfg = GPT2Config(
        vocab_size_or_config_json_file=50257,
        n_positions=1024,
        n_ctx=1024,
        n_embd=768,
        n_layer=12,
        n_head=12,
        lora_attn_dim=0,
        lora_attn_alpha=0,
        lora_dropout=0.0,
    )

    model = GPT2LMModel(gpt2_cfg)
    load_gpt2_pretrained_weights(model, config['model_name'])

    # First eval(): MergedLinear.merged=False, so weight.data stays at W_base
    # (No merge yet — we haven't called merge_AB)
    model.eval()

    _print_section('注入 LoRA 权重')

    # Step 1: Inject server layers (layers 0..11)
    # checkpoint c_attn.weight = W_base + ΔW_server (eval()-merged form)
    lora_ind = _inject_server_lora_into_model(model, central_server_sd, lora_alpha)
    logger.info(f'  Server LoRA injected: {sum(1 for k in central_server_sd if "transformer_Server" in k and "weight" in k)} layers')

    # Step 2: Inject client layers (layers 0..cut_layer-1)
    # Each client has its own rank; compute ΔW at that rank and average
    _inject_client_lora_into_model(model, client_lora_list, cut_layer, lora_alpha, lora_ind)

    # Step 3: Lock all MergedLinear so future eval() won't double-merge
    # After direct weight.data injection, weight already has delta baked in.
    # Setting merged=True prevents merge_AB() from adding delta again.
    for module in model.modules():
        if hasattr(module, 'merged'):
            module.merged = True

    model.to(device)
    return model


def build_baseline_model(config: Dict[str, Any], device: str) -> torch.nn.Module:
    """Build GPT2LMModel without LoRA (lora_attn_dim=0, pretrained weights only)."""
    gpt2_cfg = GPT2Config(
        vocab_size_or_config_json_file=50257,
        n_positions=1024,
        n_ctx=1024,
        n_embd=768,
        n_layer=12,
        n_head=12,
        lora_attn_dim=0,
        lora_attn_alpha=0,
        lora_dropout=0.0,
    )

    model = GPT2LMModel(gpt2_cfg)
    load_gpt2_pretrained_weights(model, config['model_name'])
    model.to(device)
    model.eval()
    return model


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', type=str, required=True,
                        help='实验目录（含 checkpoint_final/）')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--beam', type=int, default=10)
    parser.add_argument('--no_repeat_ngram_size', type=int, default=4)
    parser.add_argument('--length_penalty', type=float, default=1.0)
    parser.add_argument('--eval_len', type=int, default=128)
    parser.add_argument('--seq_len', type=int, default=512)
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.exp_dir, 'checkpoint_final')
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f'Checkpoint 目录不存在: {ckpt_dir}')

    # ── Load checkpoint ─────────────────────────────────────────────────────
    central_sd = torch.load(
        os.path.join(ckpt_dir, 'central_server_model.pt'),
        map_location='cpu', weights_only=False
    )
    with open(os.path.join(ckpt_dir, 'training_config.json')) as f:
        config = json.load(f)

    # ── Load all client_*_lora.pt ───────────────────────────────────────────
    client_lora_list = []
    for fname in sorted(os.listdir(ckpt_dir)):
        if fname.startswith('client_') and fname.endswith('_lora.pt'):
            client_sd = torch.load(
                os.path.join(ckpt_dir, fname),
                map_location='cpu', weights_only=False
            )
            client_lora_list.append(client_sd)
            # Show rank info from first lora_A found
            for k, v in client_sd.items():
                if 'lora_A' in k:
                    logger.info(f'  Loaded {fname}: lora_A={v.shape}  '
                                f'→ client_rank={v.shape[0] // 2}')
                    break

    logger.info(f'Checkpoint: {ckpt_dir}')
    logger.info(f'  model={config["model_name"]}  dataset={config["dataset"]}')
    logger.info(f'  cut_layer={config["cut_layer"]}  lora_rank={config["lora_rank"]}')
    logger.info(f'  lora_alpha={config.get("lora_alpha", 128)}')
    logger.info(f'  heterogeneous={config.get("enable_heterogeneous", False)}')
    logger.info(f'  heterogeneous_ranks={config.get("heterogeneous_ranks", "N/A")}')
    n_server_weight = sum(1 for k in central_sd if 'transformer_Server' in k and 'weight' in k)
    logger.info(f'  central_server weight keys={n_server_weight}  '
                f'client checkpoints={len(client_lora_list)}')

    # ── Locate test.jsonl ────────────────────────────────────────────────────
    _dataset_dirs = {
        'e2e_nlg': 'e2e',
        'e2e': 'e2e',
        'dart': 'dart',
        'webnlg': 'webnlg_challenge_2017',
        'webnlg_challenge_2017': 'webnlg_challenge_2017',
    }
    _ds_subdir = _dataset_dirs.get(config['dataset'].lower(), config['dataset'])
    _data_root = os.path.join(_SCRIPT_DIR, '..', 'examples', 'data')
    test_file = os.path.join(_data_root, _ds_subdir, 'test.jsonl')

    if not os.path.isfile(test_file):
        logger.error(f'test.jsonl 未找到: {test_file}')
        return

    logger.info(f'Test file: {test_file}')

    # ── Load test data with DataLoader (batch_size=1 for beam_search) ────────
    test_data = FT_Dataset(test_file, 4, config.get('seq_len', 512), args.eval_len)
    test_loader = DataLoader(
        test_data, batch_size=1,
        shuffle=False, drop_last=False, num_workers=0,
    )

    class _BeamArgs:
        beam: int = args.beam
        no_repeat_ngram_size: int = args.no_repeat_ngram_size
        length_penalty: float = args.length_penalty
        eval_len: int = args.eval_len
        device: str = args.device

    # ── Finetuned ────────────────────────────────────────────────────────────
    _print_section('Finetuned 模型评估（Server + Client LoRA 直接注入权重）')
    finetuned_model = build_full_model(central_sd, client_lora_list, config, args.device)
    predictions = _bsg(finetuned_model, test_loader, _BeamArgs())
    contexts, refs, hyps = _dp(predictions, test_file)
    finetuned_metrics = evaluate_all_metrics(refs, hyps)
    finetuned_metrics['num_samples'] = len(refs)
    finetuned_metrics['samples'] = [
        {'context': c, 'references': r, 'hypothesis': h}
        for c, r, h in zip(contexts, refs, hyps)
    ]
    del finetuned_model
    torch.cuda.empty_cache()

    logger.info(
        f'Finetuned → BLEU-4={finetuned_metrics.get("BLEU-4", 0):.2f}  '
        f'ROUGE-L={finetuned_metrics.get("ROUGE-L", 0):.2f}  '
        f'METEOR={finetuned_metrics.get("METEOR", 0):.2f}  '
        f'CIDEr={finetuned_metrics.get("CIDEr", 0):.2f}  '
        f'n={finetuned_metrics["num_samples"]}'
    )

    # ── Baseline ────────────────────────────────────────────────────────────
    _print_section('Baseline 模型评估（GPT-2 原始权重，无 LoRA）')
    baseline_model = build_baseline_model(config, args.device)
    predictions2 = _bsg(baseline_model, test_loader, _BeamArgs())
    contexts2, refs2, hyps2 = _dp(predictions2, test_file)
    baseline_metrics = evaluate_all_metrics(refs2, hyps2)
    baseline_metrics['num_samples'] = len(refs2)
    baseline_metrics['samples'] = [
        {'context': c, 'references': r, 'hypothesis': h}
        for c, r, h in zip(contexts2, refs2, hyps2)
    ]
    del baseline_model
    torch.cuda.empty_cache()

    logger.info(
        f'Baseline → BLEU-4={baseline_metrics.get("BLEU-4", 0):.2f}  '
        f'ROUGE-L={baseline_metrics.get("ROUGE-L", 0):.2f}  '
        f'n={baseline_metrics["num_samples"]}'
    )

    # ── Save results ─────────────────────────────────────────────────────────
    def _save(name: str, metrics: Dict) -> None:
        path = os.path.join(args.exp_dir, name)
        serializable = {k: v for k, v in metrics.items() if k != 'samples'}
        serializable['samples'] = metrics.get('samples', [])
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        logger.info(f'已保存: {path}')

    _save('eval_finetuned.json', finetuned_metrics)
    _save('eval_baseline.json', baseline_metrics)

    # ── Summary ─────────────────────────────────────────────────────────────
    _METRIC_KEYS = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4',
                    'ROUGE-L', 'METEOR', 'NIST', 'CIDEr']

    _print_section('评估结果汇总')
    _print_kv('模型', config['model_name'])
    _print_kv('数据集', config['dataset'])
    _print_kv('cut_layer', config['cut_layer'])
    _print_kv('lora_rank (server)', config['lora_rank'])
    _print_kv('lora_alpha', config.get('lora_alpha', 128))
    _print_kv('异构模式', config.get('enable_heterogeneous', False))
    _print_kv('异构 ranks', config.get('heterogeneous_ranks', 'N/A'))
    _print_kv('样本数', finetuned_metrics['num_samples'])

    _print_section('Finetuned', 60)
    for key in _METRIC_KEYS:
        _print_kv(key, f'{finetuned_metrics.get(key, 0):.4f}')

    _print_section('Baseline (GPT-2, 无 LoRA)', 60)
    for key in _METRIC_KEYS:
        _print_kv(key, f'{baseline_metrics.get(key, 0):.4f}')


if __name__ == '__main__':
    main()
