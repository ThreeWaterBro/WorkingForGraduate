#!/usr/bin/env python
"""
Standalone E2E evaluation — compute BLEU / NIST / ROUGE-L / METEOR / CIDEr
from a saved predictions.jsonl.

Uses the official E2E Challenge evaluation framework (pymteval + pycocoevalcap)
to ensure results are comparable with published baselines (e.g. SplitLoRA paper).

Usage:
    cd /home/liuweicai/code/SplitFM-main/SplitLoRA/elastic_split
    python eval_from_predictions.py \
        --predictions exp/cenlora_gpt2.sm_20260325_013802/predictions.jsonl \
        --test_file ../examples/data/e2e/test.jsonl
"""

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from collections import OrderedDict
from typing import Dict, List, Tuple

# past.utils.old_div = Python 3 true division (a / b)
def old_div(a, b):
    """Compatibility shim: Python 3 division (same as past.utils.old_div)."""
    return a / b


# Fake `past.utils` module so pycocoevalcap's cider/rouge can import it
import types
_past_utils = types.ModuleType('past.utils')
_past_utils.old_div = staticmethod(lambda a, b: a / b)
sys.modules['past.utils'] = _past_utils

# ---------------------------------------------------------------------------
#  Paths
# ---------------------------------------------------------------------------

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_EVAL_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', 'examples', 'eval', 'e2e'))
_PYCOCOEVALCAP_DIR = os.path.join(_EVAL_DIR, 'pycocoevalcap')

for _p in [_EVAL_DIR, _PYCOCOEVALCAP_DIR, os.path.join(_EVAL_DIR, 'pycocotools')]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
#  Tokenizer
# ---------------------------------------------------------------------------

def load_tokenizer():
    """加载 GPT-2 tokenizer，优先级: 本地缓存 > ModelScope."""
    from transformers import GPT2Tokenizer
    _ckpt_dir = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', 'examples', 'pretrained_checkpoints'))
    _local_tok_dir = os.path.join(_ckpt_dir, 'gpt2-tokenizer')

    if os.path.isdir(_local_tok_dir):
        print(f'[Tokenizer] Loading from local: {_local_tok_dir}')
        return GPT2Tokenizer.from_pretrained(_local_tok_dir)

    from modelscope import snapshot_download
    print('[Tokenizer] Downloading from ModelScope (AI-ModelScope/gpt2) ...')
    _tok_dir = snapshot_download('AI-ModelScope/gpt2')
    tokenizer = GPT2Tokenizer.from_pretrained(_tok_dir)
    print(f'[Tokenizer] Caching to {_local_tok_dir} ...')
    try:
        tokenizer.save_pretrained(_local_tok_dir)
    except Exception:
        pass
    return tokenizer


# ---------------------------------------------------------------------------
#  Decoding
# ---------------------------------------------------------------------------

def decode_predictions(predictions: dict, test_file: str, tokenizer):
    """
    Decode token-ID predictions and align with E2E multi-reference test data.

    E2E test.jsonl has 4693 lines with duplicate MRs (~630 unique MRs).
    Predictions use line-index sample_id (0-4692).

    Strategy:
    - refer_by_line: list matching line indices → (mr_text, ref_text)
    - refer_by_key:  {mr_text → {'refs': [...], 'sample': ''}}
    - Match predictions by sample_id → refer_by_line → refer_by_key
    - First non-empty decode per unique MR is stored as hypothesis.
    """
    refer_by_line: List[Tuple[str, str]] = []
    refer_by_key: Dict = {}

    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            items = json.loads(line.strip())
            context = items['context']
            completion = items['completion']

            if isinstance(context, list):
                mr_text = tokenizer.decode(context, skip_special_tokens=True).strip()
            else:
                mr_text = context.strip()

            if isinstance(completion, list):
                ref_text = tokenizer.decode(completion, skip_special_tokens=True).strip()
            else:
                ref_text = completion.strip()
            ref_text = ref_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()

            refer_by_line.append((mr_text, ref_text))
            if mr_text not in refer_by_key:
                refer_by_key[mr_text] = {'refs': [], 'sample': ''}
            refer_by_key[mr_text]['refs'].append(ref_text)

    for sample_id, pred_data in predictions.items():
        if sample_id >= len(refer_by_line):
            continue
        mr_text, _ = refer_by_line[sample_id]
        if mr_text not in refer_by_key:
            continue

        pred_tokens = pred_data['predict']
        clean_tokens = [t for t in pred_tokens if t not in (50256, 0)]
        pred_text = tokenizer.decode(clean_tokens, skip_special_tokens=True)
        pred_text = pred_text.split('<|endoftext|>')[0].split('\n\n')[0].strip()

        if not refer_by_key[mr_text]['sample']:
            refer_by_key[mr_text]['sample'] = pred_text

    contexts, references_list, hypotheses = [], [], []
    for mr_text in refer_by_key.keys():
        v = refer_by_key[mr_text]
        contexts.append(mr_text)
        references_list.append(v['refs'])
        hypotheses.append(v.get('sample', ''))

    return contexts, references_list, hypotheses


# ---------------------------------------------------------------------------
#  Metrics
# ---------------------------------------------------------------------------

def _mteval_tokenize(sent: str) -> List[str]:
    """MOSES-style tokenization, matching mteval-v13a.pl."""
    sent = re.sub(r'<skipped>', '', sent)
    sent = re.sub(r'-\n', '', sent)
    sent = re.sub(r'\n', ' ', sent)
    sent = re.sub(r'&quot;', '"', sent)
    sent = re.sub(r'&amp;', '&', sent)
    sent = re.sub(r'&lt;', '<', sent)
    sent = re.sub(r'&gt;', '>', sent)
    sent = ' ' + sent + ' '
    sent = re.sub(r'([\{-\~\[-\` -\&\(-\+\:-\@\/])', r' \1 ', sent)
    sent = re.sub(r'([^0-9])([\.,])', r'\1 \2 ', sent)
    sent = re.sub(r'([\.,])([^0-9])', r' \1 \2', sent)
    sent = re.sub(r'([0-9])(-)', r'\1 \2 ', sent)
    sent = re.sub(r'\s+', ' ', sent)
    return sent.strip().split(' ')


def _bleu_score(hyp: str, refs: List[str]) -> float:
    """
    Corpus-level BLEU-4 using pymteval approach (MOSES tokenization, closest ref, no smoothing).
    Returns float in [0, 1].
    """
    hyp_tok = _mteval_tokenize(hyp)
    max_n = 4
    hits = [0] * max_n
    cand_lens = [0] * max_n

    for i in range(max_n):
        if len(hyp_tok) <= i:
            continue
        hy_ngs = [tuple(hyp_tok[j:j + i + 1]) for j in range(len(hyp_tok) - i)]
        hyp_counts = defaultdict(int)
        for ng in hy_ngs:
            hyp_counts[ng] += 1

        all_ref_counts = defaultdict(int)
        for ref in refs:
            rt = _mteval_tokenize(ref)
            r_ngs = [tuple(rt[j:j + i + 1]) for j in range(len(rt) - i)]
            for ng in r_ngs:
                all_ref_counts[ng] = max(all_ref_counts[ng], 1)

        for ng, cnt in hyp_counts.items():
            hits[i] += min(cnt, all_ref_counts.get(ng, 0))
        cand_lens[i] += len(hyp_tok) - i

    closest_ref = min(refs, key=lambda r: (abs(len(_mteval_tokenize(r)) - len(hyp_tok)), len(_mteval_tokenize(r))))
    ref_len = len(_mteval_tokenize(closest_ref))

    if cand_lens[0] <= ref_len:
        bp = math.exp(1.0 - ref_len / float(cand_lens[0] if cand_lens[0] else 1e-5))
    else:
        bp = 1.0

    prec_log = 0.0
    for i in range(max_n):
        nh = max(hits[i], 1e-15)
        nl = max(cand_lens[i], 1e-9)
        prec_log += math.log(nh / nl) / max_n

    return bp * math.exp(prec_log)


def _nist_score_corpora(references_list: List[List[str]], hypotheses: List[str]):
    """
    Corpus-level NIST-5 following pymteval.py / mteval-v13a.pl.

    Key: Information weights are computed from GLOBAL reference n-gram frequencies
    accumulated over the ENTIRE corpus (not per-sample).
    NIST = BP * sum_n( sum_hits_info(ngram) / total_hyp_ngrams(n) )
    where info(ngram) = log2(parent_freq / current_freq) from corpus-wide refs.
    """
    max_n = 5
    BETA = -math.log(0.5) / (math.log(1.5) ** 2)

    # --- Phase 1: Accumulate corpus-wide statistics ---
    hit_ngrams = [[] for _ in range(max_n)]          # hit_ngrams[n][sample_idx] = {ngram: clipped_hits}
    cand_lens = [[] for _ in range(max_n)]           # cand_lens[n][sample_idx] = hyp_len - n
    ref_ngrams = [defaultdict(int) for _ in range(max_n + 1)]  # ref_ngrams[n][ngram] = corpus count
    avg_ref_len = 0.0

    for refs, hyp in zip(references_list, hypotheses):
        hyp_tok = _mteval_tokenize(hyp)
        ref_len_sum = 0.0

        for n in range(1, max_n + 1):
            cand_lens[n - 1].append(len(hyp_tok) - (n - 1))

            # merged reference n-grams for this sample (max count across refs)
            merged_ref = defaultdict(int)
            for ref in refs:
                rt = _mteval_tokenize(ref)
                for j in range(len(rt) - (n - 1)):
                    ng = tuple(rt[j:j + n])
                    merged_ref[ng] = max(merged_ref[ng], 1)

            # clipped hypothesis n-grams
            hy_ngs = [tuple(hyp_tok[j:j + n]) for j in range(len(hyp_tok) - (n - 1))]
            hy_counts = defaultdict(int)
            for ng in hy_ngs:
                hy_counts[ng] += 1

            hn = {}
            for ng, cnt in hy_counts.items():
                h = min(cnt, merged_ref.get(ng, 0))
                if h:
                    hn[ng] = h
            hit_ngrams[n - 1].append(hn)

        # accumulate reference n-grams across ALL references in the corpus
        for ref in refs:
            rt = _mteval_tokenize(ref)
            ref_len_sum += len(rt)
            for n in range(1, max_n + 1):
                for j in range(len(rt) - (n - 1)):
                    ng = tuple(rt[j:j + n])
                    ref_ngrams[n][ng] += 1

        ref_ngrams[0][()] += int(ref_len_sum)
        avg_ref_len += ref_len_sum / len(refs)

    # --- Phase 2: Compute information weights & score ---
    def info(ngram):
        """NIST informativeness: log2(parent_ngram_freq / current_ngram_freq)."""
        n = len(ngram)
        if ngram not in ref_ngrams[n]:
            return 0.0
        parent = ngram[:-1]
        num = ref_ngrams[n - 1].get(parent, 1)
        den = ref_ngrams[n][ngram]
        return math.log(old_div(num, den), 2)

    hit_infos = [0.0] * max_n
    total_lens = [0] * max_n

    for n in range(max_n):
        for hngs in hit_ngrams[n]:
            for ng, cnt in hngs.items():
                hit_infos[n] += info(ng) * cnt
        total_lens[n] = sum(cand_lens[n])

    # Micro-averaged info-weighted precision
    nist_sum = sum(old_div(h, l) for h, l in zip(hit_infos, total_lens) if l > 0)

    # NIST length penalty
    ratio = old_div(sum(cand_lens[0]), avg_ref_len)
    if ratio >= 1:
        bp = 1.0
    elif ratio <= 0:
        bp = 0.0
    else:
        bp = math.exp(-BETA * (math.log(ratio) ** 2))

    return bp * nist_sum


def compute_metrics(references_list: List[List[str]], hypotheses: List[str]):
    """
    Compute all E2E metrics using the official E2E Challenge evaluation framework.

    BLEU:  pymteval-style (MOSES tokenization, closest ref BP)
    NIST:  pymteval-style (information-weighted precision, NIST BP)
    ROUGE: pycocoevalcap (LCS-based)
    METEOR: pycocoevalcap (requires Java meteor-1.5.jar)
    CIDEr: pycocoevalcap (TF-IDF cosine similarity)

    Returns dict with:
        BLEU-1, BLEU-2, BLEU-3, BLEU-4, NIST, ROUGE-L, METEOR, CIDEr
    All values are in standard scales (BLEU/ROUGE: [0,100]; NIST: [0,~10];
    METEOR: [0,1]; CIDEr: [0,~10]).
    """
    # ---- BLEU (accumulate across corpus) ----
    max_n = 4
    total_hits = [0] * max_n
    total_cand_lens = [0] * max_n
    total_ref_len = 0

    for refs, hyp in zip(references_list, hypotheses):
        hyp_tok = _mteval_tokenize(hyp)
        for i in range(max_n):
            if len(hyp_tok) <= i:
                continue
            hy_ngs = [tuple(hyp_tok[j:j + i + 1]) for j in range(len(hyp_tok) - i)]
            hyp_counts = defaultdict(int)
            for ng in hy_ngs:
                hyp_counts[ng] += 1
            all_ref_counts = defaultdict(int)
            for ref in refs:
                rt = _mteval_tokenize(ref)
                r_ngs = [tuple(rt[j:j + i + 1]) for j in range(len(rt) - i)]
                for ng in r_ngs:
                    all_ref_counts[ng] = max(all_ref_counts[ng], 1)
            for ng, cnt in hyp_counts.items():
                total_hits[i] += min(cnt, all_ref_counts.get(ng, 0))
            total_cand_lens[i] += len(hyp_tok) - i

        closest_ref = min(refs, key=lambda r: (abs(len(_mteval_tokenize(r)) - len(hyp_tok)), len(_mteval_tokenize(r))))
        total_ref_len += len(_mteval_tokenize(closest_ref))

    if total_cand_lens[0] <= total_ref_len:
        bp = math.exp(1.0 - old_div(total_ref_len, float(total_cand_lens[0] if total_cand_lens[0] else 1e-5)))
    else:
        bp = 1.0

    bleu = {}
    prec_log = 0.0
    for i in range(max_n):
        nh = max(total_hits[i], 1e-15)
        nl = max(total_cand_lens[i], 1e-9)
        prec = nh / nl
        bleu[f'BLEU-{i+1}'] = round(prec * 100, 2)
        prec_log += math.log(prec) / max_n
    bleu['BLEU-4'] = round(bp * math.exp(prec_log) * 100, 2)

    # ---- NIST (corpus-level, info weights from all refs) ----
    nist_val = _nist_score_corpora(references_list, hypotheses)

    # ---- ROUGE-L, CIDEr ----
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider

    gts = {f'inst-{i}': refs for i, refs in enumerate(references_list)}
    res = {f'inst-{i}': [hyp] for i, hyp in enumerate(hypotheses)}

    rouge_scorer = Rouge()
    rouge_val, _ = rouge_scorer.compute_score(gts, res)

    cider_scorer = Cider(n=4, sigma=6.0)
    cider_val, _ = cider_scorer.compute_score(gts, res)

    # ---- METEOR ----
    meteor_val = None
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        meteor_scorer = Meteor()
        meteor_val, _ = meteor_scorer.compute_score(gts, res)
    except Exception:
        print('[METEOR] meteor-1.5.jar not found or Java not installed, skipping.')

    return {
        'BLEU-1': bleu['BLEU-1'],
        'BLEU-2': bleu['BLEU-2'],
        'BLEU-3': bleu['BLEU-3'],
        'BLEU-4': bleu['BLEU-4'],
        'NIST':   round(nist_val, 4),
        'ROUGE-L': round(rouge_val * 100, 2),
        'METEOR': round(meteor_val, 4) if meteor_val is not None else None,
        'CIDEr':  round(cider_val, 4),
    }


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate predictions against E2E references using official metrics.'
    )
    parser.add_argument('--predictions', required=True,
                        help='Path to predictions.jsonl')
    parser.add_argument('--test_file', required=True,
                        help='Path to test.jsonl')
    parser.add_argument('--output_json', default=None,
                        help='Output JSON path (defaults to predictions dir)')
    parser.add_argument('--show_samples', type=int, default=5,
                        help='Number of sample outputs to print')
    args = parser.parse_args()

    print('=' * 60)
    print('  eval_from_predictions.py — E2E Evaluation')
    print('=' * 60)
    print(f'  Predictions : {args.predictions}')
    print(f'  Test file   : {args.test_file}')
    print('=' * 60)

    # 1. Tokenizer
    print('\n[Step 1] Loading GPT-2 tokenizer ...')
    tokenizer = load_tokenizer()
    print(f'  Vocab size: {tokenizer.vocab_size}')

    # 2. Predictions
    print('\n[Step 2] Loading predictions ...')
    predictions = {}
    with open(args.predictions, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line.strip())
            sid = obj.get('id', len(predictions))
            predictions[sid] = obj
    print(f'  Loaded {len(predictions)} predictions.')

    # 3. Decode
    print('\n[Step 3] Decoding predictions & aligning with references ...')
    contexts, references_list, hypotheses = decode_predictions(predictions, args.test_file, tokenizer)
    num_unique = len(contexts)
    num_refs = sum(len(r) for r in references_list)
    non_empty = sum(1 for h in hypotheses if h.strip())
    print(f'  {num_unique} unique MRs, {num_refs} total references.')
    print(f'  Non-empty hypotheses: {non_empty}/{num_unique}')

    # 4. Metrics
    print('\n[Step 4] Computing metrics ...')
    metrics = compute_metrics(references_list, hypotheses)
    metrics['num_samples'] = num_unique

    # 5. Print
    print('\n' + '=' * 60)
    print('  RESULTS')
    print('=' * 60)
    order = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'NIST', 'ROUGE-L', 'METEOR', 'CIDEr']
    for k in order:
        if k in metrics and metrics[k] is not None:
            print(f'  {k:>10s}: {metrics[k]:.4f}')
    print(f'  {"num_samples":>10s}: {metrics["num_samples"]}')
    print('=' * 60)

    bleu4 = metrics.get('BLEU-4', 0)
    if bleu4 >= 60:
        print('  VERDICT: PASS  (BLEU-4 >= 60)')
    elif bleu4 >= 30:
        print('  VERDICT: PARTIAL')
    else:
        print('  VERDICT: FAIL')
    print('=' * 60)

    # 6. Samples
    if args.show_samples > 0:
        print(f'\n[Step 5] Sample outputs (first {min(args.show_samples, num_unique)}):')
        for i in range(min(args.show_samples, num_unique)):
            print(f'\n  --- Sample {i+1} ---')
            print(f'  MR : {contexts[i][:120]}...' if len(contexts[i]) > 120 else f'  MR : {contexts[i]}')
            print(f'  REF: {references_list[i][0] if references_list[i] else ""}')
            print(f'  GEN: {hypotheses[i]}')

    # 7. Save
    if args.output_json is None:
        args.output_json = os.path.join(
            os.path.dirname(os.path.abspath(args.predictions)), 'eval_metrics.json')
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f'\nMetrics saved to: {args.output_json}')


if __name__ == '__main__':
    main()
