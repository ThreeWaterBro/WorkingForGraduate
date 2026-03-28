# ElasticSplit 训练入口
#
# 使用方法:
#   python main.py --config config.yaml
#   python main.py --model_name gpt2 --num_clients 5 --num_rounds 100
#   python main.py --mode single_node --num_clients 3 --frozen_ratio 0.5

import argparse
import json
import logging
import math
import os
import re
import sys
import traceback
import time
from collections import Counter
from typing import List, Dict, Any, Optional

import torch

# 添加项目路径
# 注意：这里添加 __file__ 的父目录（即 SplitLoRA/），使得 `from elastic_split import ...` 能正确解析
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elastic_split import (
    CentralServer,
    AggregationServer,
    ElasticClient,
    ElasticSplitServer,
    DeviceClassifier
)
from elastic_split.logger import ExperimentLogger

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """命令行参数解析"""
    parser = argparse.ArgumentParser(
        description='ElasticSplit 异构设备联邦学习训练',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ============= 模型配置 =============
    model_group = parser.add_argument_group('模型配置')
    model_group.add_argument('--model_name', type=str, default='gpt2',
                             help='模型名称 (gpt2, gpt2-medium, etc.)')
    model_group.add_argument('--cut_layer', type=int, default=3,
                             help='客户端切割层数 (Client层数)')
    model_group.add_argument('--lora_rank', type=int, default=8,
                             help='LoRA秩')
    model_group.add_argument('--lora_alpha', type=int, default=128,
                             help='LoRA alpha参数')
    model_group.add_argument('--lora_dropout', type=float, default=0.0,
                             help='LoRA dropout率')

    # ============= 服务器配置 =============
    server_group = parser.add_argument_group('服务器配置')
    server_group.add_argument('--aggregation_interval', type=int, default=5,
                              help='聚合间隔 (每多少轮聚合一次)')
    server_group.add_argument('--enable_heterogeneous', action='store_true', default=True,
                              help='启用异构LoRA聚合 (HSplitLoRA)')
    server_group.add_argument('--frozen_buffer_size', type=int, default=4,
                              help='Frozen客户端缓冲区大小')

    # ============= 客户端配置 =============
    client_group = parser.add_argument_group('客户端配置')
    client_group.add_argument('--num_clients', type=int, default=5,
                              help='客户端数量 (使用 --preset 时自动覆盖)')
    client_group.add_argument('--frozen_ratio', type=float, default=0.4,
                              help='Frozen客户端比例，仅在未指定 --client_profiles 时生效')
    client_group.add_argument('--local_steps', type=int, default=5,
                              help='每轮本地训练步数')
    client_group.add_argument('--heterogeneous_ranks', type=str, default='4,8,12',
                              help='异构客户端的LoRA秩列表 (逗号分隔)')
    client_group.add_argument('--client_device', type=str, default=None,
                              help='客户端使用的设备 (默认与 --device 相同，'
                                   '可单独指定 cpu/cuda 来与服务端设备解耦)')
    client_group.add_argument(
        '--client_profiles', type=str, default=None,
        help=(
            '每个客户端的设备档位，逗号分隔，数量须与 --num_clients 一致。\n'
            '可选档位 (FROZEN档): mobile_cpu, small_gpu_4g\n'
            '可选档位 (ACTIVE档): gpu_6g, gpu_8g, gpu_16g\n'
            '示例: "mobile_cpu,gpu_6g,gpu_8g,gpu_16g"\n'
            '档位由 DeviceClassifier 自动决定 FROZEN/ACTIVE 模式，'
            '无需手动设置 --frozen_ratio。'
        )
    )
    client_group.add_argument(
        '--preset', type=str, default=None,
        choices=['1f3a', '2f2a_3080', '1f3a_a100'],
        help=(
            '快捷实验预设，自动配置 num_clients / client_profiles / heterogeneous_ranks / batch_size / seq_len:\n'
            '  1f3a:       1 FROZEN(mobile_cpu) + 3 ACTIVE(gpu_6g/gpu_8g/gpu_16g)，LoRA秩4/8/12/12\n'
            '  2f2a_3080:  2 FROZEN(mobile_cpu) + 2 ACTIVE(gpu_6g/gpu_6g)，LoRA秩4/4/8/8，适合RTX 3080 10GB\n'
            '  1f3a_a100:  1 FROZEN(mobile_cpu) + 3 ACTIVE(gpu_6g/gpu_8g/a100_40g)，LoRA秩4/8/12/16，适合A100 40GB'
        )
    )

    # ============= 训练配置 =============
    train_group = parser.add_argument_group('训练配置')
    train_group.add_argument('--num_rounds', type=int, default=100,
                             help='训练轮数')
    train_group.add_argument('--batch_size', type=int, default=4,
                             help='批次大小')
    train_group.add_argument('--seq_len', type=int, default=128,
                             help='序列长度')
    train_group.add_argument('--learning_rate', type=float, default=5e-5,
                             help='学习率')
    train_group.add_argument('--weight_decay', type=float, default=0.01,
                             help='权重衰减')
    train_group.add_argument('--grad_clip', type=float, default=1.0,
                             help='梯度裁剪阈值')

    # ============= 运行配置 =============
    run_group = parser.add_argument_group('运行配置')
    run_group.add_argument('--mode', type=str, default='single_node_test',
                          choices=['single_node_test', 'distributed'],
                          help='运行模式')
    run_group.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                          help='计算设备')
    run_group.add_argument('--experiment_name', type=str, default='elastic_split_exp',
                          help='实验名称')
    run_group.add_argument('--log_interval', type=int, default=1,
                           help='日志打印间隔')
    run_group.add_argument('--save_interval', type=int, default=10,
                           help='模型保存间隔')
    run_group.add_argument('--seed', type=int, default=42,
                          help='随机种子')

    # ============= Beam Search 评估配置 =============
    eval_group = parser.add_argument_group('评估配置')
    eval_group.add_argument('--beam', type=int, default=10,
                           help='Beam size for generation (GPT-2 评估专用)')
    eval_group.add_argument('--no_repeat_ngram_size', type=int, default=4,
                           help='no_repeat_ngram_size for beam search')
    eval_group.add_argument('--length_penalty', type=float, default=1.0,
                           help='Length penalty for beam search')
    eval_group.add_argument('--eval_len', type=int, default=128,
                           help='Maximum generation length for evaluation')

    # ============= 数据配置 =============
    data_group = parser.add_argument_group('数据配置')
    data_group.add_argument('--dataset', type=str, default='e2e_nlg',
                           help='数据集名称 (e2e_nlg/dart/webnlg) 或本地目录/文件路径。'
                                '自动在 examples/data/ 下查找对应的 JSONL/TXT 文件')
    data_group.add_argument('--tokenizer', type=str, default=None,
                           help='Tokenizer模型名称 (默认与model_name相同)')
    # 模型/Tokenizer 统一通过 ModelScope 加载，无需 --use_modelscope 开关

    # ============= 配置文件 =============
    run_group.add_argument('--config', type=str, default=None,
                          help='配置文件路径 (YAML格式)')

    return parser.parse_args()


def load_config_from_file(config_path: str) -> Dict[str, Any]:
    """从YAML文件加载配置"""
    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config from {config_path}")
        return config
    except ImportError:
        logger.warning("PyYAML not installed, ignoring config file")
        return {}
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}")
        return {}


def merge_args_with_config(args, config: Dict) -> argparse.Namespace:
    """将配置文件参数合并到命令行参数"""
    if not config:
        return args

    # 转换配置为argparse格式
    for key, value in config.items():
        key = key.replace('-', '_')
        if not hasattr(args, key):
            setattr(args, key, value)

    return args


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FTDataset(torch.utils.data.Dataset):
    """
    本地文件数据集（参考 gpt2_ft.py 的 FT_Dataset）

    支持两种文件格式:
    - JSONL (推荐): {"context": "text", "completion": "text"}
    - TXT:          context||completion

    运行时使用模型 tokenizer 分词，不依赖 HuggingFace datasets / ModelScope。
    """

    def __init__(self, data_file: str, tokenizer: Any, seq_len: int = 128):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.samples = self._read_file(data_file)
        logger.info(f"Loaded {len(self.samples)} samples from {data_file}")

    _gpt2_tokenizer = None  # class-level cache

    @classmethod
    def _decode_gpt2_ids(cls, token_ids: list) -> str:
        """Decode a list of GPT-2 token IDs back to text using a GPT-2 tokenizer.

        优先级: 1) 本地缓存  2) ModelScope (AI-ModelScope/gpt2)
        """
        if cls._gpt2_tokenizer is None:
            _ckpt_dir = os.path.normpath(
                os.path.join(os.path.dirname(__file__), '..', 'examples', 'pretrained_checkpoints')
            )
            _local_tok_dir = os.path.join(_ckpt_dir, 'gpt2-tokenizer')
            if os.path.isdir(_local_tok_dir):
                from transformers import GPT2Tokenizer
                cls._gpt2_tokenizer = GPT2Tokenizer.from_pretrained(_local_tok_dir)
            else:
                from modelscope import snapshot_download as _ms_dl
                _tok_dir = _ms_dl('AI-ModelScope/gpt2')
                from transformers import GPT2Tokenizer
                cls._gpt2_tokenizer = GPT2Tokenizer.from_pretrained(_tok_dir)
                try:
                    cls._gpt2_tokenizer.save_pretrained(_local_tok_dir)
                except Exception:
                    pass
        return cls._gpt2_tokenizer.decode(token_ids, skip_special_tokens=True)

    def _read_file(self, path: str) -> List[Dict[str, str]]:
        """读取数据文件，返回 [{'context': str, 'completion': str}, ...]"""
        import json as _json
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 尝试 JSONL 格式
                if line.startswith('{'):
                    item = _json.loads(line)
                    ctx = item.get('context', '')
                    cpl = item.get('completion', '')
                # 如果 context/completion 是 token id 列表（GPT-2 预分词格式），
                # 必须用 GPT-2 tokenizer 解码，因为 token ID 是 GPT-2 词表的索引，
                # 不能用当前模型的 tokenizer（可能是 Qwen/LLaMA）解码。
                # 判断依据：列表中所有元素都是 int 类型 → GPT-2 预分词
                if isinstance(ctx, list) and ctx and isinstance(ctx[0], int):
                    ctx = self._decode_gpt2_ids(ctx)
                if isinstance(cpl, list) and cpl and isinstance(cpl[0], int):
                    cpl = self._decode_gpt2_ids(cpl)
                    samples.append({'context': ctx, 'completion': cpl})
                elif '||' in line:
                    # TXT 格式: context||completion
                    parts = line.split('||', 1)
                    samples.append({'context': parts[0], 'completion': parts[1]})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ctx = sample['context']
        cpl = sample['completion']

        # 添加 prompt prefix 让训练格式与评估格式一致
        # 训练时: "Generate a natural language description for this: {mr}\n{reference}"
        # 评估时: 相同的 prompt + MR -> 生成自然语言
        prompt_prefix = "Generate a natural language description for this: "
        full_text = prompt_prefix + ctx + '\n' + cpl

        encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.seq_len,
            padding='max_length',
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].squeeze(0)           # [seq_len]
        attention_mask = encoded['attention_mask'].squeeze(0)  # [seq_len]

        # labels: 对 completion 部分计算 loss，context/prompt 部分设为 -100
        # 先 tokenize prompt_prefix + context 获取其 token 长度
        prompt_with_ctx = prompt_prefix + ctx
        ctx_len = len(self.tokenizer(prompt_with_ctx, truncation=True, max_length=self.seq_len)['input_ids'])
        labels = input_ids.clone()
        labels[:ctx_len] = -100  # prompt + context 部分不计算 loss
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            # GPT-2 tokenizer: pad_token_id is None → 找 eos_token_id
            pad_id = self.tokenizer.eos_token_id
        if pad_id is not None:
            labels[input_ids == pad_id] = -100  # padding 部分不计算 loss

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


class DatasetLoader:
    """
    数据集加载器

    优先从本地 JSONL/TXT 文件加载（参考 gpt2_ft.py 的 FT_Dataset），
    使用模型 tokenizer 运行时分词，不依赖 HuggingFace datasets / ModelScope。
    """

    # 数据目录搜索路径（相对于 elastic_split/ 目录）
    _DATA_ROOTS = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples', 'data'),
    ]

    # 数据集名称 → 子目录映射
    _DATASET_DIRS = {
        'e2e_nlg': 'e2e',
        'e2e': 'e2e',
        'dart': 'dart',
        'webnlg': 'webnlg_challenge_2017',
        'webnlg_challenge_2017': 'webnlg_challenge_2017',
        'dart': 'dart',
    }

    def __init__(
        self,
        dataset_name: str,
        tokenizer: Any,
        split: str = 'train',
        seq_len: int = 128,
        batch_size: int = 4
    ):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.split = split
        self.seq_len = seq_len
        self.batch_size = batch_size

        self.ft_dataset = None
        self._dataloader = None
        self._load_dataset()

    def _resolve_data_file(self) -> Optional[str]:
        """查找本地数据文件，返回文件路径或 None"""
        # 1. dataset_name 本身是文件路径
        if os.path.isfile(self.dataset_name):
            return self.dataset_name

        # 2. dataset_name 是目录 → 在目录下查找 split 文件
        if os.path.isdir(self.dataset_name):
            for fname in [f'{self.split}_formatted.jsonl', f'{self.split}.jsonl',
                          f'{self.split}.txt']:
                p = os.path.join(self.dataset_name, fname)
                if os.path.isfile(p):
                    return p
            return None

        # 3. dataset_name 是名称 → 在已知数据目录下查找
        sub_dir = self._DATASET_DIRS.get(self.dataset_name.lower(), self.dataset_name)
        for root in self._DATA_ROOTS:
            data_dir = os.path.join(root, sub_dir)
            if os.path.isdir(data_dir):
                for fname in [f'{self.split}_formatted.jsonl', f'{self.split}.jsonl',
                              f'{self.split}.txt']:
                    p = os.path.join(data_dir, fname)
                    if os.path.isfile(p):
                        return p
        return None

    def _load_dataset(self):
        """加载数据集"""
        data_file = self._resolve_data_file()
        if data_file is None:
            raise FileNotFoundError(
                f"Dataset '{self.dataset_name}' not found locally. "
                f"Expected a directory with {self.split}_formatted.jsonl / {self.split}.jsonl / {self.split}.txt, "
                f"or a direct file path."
            )
        try:
            self.ft_dataset = FTDataset(data_file, self.tokenizer, self.seq_len)
            self._dataloader = torch.utils.data.DataLoader(
                self.ft_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True
            )
            self._iter = iter(self._dataloader)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load dataset from '{data_file}': {e}"
            ) from e

    def generate_batch(self) -> Dict:
        """生成一个批次（真实 E2E 数据）"""
        try:
            batch = next(self._iter)
        except StopIteration:
            self._iter = iter(self._dataloader)
            batch = next(self._iter)

        return {
            'input_ids': batch['input_ids'],
            'attention_mask': batch['attention_mask'],
            'labels': batch['labels']
        }


def create_clients(
    num_clients: int,
    model_name: str,
    cut_layer: int,
    heterogeneous_ranks: List[int],
    central_server: Any,
    aggregator: Any,
    default_device: str,
    client_profiles: Optional[List[str]] = None,
    frozen_ratio: float = 0.4,
    learning_rate: float = 2e-4,
    lora_alpha: int = 128,
) -> List[ElasticClient]:
    """
    创建客户端列表，使用 DeviceClassifier 自动判定 FROZEN/ACTIVE 模式。

    模式决策优先级:
      1. client_profiles 指定: 用 classify_from_profile() 决定每个客户端的模式
      2. 未指定 profiles: 回退到 frozen_ratio，前 N 个客户端为 FROZEN，
         其余用 classify_device(default_device) 做硬件检测

    Args:
        num_clients:        客户端数量
        model_name:         模型名称
        cut_layer:          切割层数
        heterogeneous_ranks: 异构 LoRA 秩列表，循环分配给各客户端
        central_server:     CentralServer 实例
        aggregator:         AggregationServer 实例
        default_device:     默认设备 (所有客户端共用，或 profiles 不指定时使用)
        client_profiles:    每个客户端的设备档位名称列表 (长度须等于 num_clients)
        frozen_ratio:       Frozen 比例 (仅在 client_profiles 为 None 时生效)
        learning_rate:      学习率
        lora_alpha:        LoRA alpha参数

    Returns:
        客户端列表
    """
    import random

    classifier = DeviceClassifier()
    clients = []
    num_frozen = 0

    if client_profiles is not None and len(client_profiles) != num_clients:
        raise ValueError(
            f"client_profiles 长度 ({len(client_profiles)}) "
            f"与 num_clients ({num_clients}) 不一致"
        )

    for i in range(num_clients):
        # ---- 设备模式决策 ----
        if client_profiles is not None:
            # 路径1: 按档位名称分类，不依赖真实硬件
            profile = client_profiles[i]
            mode, device_capacity = classifier.classify_from_profile(profile)
            device = default_device  # 单机实验时物理设备仍共用
            logger.info(
                f"  Client {i}: profile={profile} → mode={mode} "
                f"(mem={device_capacity['gpu_memory_gb']:.0f}GB, "
                f"score={device_capacity['compute_score']:.2f})"
            )
        else:
            # 路径2: 回退到 frozen_ratio + 真实硬件检测
            num_frozen_target = int(num_clients * frozen_ratio)
            if i < num_frozen_target:
                mode, device_capacity = 'FROZEN', {}
            else:
                mode, device_capacity = classifier.classify_device(default_device)
            device = default_device

        if mode == 'FROZEN':
            num_frozen += 1

        # ---- LoRA 秩：按客户端索引循环分配 ----
        lora_rank = heterogeneous_ranks[i % len(heterogeneous_ranks)] if heterogeneous_ranks else 8

        # ---- 创建客户端 ----
        client = ElasticClient(
            client_id=i,
            model_name=model_name,
            device=device,
            split_point=cut_layer,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            auto_classify=False,
            central_server=central_server,
            aggregator_server=aggregator,
            learning_rate=learning_rate,
        )
        client.mode = mode
        client.device_capacity = device_capacity

        # 模拟本地数据大小（1000-5000 样本，用于加权聚合）
        client.set_local_data_size(random.randint(1000, 5000))

        clients.append(client)

    logger.info(
        f"Created {num_clients} clients: "
        f"{num_frozen} FROZEN, {num_clients - num_frozen} ACTIVE"
    )
    return clients


# ============================================================================
#  评估 & 检查点
# ============================================================================

def _ngrams(tokens: List[str], n: int) -> List[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _compute_bleu(references_list: List[List[str]], hypotheses: List[str], max_n: int = 4) -> Dict[str, float]:
    """
    Corpus-level BLEU (1-4) 计算，无外部依赖。
    references_list: 每个样本可有多个参考 [[ref1, ref2, ...], ...]
    hypotheses: 每个样本一个生成文本
    """
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_len = 0
    ref_len = 0

    for refs, hyp in zip(references_list, hypotheses):
        hyp_tokens = hyp.lower().split()
        hyp_len += len(hyp_tokens)
        # 选择长度最接近的参考
        ref_tokens_list = [r.lower().split() for r in refs]
        closest_ref = min(ref_tokens_list, key=lambda r: abs(len(r) - len(hyp_tokens)))
        ref_len += len(closest_ref)

        for n in range(1, max_n + 1):
            hyp_ngrams = Counter(_ngrams(hyp_tokens, n))
            # 取所有参考的 n-gram 上界
            max_ref_ngrams: Counter = Counter()
            for rt in ref_tokens_list:
                ref_ngrams = Counter(_ngrams(rt, n))
                for ng, cnt in ref_ngrams.items():
                    max_ref_ngrams[ng] = max(max_ref_ngrams[ng], cnt)
            clipped = {ng: min(cnt, max_ref_ngrams.get(ng, 0)) for ng, cnt in hyp_ngrams.items()}
            clipped_counts[n - 1] += sum(clipped.values())
            total_counts[n - 1] += sum(hyp_ngrams.values())

    # 计算 precision per n
    precisions = []
    for n in range(max_n):
        if total_counts[n] == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped_counts[n] / total_counts[n])

    # brevity penalty
    if hyp_len == 0:
        bp = 0.0
    elif hyp_len >= ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)

    results = {}
    for n in range(1, max_n + 1):
        # geometric mean of precisions 1..n
        log_avg = 0.0
        for k in range(n):
            if precisions[k] == 0:
                log_avg = float('-inf')
                break
            log_avg += math.log(precisions[k]) / n
        bleu_n = bp * math.exp(log_avg) if log_avg != float('-inf') else 0.0
        results[f'BLEU-{n}'] = round(bleu_n * 100, 2)

    return results


def _compute_rouge_l(references_list: List[List[str]], hypotheses: List[str]) -> float:
    """Sentence-level ROUGE-L (F1), averaged over corpus."""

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


def _compute_meteor(references_list: List[List[str]], hypotheses: List[str]) -> float:
    """简化 METEOR: unigram precision/recall 的调和平均 + 碎片惩罚。"""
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
            p = matches / len(hyp_tokens) if hyp_tokens else 0
            r = matches / len(ref_tokens) if ref_tokens else 0
            f_mean = (10 * p * r) / (9 * p + r) if (9 * p + r) > 0 else 0

            # chunk penalty (simplified)
            chunks = 0
            in_chunk = False
            ref_idx = {t: [] for t in ref_set}
            for i, t in enumerate(ref_tokens):
                ref_idx[t].append(i)
            for t in hyp_tokens:
                if t in ref_set and ref_set[t] > 0:
                    if not in_chunk:
                        chunks += 1
                        in_chunk = True
                    ref_set[t] -= 1
                else:
                    in_chunk = False
            penalty = 0.5 * (chunks / matches) ** 3 if matches > 0 else 0
            score = f_mean * (1 - penalty)
            best_score = max(best_score, score)
        scores.append(best_score)
    return round(sum(scores) / len(scores) * 100, 2) if scores else 0.0


def _compute_nist(references_list: List[List[str]], hypotheses: List[str], max_n: int = 5) -> float:
    """
    NIST MT evaluation metric.

    标准 NIST 分数 = sum_n [ sum_over_corpus(info_weighted_clipped) / total_hyp_ngrams_n ] * BP
    参考: NIST Report 2002, Doddington (2002)
    """
    # 收集所有参考中的 n-gram 频率 (用于计算 information weight)
    all_ref_ngram_count: Counter = Counter()
    total_ref_words = 0
    for refs in references_list:
        for ref in refs:
            tokens = ref.lower().split()
            total_ref_words += len(tokens)
            for n in range(1, max_n + 1):
                for ng in _ngrams(tokens, n):
                    all_ref_ngram_count[ng] += 1

    if total_ref_words == 0:
        return 0.0

    def _info(ng):
        if len(ng) == 1:
            return math.log(total_ref_words / max(all_ref_ngram_count[ng], 1), 2)
        sub = ng[:-1]
        return math.log(max(all_ref_ngram_count[sub], 1) / max(all_ref_ngram_count[ng], 1), 2)

    # 每个 n-gram 阶分别计算 precision
    nist_score = 0.0
    hyp_len = 0
    ref_len = 0
    for n in range(1, max_n + 1):
        numerator = 0.0
        denominator = 0
        for refs, hyp in zip(references_list, hypotheses):
            hyp_tokens = hyp.lower().split()
            if n == 1:
                hyp_len += len(hyp_tokens)
                ref_tokens_list = [r.lower().split() for r in refs]
                closest_ref = min(ref_tokens_list, key=lambda r: abs(len(r) - len(hyp_tokens)))
                ref_len += len(closest_ref)
            else:
                ref_tokens_list = [r.lower().split() for r in refs]

            hyp_ngrams = Counter(_ngrams(hyp_tokens, n))
            denominator += sum(hyp_ngrams.values())

            max_ref: Counter = Counter()
            for rt in ref_tokens_list:
                rc = Counter(_ngrams(rt, n))
                for ng, cnt in rc.items():
                    max_ref[ng] = max(max_ref[ng], cnt)
            for ng, cnt in hyp_ngrams.items():
                clipped = min(cnt, max_ref.get(ng, 0))
                if clipped > 0:
                    numerator += clipped * _info(ng)

        if denominator > 0:
            nist_score += numerator / denominator

    # NIST exponential brevity penalty
    L_sys = max(hyp_len, 1)
    L_ref = max(ref_len, 1)
    beta = math.log(2) / (math.log(L_ref) ** 2) if math.log(L_ref) != 0 else 0
    bp = math.exp(beta * min(0, L_sys - L_ref) ** 2)
    return round(nist_score * bp, 4)


def _compute_cider(references_list: List[List[str]], hypotheses: List[str], max_n: int = 4) -> float:
    """简化 CIDEr-D: TF-IDF 加权 n-gram cosine similarity。"""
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
        # document frequency from all references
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

    return round(total_score / max_n * 10, 4)  # CIDEr 惯例乘 10


@torch.no_grad()
def generate_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: List[str],
    device: str = 'cuda',
    max_new_tokens: int = 80,
    batch_size: int = 16,
) -> List[str]:
    """用模型批量生成文本（greedy decoding, left-padding for decoder-only）。"""
    model.eval()
    all_texts = []

    # decoder-only 模型必须使用 left-padding，否则 batch 生成会出错
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = 'left'

    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start:start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors='pt',
            ).to(device)
            input_len = encoded['input_ids'].shape[1]
            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
            for out_ids in outputs:
                gen_ids = out_ids[input_len:]
                text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                all_texts.append(text)
    finally:
        tokenizer.padding_side = orig_padding_side

    return all_texts


# ─────────────────────────────────────────────────────────────────────────────
#  GPT-2 专用评估（ElasticSplit 训练后重建完整模型）
# ─────────────────────────────────────────────────────────────────────────────

def _build_full_gpt2_for_eval(
    central_server: Any,
    aggregator: Any,
    args: Any,
) -> torch.nn.Module:
    """
    重建完整的 GPT2LMModel（含 LoRA），合并 Server LoRA 和 Client LoRA。

    Server LoRA: central_server.model.state_dict() 中 key 格式为
        transformer_Server.h.{i}.attn.c_attn.lora_*
        其中 i 对应全局层索引（0=embed+layer0, ..., 11=layer11）
        但只有 layers cut_layer..11 是训练过的

    Client LoRA: aggregator.global_lora_state 中 key 格式为
        transformer_Client.h.{i}.attn.c_attn.lora_*  (i=0..cut_layer-1)

    目标格式（GPT2LMModel.state_dict）:
        transformer.h.{global_layer}.attn.c_attn.lora_*
    """
    import sys
    src_path = os.path.join(os.path.dirname(__file__), '..', 'examples', 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from splitmodel import GPT2Config
    from model import GPT2LMModel
    from model_loader import load_gpt2_pretrained_weights

    cut_layer = args.cut_layer
    lora_rank = args.lora_rank
    lora_alpha = getattr(args, 'lora_alpha', 32)

    config = GPT2Config(
        vocab_size_or_config_json_file=50257,
        n_positions=1024,
        n_ctx=1024,
        n_embd=768,
        n_layer=12,
        n_head=12,
        lora_attn_dim=lora_rank,
        lora_attn_alpha=lora_alpha,
        lora_dropout=0.0,
    )

    full_model = GPT2LMModel(config)
    full_model.to(args.device)
    full_model.eval()

    # 加载预训练权重
    load_gpt2_pretrained_weights(full_model, args.model_name)

    # ── 1. 合并 Server LoRA (layers cut_layer..11) ──────────────────────────
    server_sd = central_server.model.state_dict()
    server_lora_keys = sorted(
        [k for k in server_sd.keys() if 'lora' in k.lower()]
    )

    merged_lora: Dict[str, torch.Tensor] = {}

    # Server LoRA: transformer_Server.h.{server_i}.attn.c_attn.lora_* → transformer.h.{global_i}.attn.c_attn.lora_*
    for key in server_lora_keys:
        # 例: transformer_Server.h.3.attn.c_attn.lora_A → transformer.h.3.attn.c_attn.lora_A
        # GPT2Model_Server 有全部12层，h.{i} 的 i 直接对应全局层索引
        new_key = key.replace('transformer_Server.', 'transformer.')
        merged_lora[new_key] = server_sd[key]

    # ── 2. 合并 Client LoRA (layers 0..cut_layer-1) ──────────────────────────
    client_lora = aggregator.global_lora_state

    for key, tensor in client_lora.items():
        if 'lora' not in key.lower():
            continue
        # 例: transformer_Client.h.0.attn.c_attn.lora_A → transformer.h.0.attn.c_attn.lora_A
        new_key = key.replace('transformer_Client.', 'transformer.')
        merged_lora[new_key] = tensor.detach().clone()

    # 加载合并后的 LoRA 权重
    if merged_lora:
        missing, unexpected = full_model.load_state_dict(merged_lora, strict=False)
        logger.info(
            f"Loaded {len(merged_lora)} LoRA params into full model "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    full_model.to(args.device)
    full_model.eval()
    return full_model


def _eval_gpt2_split(
    central_server: Any,
    aggregator: Any,
    args: Any,
    test_file: str,
    label: str,
) -> Optional[Dict[str, Any]]:
    """
    GPT-2 专用评估：重建完整模型 + beam search + BLEU/ROUGE。

    使用与 cenlora_sanity_check.py 完全一致的评估管线。
    """
    try:
        import sys
        src_path = os.path.join(os.path.dirname(__file__), '..', 'examples', 'src')
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        from data_utils import FT_Dataset
        from cenlora_sanity_check import (
            beam_search_generate,
            decode_predictions,
            evaluate_metrics,
        )
    except ImportError as e:
        logger.warning(f"Cannot import eval helpers: {e}")
        return None

    # 重建完整模型
    full_model = _build_full_gpt2_for_eval(central_server, aggregator, args)

    # 构建 beam search 专用的 args 对象
    class _BeamArgs:
        beam: int = getattr(args, 'beam', 10)
        no_repeat_ngram_size: int = getattr(args, 'no_repeat_ngram_size', 4)
        length_penalty: float = getattr(args, 'length_penalty', 1.0)
        eval_len: int = getattr(args, 'eval_len', 128)
        device: str = args.device

    beam_args = _BeamArgs()

    # FT_Dataset expects pre-tokenized test.jsonl, not text-format test_formatted.jsonl
    import os as _os
    _test_dir = _os.path.dirname(test_file)
    _pretokenized = _os.path.join(_test_dir, 'test.jsonl')
    if _os.path.isfile(_pretokenized) and test_file.endswith('_formatted.jsonl'):
        test_file = _pretokenized

    # 加载测试集
    try:
        test_data = FT_Dataset(test_file, 4, args.seq_len, beam_args.eval_len)
    except Exception as e:
        logger.warning(f"FT_Dataset failed: {e}, falling back to simple eval")
        return None

    # 使用 DataLoader 包装，确保 batch_size=1 时返回正确维度的 tensor
    # 避免 beam_search_generate 中 _id.size(0) 报错
    from torch.utils.data import DataLoader
    test_loader = DataLoader(
        test_data, batch_size=1,
        shuffle=False, drop_last=False, num_workers=0,
    )

    # Beam search 生成
    predictions = beam_search_generate(full_model, test_loader, beam_args)

    # 解码
    contexts, references_list, hypotheses = decode_predictions(
        predictions, test_file
    )

    # 评估指标
    metrics = evaluate_metrics(references_list, hypotheses)
    metrics['num_samples'] = len(references_list)
    metrics['_samples'] = [
        {'context': c, 'references': r, 'hypothesis': h}
        for c, r, h in zip(contexts, references_list, hypotheses)
    ]

    logger.info(
        f"[{label}] BLEU-4={metrics.get('BLEU-4', 0):.2f} "
        f"ROUGE-L={metrics.get('ROUGE-L', 0):.2f} "
        f"samples={metrics.get('num_samples', 0)}"
    )

    del full_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def evaluate_e2e(
    model: torch.nn.Module,
    tokenizer: Any,
    test_file: str,
    device: str = 'cuda',
    max_samples: int = 0,
    label: str = 'eval',
) -> Dict[str, Any]:
    """
    E2E NLG 评估: 加载 test_formatted.jsonl, 生成文本, 计算各项指标。

    Returns:
        Dict with keys: BLEU-1..4, ROUGE-L, METEOR, NIST, CIDEr, num_samples
    """
    # 加载测试集
    samples = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if max_samples > 0:
        samples = samples[:max_samples]

    # E2E 测试集: 同一 context 可有多个参考
    from collections import OrderedDict
    context_refs: OrderedDict = OrderedDict()
    for s in samples:
        ctx = s['context']
        cpl = s['completion']
        # 处理 GPT-2 预分词 token ID 列表
        if isinstance(ctx, list):
            ctx = FTDataset._decode_gpt2_ids(ctx)
        if isinstance(cpl, list):
            cpl = FTDataset._decode_gpt2_ids(cpl)
        if ctx not in context_refs:
            context_refs[ctx] = []
        context_refs[ctx].append(cpl)

    contexts = list(context_refs.keys())
    references_list = [context_refs[c] for c in contexts]

    logger.info(f"[{label}] Evaluating {len(contexts)} unique prompts "
                f"({sum(len(r) for r in references_list)} references) ...")

    # 生成
    gen_start = time.time()
    # 添加与训练时相同的 prompt prefix
    prompt_prefix = "Generate a natural language description for this: "
    prompts_with_prefix = [prompt_prefix + ctx for ctx in contexts]
    hypotheses = generate_texts(model, tokenizer, prompts_with_prefix, device=device)
    gen_time = time.time() - gen_start
    logger.info(f"[{label}] Generation done in {gen_time:.1f}s")

    # 计算各指标
    metrics = _compute_bleu(references_list, hypotheses)
    metrics['ROUGE-L'] = _compute_rouge_l(references_list, hypotheses)
    metrics['METEOR'] = _compute_meteor(references_list, hypotheses)
    metrics['NIST'] = _compute_nist(references_list, hypotheses)
    metrics['CIDEr'] = _compute_cider(references_list, hypotheses)
    metrics['num_samples'] = len(contexts)

    # 打印
    logger.info(f"[{label}] Metrics: " + " | ".join(f"{k}: {v}" for k, v in metrics.items()))

    # 保存生成样本
    metrics['_samples'] = [
        {'context': c, 'hypothesis': h, 'references': r}
        for c, h, r in zip(contexts[:20], hypotheses[:20], references_list[:20])
    ]
    return metrics


def _print_section(title: str, width: int = 70) -> None:
    """打印分节标题"""
    logger.info("=" * width)
    logger.info(f"  {title}")
    logger.info("=" * width)


def _print_kv(key: str, value: Any, indent: int = 2) -> None:
    """打印键值对，带缩进"""
    logger.info(f"{' ' * indent}{key}: {value}")


def _print_final_summary(
    args: Any,
    stats: Dict[str, Any],
    finetuned_metrics: Optional[Dict[str, Any]],
    baseline_metrics: Optional[Dict[str, Any]],
    exp_dir: str,
) -> None:
    """
    结构化打印最终实验汇总报告。

    分三大板块:
      [1] 基础训练信息       - 实验配置、模型/聚合器/客户端概要
      [2] 训练过程统计       - Central Server 损失曲线、Active 客户端 LoRA 聚合状态
      [3] E2E 数据集评估     - BLEU/ROUGE/METEOR/NIST/CIDEr 与基线对比 (有评估结果时)
    """
    W = 70

    # ── [1] 基础训练信息 ──────────────────────────────────────────────
    _print_section("基础训练信息", W)

    # 实验配置
    _print_kv("模型", args.model_name)
    _print_kv("数据集", args.dataset or "未指定")
    _print_kv("总训练轮次", args.num_rounds)
    _print_kv("聚合间隔", f"每 {args.aggregation_interval} 轮")
    _print_kv("客户端数量", args.num_clients)
    _print_kv("批次大小", args.batch_size)
    _print_kv("学习率", args.learning_rate)

    # 异构配置
    agg_stats = stats.get('aggregator', {})
    if agg_stats.get('enable_heterogeneous'):
        rank_cfg = agg_stats.get('client_rank_config', {})
        if rank_cfg:
            logger.info("  客户端 LoRA Rank 配置:")
            for cid, r in rank_cfg.items():
                logger.info(f"    Client {cid}: rank={r}")
        else:
            _print_kv("LoRA Rank (全局)", agg_stats.get('lora_rank', 'N/A'))
    else:
        _print_kv("LoRA Rank", agg_stats.get('lora_rank', 'N/A'))

    # 模型切分
    cs_stats = stats.get('central_server', {})
    _print_kv("Central Server Cut Layer", cs_stats.get('cut_layer', 'N/A'))
    _print_kv("Central Server Device", cs_stats.get('device', 'N/A'))

    # 聚合器状态
    _print_kv("聚合版本", agg_stats.get('current_version', 0))
    _print_kv("总聚合次数", agg_stats.get('total_aggregations', 0))
    _print_kv("已服务客户端数", agg_stats.get('total_clients_served', 0))
    _print_kv("缓冲区大小", agg_stats.get('buffer_size', 0))
    _print_kv("Frozen 缓冲区大小", stats.get('frozen_buffer_size', 0))

    # ── [2] 训练过程统计 ──────────────────────────────────────────────
    _print_section("训练过程统计", W)

    # Central Server
    cs = cs_stats
    total_req = cs.get('cumulative_requests', cs.get('total_requests', 0))
    last_round_req = cs.get('total_requests', 0)
    avg_loss = cs.get('cumulative_average_loss', cs.get('average_loss', 0.0))
    _print_kv("Central Server 累计总请求数", total_req)
    _print_kv("Central Server 最后一轮请求数", last_round_req)
    _print_kv("Central Server 累计平均损失", f"{avg_loss:.4f}" if avg_loss else "N/A")

    # 损失质量评估
    if avg_loss > 0:
        if avg_loss < 0.5:
            quality = "优秀 (收敛良好)"
        elif avg_loss < 1.5:
            quality = "良好 (正常收敛)"
        elif avg_loss < 3.0:
            quality = "一般 (需观察)"
        else:
            quality = "较差 (可能未收敛)"
        _print_kv("损失质量评估", quality)

    # 聚合状态 (从 aggregator stats 获取)
    global_lora_keys = agg_stats.get('global_lora_keys', [])
    _print_kv("全局 LoRA 参数数量", len(global_lora_keys) if global_lora_keys else "N/A")
    global_lora_by_layer = getattr(args, '_global_lora_by_layer', None) or {}
    _print_kv("Global LoRA by Layer 数量", len(global_lora_by_layer))

    # LoRA 层信息摘要
    if global_lora_by_layer:
        layer_keys = sorted(global_lora_by_layer.keys(),
                            key=lambda x: (x[0], x[1]) if isinstance(x, tuple) else x)
        logger.info("  已聚合 LoRA 层:")
        for k in layer_keys[:10]:
            v = global_lora_by_layer.get(k, {})
            if isinstance(v, dict) and 'lora_A' in v:
                a_shape = tuple(v['lora_A'].shape) if hasattr(v['lora_A'], 'shape') else 'N/A'
                b_shape = (tuple(v['lora_B'].shape) if 'lora_B' in v and hasattr(v['lora_B'], 'shape') else 'N/A')
                logger.info(f"    {k}: A={a_shape}, B={b_shape}")
        if len(layer_keys) > 10:
            logger.info(f"    ... 等共 {len(layer_keys)} 层")

    # ── [3] E2E 数据集评估 (仅当有评估结果时) ─────────────────────────
    if finetuned_metrics is None and baseline_metrics is None:
        logger.info("")
        _print_section("E2E 数据集评估", W)
        logger.info("  (未运行评估，跳过)")
        return

    _print_section("E2E 数据集评估结果", W)
    _num_samples = 0
    if finetuned_metrics is not None:
        _num_samples = finetuned_metrics.get('num_samples', 0)
    elif baseline_metrics is not None:
        _num_samples = baseline_metrics.get('num_samples', 0)
    _print_kv("评估样本数", _num_samples)

    if baseline_metrics is not None:
        _print_section("Baseline (原始模型, 未微调)", W)
        _bm = baseline_metrics
        for key in ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4',
                    'ROUGE-L', 'METEOR', 'NIST', 'CIDEr']:
            val = _bm.get(key, 0)
            _print_kv(key, f"{val:.2f}")

    if finetuned_metrics is not None:
        _print_section("Finetuned (微调后模型)", W)
        _fm = finetuned_metrics
        for key in ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4',
                    'ROUGE-L', 'METEOR', 'NIST', 'CIDEr']:
            val = _fm.get(key, 0)
            _print_kv(key, f"{val:.2f}")

    # 对比表格
    if finetuned_metrics is not None and baseline_metrics is not None:
        _print_section("Baseline vs Finetuned 对比", W)
        logger.info(f"  {'指标':>8s} | {'Baseline':>10s} | {'Finetuned':>10s} | {'变化':>10s} | {'方向':>6s}")
        logger.info(f"  {'-' * 8}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 6}")

        improved = 0
        degraded = 0
        for key in ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4',
                    'ROUGE-L', 'METEOR', 'NIST', 'CIDEr']:
            b_val = baseline_metrics.get(key, 0)
            f_val = finetuned_metrics.get(key, 0)
            diff = f_val - b_val
            arrow = "+" if diff >= 0 else ""
            direction = "↑" if diff > 0 else ("↓" if diff < 0 else "=")
            if diff > 0:
                improved += 1
            elif diff < 0:
                degraded += 1
            logger.info(
                f"  {key:>8s} | {b_val:>10.2f} | {f_val:>10.2f} | "
                f"{arrow}{diff:>9.2f} | {direction:>6s}"
            )

        logger.info("")
        _print_kv("指标提升数", f"{improved}/{len(['BLEU-1','BLEU-2','BLEU-3','BLEU-4','ROUGE-L','METEOR','NIST','CIDEr'])}")
        _print_kv("指标下降数", degraded)

        if improved > degraded:
            verdict = "微调有效 (提升指标多于下降)"
        elif improved == degraded:
            verdict = "微调效果持平"
        else:
            verdict = "微调效果存疑 (下降指标多于提升)"
        _print_kv("总体评估", verdict)

    logger.info("")
    _print_kv("评估结果已保存至", f"{exp_dir}/" if exp_dir else "(无实验目录)")


def save_checkpoint(
    exp_dir: str,
    central_server: Any,
    aggregator: Any,
    clients: List[Any],
    args: Any,
):
    """保存最终检查点: Central Server 模型 + 全局 LoRA + 训练配置。

    每个保存操作独立 try-except 保护，任一步骤失败不影响其他步骤。
    """
    ckpt_dir = os.path.join(exp_dir, 'checkpoint_final')
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Central Server 全模型 state_dict (含 LoRA)
    model_path = os.path.join(ckpt_dir, 'central_server_model.pt')
    if central_server.model is not None:
        try:
            torch.save(central_server.model.state_dict(), model_path)
            logger.info(f"Saved Central Server model to {model_path}")
        except Exception as e:
            logger.error(f"Failed to save Central Server model: {e}")

    # 2. 全局聚合 LoRA state
    global_lora = aggregator.global_lora_state
    lora_path = os.path.join(ckpt_dir, 'global_lora_state.pt')
    if global_lora:
        try:
            torch.save(global_lora, lora_path)
            logger.info(f"Saved global LoRA state ({len(global_lora)} keys) to {lora_path}")
        except Exception as e:
            logger.error(f"Failed to save global LoRA state: {e}")

    # 3. ACTIVE 客户端各自的 LoRA state
    for client in clients:
        if client.mode == 'ACTIVE' and client.model is not None:
            client_path = os.path.join(ckpt_dir, f'client_{client.client_id}_lora.pt')
            try:
                state = {k: v for k, v in client.model.state_dict().items() if 'lora' in k.lower()}
                torch.save(state, client_path)
                logger.info(f"Saved client {client.client_id} LoRA to {client_path}")
            except Exception as e:
                logger.warning(f"Failed to save client {client.client_id} LoRA: {e}")

    # 4. 训练配置 (安全序列化: 过滤不可 JSON 化的字段)
    config_path = os.path.join(ckpt_dir, 'training_config.json')
    # 需要过滤的字段（包含不可序列化对象，如 tensor）
    _skip_keys = {'_global_lora_by_layer'}
    safe_config = {}
    for k, v in vars(args).items():
        if k in _skip_keys:
            continue
        try:
            json.dumps({k: v})
            safe_config[k] = v
        except (TypeError, ValueError):
            # 跳过不可序列化的字段，而非转为字符串
            logger.warning(f"Skipping non-serializable field: {k}")
            continue
    try:
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(safe_config, f, indent=2, default=str)
        logger.info(f"Saved training config to {config_path}")
    except Exception as e:
        logger.error(f"Failed to save training config: {e}")

    # 5. 验证 checkpoint 完整性：列出实际写入的文件
    saved_files = []
    for fname in ['central_server_model.pt', 'global_lora_state.pt', 'training_config.json']:
        fpath = os.path.join(ckpt_dir, fname)
        if os.path.exists(fpath):
            saved_files.append(fname)
    logger.info(f"Checkpoint saved to {ckpt_dir} | Files: {saved_files}")


def run_single_node_test(args, exp_dir: str = ''):
    """
    单机多进程测试模式

    使用多进程模拟多客户端训练
    """
    logger.info("=" * 60)
    logger.info("Starting Single-Node Test Mode")
    logger.info("=" * 60)

    # 设置随机种子
    set_seed(args.seed)

    # --preset 快捷预设：展开为具体参数（用户显式指定时不覆盖）
    # 预设会同时设置 client_profiles、heterogeneous_ranks、batch_size、seq_len
    # 若用户已显式指定这些参数，预设不会覆盖（通过检查 has_changed 标志）
    _user_set = {
        'client_profiles': args.client_profiles is not None,
        'heterogeneous_ranks': args.heterogeneous_ranks not in ('4,8,12', None),
        'batch_size': args.batch_size != 4,
        'seq_len': args.seq_len != 128,
    }

    if args.preset == '1f3a':
        args.num_clients = 4
        if not _user_set['client_profiles']:
            args.client_profiles = 'small_gpu_4g,gpu_6g,gpu_8g,gpu_16g'
        if not _user_set['heterogeneous_ranks']:
            args.heterogeneous_ranks = '4,8,12,12'
        if not _user_set['batch_size']:
            args.batch_size = 4
        if not _user_set['seq_len']:
            args.seq_len = 128
        logger.info(
            "Preset '1f3a': 1 FROZEN (small_gpu_4g) + 3 ACTIVE (gpu_6g/gpu_8g/gpu_16g) | "
            "rank=4/8/12/12, batch=4, seq_len=128"
        )

    elif args.preset == '2f2a_3080':
        # RTX 3080 10GB：留 ~2GB 余量，实际可用 ~8GB
        # Qwen3-0.6B 全参数量 ~1.2GB (FP32)
        # 2 FROZEN: client 只加载 embed + 前3层 (约 0.4GB) + 无梯度状态
        # 2 ACTIVE: client 加载 embed + 前3层 + LoRA (约 0.5GB)
        # Central Server: 全部 28 层 + LoRA (约 0.8GB)
        # Forward activation: batch=2, seq=128 约 2 * 128 * 1024 * 4B * 2(两端) ≈ 2MB（可忽略）
        # 峰值 = FROZEN(0.4GB) * 2 + ACTIVE(0.5GB) * 2 + Server(0.8GB) + activation(2MB) ≈ 3.2GB << 10GB
        args.num_clients = 4
        if not _user_set['client_profiles']:
            args.client_profiles = 'small_gpu_4g,small_gpu_4g,gpu_6g,gpu_6g'
        if not _user_set['heterogeneous_ranks']:
            args.heterogeneous_ranks = '4,4,8,8'
        if not _user_set['batch_size']:
            args.batch_size = 2   # 小 batch 降低峰值显存
        if not _user_set['seq_len']:
            args.seq_len = 128
        logger.info(
            "Preset '2f2a_3080': 2 FROZEN (small_gpu_4g) + 2 ACTIVE (gpu_6g) | "
            "rank=4/4/8/8, batch=2, seq_len=128 — 适合RTX 3080 10GB"
        )

    elif args.preset == '1f3a_a100':
        # A100 40GB：留 ~8GB 余量，实际可用 ~32GB
        # Qwen3-0.6B 全参数量 ~1.2GB (FP32) / ~0.6GB (FP16)
        # 1 FROZEN: embed + 前3层 (~0.4GB)
        # 3 ACTIVE: embed + 前3层 + LoRA 8/12/16 rank (~0.5GB)
        # Central Server: 全部 28 层 + LoRA 8 rank (~0.8GB)
        # 使用 FP16 + batch=8, seq=512: activation ≈ 8 * 512 * 1024 * 2B * 2 ≈ 16GB
        # 峰值 ≈ 3.4GB(models) + 16GB(activation) ≈ 19.4GB << 40GB
        args.num_clients = 4
        if not _user_set['client_profiles']:
            args.client_profiles = 'mobile_cpu,gpu_6g,gpu_8g,a100_40g'
        if not _user_set['heterogeneous_ranks']:
            args.heterogeneous_ranks = '4,8,12,16'
        if not _user_set['batch_size']:
            args.batch_size = 8
        if not _user_set['seq_len']:
            args.seq_len = 512
        logger.info(
            "Preset '1f3a_a100': 1 FROZEN (mobile_cpu) + 3 ACTIVE (gpu_6g/gpu_8g/a100_40g) | "
            "rank=4/8/12/16, batch=8, seq_len=512 — 适合A100 40GB"
        )

    # 解析异构ranks
    heterogeneous_ranks = [int(x) for x in args.heterogeneous_ranks.split(',')]

    # 解析 client_profiles
    client_profiles = (
        [p.strip() for p in args.client_profiles.split(',')]
        if args.client_profiles else None
    )

    # 加载 tokenizer
    tokenizer_name = args.tokenizer or args.model_name
    # ModelScope 要求 namespace/name 格式，短名称需映射
    _ms_tokenizer_map = {
        'gpt2': 'AI-ModelScope/gpt2',
        'gpt2-medium': 'AI-ModelScope/gpt2-medium',
        'gpt2-large': 'AI-ModelScope/gpt2-large',
    }
    _ms_tokenizer_name = _ms_tokenizer_map.get(tokenizer_name, tokenizer_name)
    logger.info(f"Loading tokenizer: {_ms_tokenizer_name}...")
    from modelscope import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(_ms_tokenizer_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Tokenizer loaded, vocab_size: {tokenizer.vocab_size}")

    # 初始化数据集加载器（必须成功，不允许回退到 dummy 数据）
    dataset_loader = None
    if args.dataset:
        logger.info(f"Loading dataset: {args.dataset}...")
        dataset_loader = DatasetLoader(
            dataset_name=args.dataset,
            tokenizer=tokenizer,
            split='train',
            seq_len=args.seq_len,
            batch_size=args.batch_size
        )

    # 1. 启动Central Server (主进程)
    logger.info("Initializing Central Server...")
    central_server = CentralServer(
        model_name=args.model_name,
        cut_layer=args.cut_layer,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        device=args.device,
        learning_rate=args.learning_rate,
    )
    logger.info(f"Central Server: {central_server}")

    # 2. 启动Aggregation Server (主进程)
    logger.info("Initializing Aggregation Server...")
    aggregator = AggregationServer(
        lora_rank=args.lora_rank,
        aggregation_interval=args.aggregation_interval,
        enable_heterogeneous=args.enable_heterogeneous,
        device=args.device
    )
    logger.info(f"Aggregation Server: {aggregator}")

    # 3. 创建ElasticSplitServer封装
    elastic_server = ElasticSplitServer(
        central_server=central_server,
        aggregator_server=aggregator,
        frozen_buffer_size=args.frozen_buffer_size
    )

    # 客户端设备：默认与服务端相同，可通过 --client_device 单独指定
    # 例如: 服务端 cuda，FROZEN 客户端 cpu（节省显存），可传 --client_device cpu
    client_device = args.client_device or args.device

    # 4. 创建客户端列表
    clients = create_clients(
        num_clients=args.num_clients,
        model_name=args.model_name,
        cut_layer=args.cut_layer,
        heterogeneous_ranks=heterogeneous_ranks,
        central_server=central_server,
        aggregator=aggregator,
        default_device=client_device,
        client_profiles=client_profiles,
        frozen_ratio=args.frozen_ratio,
        learning_rate=args.learning_rate,
        lora_alpha=args.lora_alpha,
    )

    # 5. 初始化客户端模型
    logger.info(f"Initializing client models on device: {client_device}...")
    for client in clients:
        try:
            client.init_model()
            logger.info(f"Client {client.client_id} ({client.mode}) initialized on {client.device}")
        except Exception as e:
            logger.error(f"Client {client.client_id} init failed: {e}\n{traceback.format_exc()}")

    # 6. 训练循环
    logger.info("=" * 60)
    logger.info(f"Starting Training: {args.num_rounds} rounds")
    logger.info("=" * 60)

    for round_idx in range(args.num_rounds):
        round_start = time.time()

        # 重置统计信息（仅统计本轮数据）
        central_server.reset_statistics()

        # 收集本轮更新
        round_updates = []

        # 所有客户端执行本地训练
        for client in clients:
            # 获取批次数据（强制使用真实 E2E 数据集）
            if dataset_loader is None:
                raise RuntimeError(
                    f"No dataset provided. Please specify --dataset to load real E2E data."
                )
            batch_data = dataset_loader.generate_batch()

            # 本地训练步骤
            try:
                update = client.local_step(batch_data)
                round_updates.append(update)

                # ACTIVE 客户端：将本地 LoRA 参数（state_dict 格式，非梯度 dict）
                # 上传到 AggregationServer。必须在 local_step 之后调用，
                # 因为此时 optimizer.step() 已执行，LoRA 权重已更新。
                if client.mode == 'ACTIVE' and client.aggregator_server is not None:
                    client.upload_lora_to_aggregator()
            except Exception as e:
                logger.error(f"Client {client.client_id} local_step failed: {e}\n{traceback.format_exc()}")

        # 7. 发送更新到服务器
        for update in round_updates:
            elastic_server.receive_update(update)

        # 8. 定期聚合
        if (round_idx + 1) % args.aggregation_interval == 0:
            elastic_server.aggregate()

            # Active客户端同步最新LoRA
            for client in clients:
                if client.mode == 'ACTIVE':
                    try:
                        client.sync_global_lora()
                    except Exception as e:
                        logger.error(f"Client {client.client_id} sync failed: {e}\n{traceback.format_exc()}")

        # 9. 强制刷新Frozen缓冲区
        elastic_server.flush_frozen_buffer()

        # 打印日志
        round_time = time.time() - round_start
        if (round_idx + 1) % args.log_interval == 0:
            stats = elastic_server.get_statistics()
            central_loss = stats.get('central_server', {}).get('average_loss', 0)

            # 收集 ACTIVE 客户端指标
            active_losses = []
            active_grad_norms = []
            for upd in round_updates:
                if upd.get('type') == 'ACTIVE':
                    if 'loss' in upd and upd['loss'] is not None:
                        active_losses.append(upd['loss'])
                    if 'grad_norm' in upd and upd['grad_norm'] is not None:
                        active_grad_norms.append(upd['grad_norm'])

            parts = [
                f"Round {round_idx + 1}/{args.num_rounds}",
                f"Time: {round_time:.2f}s",
                f"Version: {stats.get('aggregator', {}).get('current_version', 0)}",
                f"Central Loss: {central_loss:.4f}",
            ]
            if active_losses:
                avg_active_loss = sum(active_losses) / len(active_losses)
                parts.append(f"Active Loss: {avg_active_loss:.4f}")
            if active_grad_norms:
                avg_grad_norm = sum(active_grad_norms) / len(active_grad_norms)
                parts.append(f"Grad Norm: {avg_grad_norm:.4f}")

            logger.info(" | ".join(parts))

    # ── 训练结束：确保所有Frozen更新处理完毕 ────────────────────────────
    logger.info("Training completed, flushing remaining updates...")
    elastic_server.flush_frozen_buffer()

    # ── 准备传给汇总函数的额外信息 ─────────────────────────────────────
    if hasattr(aggregator, 'global_lora_by_layer'):
        args._global_lora_by_layer = aggregator.global_lora_by_layer
    else:
        args._global_lora_by_layer = {}

    # ── E2E 评估 (训练后) ───────────────────────────────────────────────
    test_file = None
    if args.dataset:
        _test_resolver = DatasetLoader.__new__(DatasetLoader)
        _test_resolver.dataset_name = args.dataset
        _test_resolver.split = 'test'
        test_file = _test_resolver._resolve_data_file()

    finetuned_metrics: Optional[Dict[str, Any]] = None
    baseline_metrics: Optional[Dict[str, Any]] = None

    if test_file and os.path.isfile(test_file):
        # ── Finetuned 评估 ───────────────────────────────────────────────────
        _print_section("E2E 评估: 微调后模型", 70)
        is_gpt2 = 'gpt2' in args.model_name.lower()

        if is_gpt2:
            # GPT-2: 重建完整模型 + beam search（与 CenLoRA 同口径）
            try:
                finetuned_metrics = _eval_gpt2_split(
                    central_server, aggregator, args, test_file, label='finetuned'
                )
                if finetuned_metrics and exp_dir:
                    result_path = os.path.join(exp_dir, 'eval_finetuned.json')
                    serializable = {k: v for k, v in finetuned_metrics.items() if k != '_samples'}
                    serializable['samples'] = finetuned_metrics.get('_samples', [])
                    with open(result_path, 'w', encoding='utf-8') as f:
                        json.dump(serializable, f, indent=2, ensure_ascii=False)
                    logger.info(f"微调模型评估结果已保存: {result_path}")
            except Exception as e:
                logger.error(f"GPT-2 微调模型评估失败: {e}", exc_info=True)
        else:
            # 非 GPT-2: 使用原有 evaluate_e2e
            try:
                eval_model = getattr(central_server.model, 'base_model', central_server.model)
                finetuned_metrics = evaluate_e2e(
                    eval_model, tokenizer, test_file,
                    device=str(central_server.device), label='finetuned'
                )
                if exp_dir:
                    result_path = os.path.join(exp_dir, 'eval_finetuned.json')
                    serializable = {k: v for k, v in finetuned_metrics.items() if k != '_samples'}
                    serializable['samples'] = finetuned_metrics.get('_samples', [])
                    with open(result_path, 'w', encoding='utf-8') as f:
                        json.dump(serializable, f, indent=2, ensure_ascii=False)
                    logger.info(f"微调模型评估结果已保存: {result_path}")
            except Exception as e:
                logger.error(f"微调模型评估失败: {e}", exc_info=True)

        # ── Baseline 评估 ──────────────────────────────────────────────────
        _print_section("E2E 评估: 原始基线模型", 70)
        try:
            is_gpt2 = 'gpt2' in args.model_name.lower()
            if is_gpt2:
                # GPT-2 baseline: use beam search (same pipeline as finetuned)
                from cenlora_sanity_check import (
                    beam_search_generate as _bsg,
                    decode_predictions as _dp,
                    evaluate_metrics as _em,
                )
                from data_utils import FT_Dataset as _FTD
                from splitmodel import GPT2LMModel_Client, GPT2Config
                from model_loader import load_gpt2_pretrained_weights

                config = GPT2Config(
                    vocab_size_or_config_json_file=50257,
                    n_embd=768, n_layer=12, n_head=12,
                    lora_attn_dim=0, lora_attn_alpha=0, lora_dropout=0.0,
                )
                baseline_model = GPT2LMModel_Client(config, num_layers=12)
                load_gpt2_pretrained_weights(baseline_model, args.model_name)
                baseline_model.to(args.device)
                baseline_model.eval()

                class _BaselineBeamArgs:
                    beam = 10
                    no_repeat_ngram_size = 4
                    length_penalty = 1.0
                    eval_len = 128
                    device = args.device

                # Use pre-tokenized test.jsonl for baseline
                _test_dir = os.path.dirname(test_file)
                _bl_test_file = os.path.join(_test_dir, 'test.jsonl')
                if not os.path.isfile(_bl_test_file):
                    _bl_test_file = test_file

                _bl_data = _FTD(_bl_test_file, 4, args.seq_len, 128)
                from torch.utils.data import DataLoader as _DataLoader
                _bl_loader = _DataLoader(_bl_data, batch_size=1, shuffle=False, drop_last=False, num_workers=0)
                _bl_preds = _bsg(baseline_model, _bl_loader, _BaselineBeamArgs())
                _bl_ctx, _bl_refs, _bl_hyps = _dp(_bl_preds, _bl_test_file)
                baseline_metrics = _em(_bl_refs, _bl_hyps)
                baseline_metrics['num_samples'] = len(_bl_refs)

                del baseline_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # Non-GPT-2: original evaluate_e2e path (greedy)
                from modelscope import AutoModelForCausalLM
                _ms_baseline_name = _ms_tokenizer_map.get(args.model_name, args.model_name)
                baseline_model = AutoModelForCausalLM.from_pretrained(
                    _ms_baseline_name, trust_remote_code=True,
                    torch_dtype=torch.float16
                ).to(args.device)
                baseline_model.eval()
                baseline_metrics = evaluate_e2e(
                    baseline_model, tokenizer, test_file,
                    device=args.device, label='baseline'
                )
                del baseline_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if baseline_metrics and exp_dir:
                result_path = os.path.join(exp_dir, 'eval_baseline.json')
                serializable = {k: v for k, v in baseline_metrics.items() if k != '_samples'}
                serializable['samples'] = baseline_metrics.get('_samples', [])
                with open(result_path, 'w', encoding='utf-8') as f:
                    json.dump(serializable, f, indent=2, ensure_ascii=False)
                logger.info(f"基线模型评估结果已保存: {result_path}")
        except Exception as e:
            logger.error(f"基线模型评估失败: {e}", exc_info=True)

    # ── 保存最终检查点 ─────────────────────────────────────────────────
    if exp_dir:
        _print_section("保存检查点", 70)
        save_checkpoint(exp_dir, central_server, aggregator, clients, args)

    # ── 打印结构化最终汇总 ────────────────────────────────────────────
    stats = elastic_server.get_statistics()
    _print_final_summary(
        args=args,
        stats=stats,
        finetuned_metrics=finetuned_metrics,
        baseline_metrics=baseline_metrics,
        exp_dir=exp_dir,
    )

    return elastic_server, clients


def run_distributed(args):
    """
    分布式模式 (预留接口)

    实际分布式训练需要在多台机器上运行
    """
    logger.info("Distributed mode not yet implemented")
    logger.info("Please use single_node_test mode for now")
    return None, None


class TeeStream:
    """同时写入终端和文件的流包装器"""

    def __init__(self, original_stream, log_file):
        self.original = original_stream
        self.log_file = log_file

    def write(self, text):
        self.original.write(text)
        self.log_file.write(text)
        self.log_file.flush()

    def flush(self):
        self.original.flush()
        self.log_file.flush()

    def fileno(self):
        return self.original.fileno()

    def isatty(self):
        return self.original.isatty()


def setup_experiment_dir(args) -> str:
    """
    创建实验日志目录，返回日志文件路径。

    目录结构:
      elastic_split/exp/{model}_{dataset}_{timestamp}_{arch}/experiment.log

    命名规则:
      - model:     模型名 (斜杠替换为-，如 Qwen/Qwen3-0.6B → Qwen-Qwen3-0.6B)
      - dataset:   数据集名
      - timestamp: 运行时间 YYYYmmdd_HHMMSS
      - arch:      架构配置 cut{N}_r{rank}_{K}clients
    """
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    # 模型名: 替换文件系统不支持的字符
    model_safe = re.sub(r'[/\\:*?"<>|]', '-', args.model_name)
    dataset_safe = re.sub(r'[/\\:*?"<>|]', '-', args.dataset or 'none')
    arch_tag = f"cut{args.cut_layer}_r{args.lora_rank}_{args.num_clients}clients"

    dir_name = f"{model_safe}_{dataset_safe}_{timestamp}_{arch_tag}"
    exp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp', dir_name)
    os.makedirs(exp_dir, exist_ok=True)

    return exp_dir, timestamp


def write_params_header(log_path: str, args, timestamp: str):
    """将运行参数写入日志文件头部"""
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"ElasticSplit Experiment Log\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"  Run Parameters\n")
        f.write(f"{'='*60}\n")
        for arg in sorted(vars(args)):
            f.write(f"  {arg}: {getattr(args, arg)}\n")
        f.write(f"{'='*60}\n\n")


def main():
    """主函数"""
    args = parse_args()

    # 加载配置文件
    if args.config:
        config = load_config_from_file(args.config)
        args = merge_args_with_config(args, config)

    # ---- 实验日志目录 ----
    exp_dir, timestamp = setup_experiment_dir(args)
    log_path = os.path.join(exp_dir, 'experiment.log')

    # 写入参数头
    write_params_header(log_path, args, timestamp)

    # 打开日志文件，将 stdout/stderr 和 logging 同时输出到文件
    log_file = open(log_path, 'a', encoding='utf-8')
    sys.stdout = TeeStream(sys.__stdout__, log_file)
    sys.stderr = TeeStream(sys.__stderr__, log_file)

    # 添加 FileHandler 到 root logger，捕获所有 logging 输出
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    logging.getLogger().addHandler(file_handler)

    try:
        # 打印配置
        logger.info("ElasticSplit Training Configuration:")
        for arg in vars(args):
            logger.info(f"  {arg}: {getattr(args, arg)}")
        logger.info(f"Experiment log: {log_path}")

        # 根据模式运行
        if args.mode == 'single_node_test':
            run_single_node_test(args, exp_dir=exp_dir)
        elif args.mode == 'distributed':
            run_distributed(args)
        else:
            logger.error(f"Unknown mode: {args.mode}")
            sys.exit(1)

        logger.info("ElasticSplit Training Finished Successfully!")
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        raise
    finally:
        # 恢复 stdout/stderr，关闭日志文件
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()
        log_file.close()
        print(f"Experiment log saved to: {log_path}")


if __name__ == '__main__':
    # Note: On Windows, multiprocessing uses 'spawn' by default
    # On Linux/Mac, if needed, can use: mp.set_start_method('fork')
    main()
