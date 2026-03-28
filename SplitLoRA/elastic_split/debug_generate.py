#!/usr/bin/env python3
"""Debug: 检查 generate() 输出的是什么东西"""
import os
import json
import importlib.util

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 加载 data_utils
data_utils_path = os.path.join(_SCRIPT_DIR, '..', 'examples', 'src', 'data_utils.py')
spec = importlib.util.spec_from_file_location('data_utils', data_utils_path)
data_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data_utils)
FT_Dataset = data_utils.FT_Dataset

# 加载模型
os.environ.setdefault('MODELSCOPE_SKIP_CHECK', 'True')
local_model_path = os.path.expanduser('~/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B')
base_model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    torch_dtype=torch.float16,
    device_map='cuda:0',
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(local_model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载 LoRA
ckpt_path = os.path.join(_SCRIPT_DIR, 'exp/Qwen_Qwen3-0.6B_cenlora_20260327_201206/best_model.pt')
model = PeftModel.from_pretrained(base_model, ckpt_path)
model.eval()
print(f"eos_token_id = {tokenizer.eos_token_id}, pad_token_id = {tokenizer.pad_token_id}")

# 读测试数据
test_file = os.path.join(_SCRIPT_DIR, '..', 'examples', 'data', 'e2e', 'test.jsonl')
test_data = FT_Dataset(test_file, 1, 512, 128)

# 取 3 条样本测试
for item in [0, 100, 500]:
    sample = test_data[item]
    query = sample['query'].unsqueeze(0).to('cuda:0')
    input_len = query[0].ne(0).sum().item()
    print(f"\n--- item={item}, input_len={input_len} ---")

    # 解码 query
    ctx_text = tokenizer.decode(query[0][:input_len], skip_special_tokens=True)
    print(f"Context: {ctx_text[:200]}")

    # greedy 生成
    out_greedy = model.generate(
        input_ids=query,
        max_new_tokens=30,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
    )
    gen_tokens = out_greedy.sequences[0, input_len:].tolist()
    clean = [t for t in gen_tokens if t not in (tokenizer.pad_token_id, 0) and t != tokenizer.eos_token_id]
    print(f"Greedy tokens (clean): {clean}")
    print(f"Greedy text: '{tokenizer.decode(clean, skip_special_tokens=True)}'")

    # beam=3 生成
    out_beam = model.generate(
        input_ids=query,
        max_new_tokens=30,
        num_beams=3,
        early_stopping=True,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
    )
    gen_tokens_b = out_beam.sequences[0, input_len:].tolist()
    clean_b = [t for t in gen_tokens_b if t not in (tokenizer.pad_token_id, 0) and t != tokenizer.eos_token_id]
    print(f"Beam tokens (clean): {clean_b}")
    print(f"Beam text: '{tokenizer.decode(clean_b, skip_special_tokens=True)}'")
