#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2024, FDU
# All rights reserved.
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
# 3. Neither the name of the FDU nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#  ------------------------------------------------------------------------------------------
import argparse
import time
import math
import os
import itertools
import warnings
import torch
import random
import copy
import threading
from queue import Queue
from torch.utils.data import DataLoader
import pandas as pd

# 添加 tqdm 进度条
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # 如果没有安装 tqdm，则不使用进度条

from gpu import add_gpu_params, parse_gpu, distributed_opt, distributed_sync, cleanup
from optimizer import (
    create_optimizer_scheduler,
    add_optimizer_params,
    create_adam_optimizer_from_args,
)

from data_utils import FT_Dataset
from splitmodel import GPT2Config, GPT2LMModel_Server, GPT2LMModel_Client
from exp_utils import create_exp_dir

import loralib as lora

torch.set_printoptions(threshold=100000)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser(description="PyTorch GPT2 ft script")

add_gpu_params(parser)
add_optimizer_params(parser)

parser.add_argument(
    "--train_data0", required=True, help="location of training data corpus"
)

parser.add_argument(
    "--train_data1", required=True, help="location of training data corpus"
)

parser.add_argument(
    "--train_data2", required=True, help="location of training data corpus"
)

parser.add_argument(
    "--valid_data", required=True, help="location of validation data corpus"
)

parser.add_argument(
    "--train_batch_size", type=int, default=8, help="training batch size"
)

parser.add_argument(
    "--valid_batch_size", type=int, default=4, help="validation batch size"
)

parser.add_argument(
    "--grad_acc", type=int, default=1, help="gradient accumulation steps"
)

parser.add_argument("--clip", type=float, default=0.0, help="gradient clip")

parser.add_argument(
    "--seq_len", type=int, default=512, help="number of tokens to predict."
)

parser.add_argument(
    "--model_card",
    default="gpt2.md",
    choices=["gpt2.sm", "gpt2.md", "gpt2.lg"],
    help="model names",
)

parser.add_argument(
    "--init_checkpoint", default=None, help="pretrained checkpoint path"
)

parser.add_argument("--fp16", action="store_true", help="train model with fp16")

parser.add_argument("--log_interval", type=int, default=100, help="log interval")

parser.add_argument("--eval_interval", type=int, default=2000, help="eval interval")

parser.add_argument("--save_interval", type=int, default=500, help="save interval")

parser.add_argument(
    "--work_dir",
    type=str,
    default=os.getenv("PT_OUTPUT_DIR", "gpt2_model"),
    help="working folder.",
)

parser.add_argument("--lora_dim", type=int, default=0, help="lora attn dimension")

parser.add_argument("--lora_alpha", type=int, default=128, help="lora attn alpha")

parser.add_argument(
    "--obj",
    default="clm",
    choices=["jlm", "clm"],
    help="language model training objective",
)

parser.add_argument(
    "--lora_dropout",
    default=0.0,
    type=float,
    help="dropout probability for lora layers",
)

parser.add_argument("--label_smooth", default=0.0, type=float, help="label smoothing")

parser.add_argument("--roll_interval", type=int, default=-1, help="rolling interval")

parser.add_argument(
    "--roll_lr", type=float, default=0.00001, help="rolling learning rate"
)

parser.add_argument("--roll_step", type=int, default=100, help="rolling step")

parser.add_argument(
    "--eval_epoch", type=int, default=1, help="eval per number of epochs"
)

parser.add_argument(
    "--train_mode",
    type=str,
    default="splitlora",
    choices=["splitlora", "splitfrozen"],
    help="Training mode: splitlora (original) or splitfrozen (frozen client)"
)

# SplitFrozen 扩展功能参数
parser.add_argument(
    "--cut_layer",
    type=int,
    default=3,
    help="Server cut layer index (default: 3)"
)

parser.add_argument(
    "--client_layers",
    type=str,
    default="3,3,3",
    help="Comma-separated list of client layer counts for each client (e.g., '1,2,3')"
)

parser.add_argument(
    "--num_clients",
    type=int,
    default=3,
    help="Number of clients for federated learning (default: 3)"
)

parser.add_argument(
    "--enable_activation_shuffle",
    action="store_true",
    help="Enable activation shuffling to handle Non-IID data"
)

parser.add_argument(
    "--enable_pipeline",
    action="store_true",
    help="Enable three-stage pipeline parallelism"
)

# influence model, calculate the influence score between two samples.
def print_args(args):
    if args.rank == 0:
        print("=" * 100)
        for k, v in args.__dict__.items():
            print(f"        - {k} : {v}")
        print("=" * 100)


def save_checkpoint(w_glob_client, model_server, args, train_step, num_clients):
    if args.rank != 0:
        return

    model_state_dict = {}

    # rename the key in client model
    for key, value in w_glob_client.items():
        new_key = ""
        if key.startswith("transformer_Client"):
            new_key = key.replace("transformer_Client", "module.transformer")
            model_state_dict[new_key] = value
        else:
            model_state_dict[key] = value

    # rename the key in server model
    for key, value in model_server.state_dict().items():
        new_key = ""
        # print(key)
        if key.startswith("module.transformer_Server"):
            new_key = key.replace("module.transformer_Server", "module.transformer")
        else:
            print(key)
            model_state_dict[key] = value

        if new_key.startswith("module.transformer.h."):
            parts = key.split(".")
            layer_idx = int(parts[3])
            new_key = ".".join(["module.transformer.h", str(layer_idx + 3)] + parts[4:])
            model_state_dict[new_key] = value
        else:
            model_state_dict[new_key] = value
    if args.model_card == "gpt2.md":
        model_path = os.path.join(
            "./trained_models/GPT2_M/e2e",
            f"model_sfl.{train_step}_r={args.lora_dim}_num={num_clients}_block=3_seed={args.random_seed}.pt",
        )
    if args.model_card == "gpt2.sm":
        model_path = os.path.join(
            "./trained_models/GPT2_S/e2e",
            f"model_sfl.{train_step}_r={args.lora_dim}_num={num_clients}_block=3_seed={args.random_seed}.pt",
        )
    print("saving checkpoint", model_path)
    torch.save({"model_state_dict": model_state_dict}, model_path)


def fed_avg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg


class AverageMeter(object):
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

# Added by lwc, 原SplitLora方法
def optimizer_step(
    _loss,
    optimizer_server,
    model_server,
    optimizer_client,
    _schedule,
    client_hidden_states,
    hidden_states,
    args,
    is_update=True,
):
    # 统一优化器步骤，根据 train_mode 区分行为
    if args.fp16:
        with amp.scale_loss(_loss, optimizer_server) as _scaled_loss:
            _scaled_loss.backward()
    else:
        _loss.backward()

    # 获取客户端激活的梯度
    # 检查客户端隐藏状态的梯度（仅在 splitlora 模式下需要）
    dfx_client = None
    if args.train_mode == "splitlora":
        # 安全地检查梯度是否存在
        if hidden_states.grad is not None and hidden_states.grad is hidden_states.grad:
            dfx_client = hidden_states.grad.clone().detach()

    if is_update and args.clip > 0:
        if args.fp16:
            torch.nn.utils.clip_grad_norm_(
                amp.master_params(optimizer_server), args.clip
            )
        else:
            torch.nn.utils.clip_grad_norm_(model_server.parameters(), args.clip)
    
    optimizer_server.step()
    optimizer_server.zero_grad()

    if _schedule is not None:
        _schedule.step()

    # 根据 train_mode 决定是否执行客户端反向传播
    if args.train_mode == "splitlora" and optimizer_client is not None:
        # SplitLoRA 模式：执行客户端反向传播
        hidden_states.backward(dfx_client)
        optimizer_client.step()
        optimizer_client.zero_grad()
    # SplitFrozen 模式：不执行客户端反向传播

# Add By lwc, 2026-02-03, for SplitFrozen training
def freeze_client_model(client_model):
    for param in client_model.parameters():
        param.requires_grad = False;
    return client_model


# =============================================================================
# SplitFrozen 三阶段流水线并行 (Three-Stage Pipeline Parallelism)
# =============================================================================
class SplitFrozenPipeline:
    """
    三阶段流水线: 
    - Stage 1: 设备端前向传播 (并行)
    - Stage 2: 激活传输 (与 Stage 1 重叠)
    - Stage 3: 服务器训练 (与 Stage 2 重叠)
    """
    
    def __init__(self, max_queue_size: int = 10):
        self.forward_queue = Queue(maxsize=max_queue_size)  # 客户端前向结果
        self.transmit_queue = Queue(maxsize=max_queue_size)  # 传输队列
        self.train_queue = Queue(maxsize=max_queue_size)  # 训练队列
        self.stop_event = threading.Event()
        
        # 统计信息
        self.stage1_time = 0.0
        self.stage2_time = 0.0
        self.stage3_time = 0.0
    
    def device_forward_stage(self, client_model, input_data, client_idx: int):
        """
        Stage 1: 客户端设备前向传播
        """
        start_time = time.time()
        
        hidden_states, presents, w_client = client_model(input_data)
        client_layer_count = client_model.num_layers
        
        result = {
            'client_idx': client_idx,
            'hidden_states': hidden_states,
            'presents': presents,
            'w_client': w_client,
            'client_layer_count': client_layer_count,
        }
        
        self.stage1_time += time.time() - start_time
        return result
    
    def transmission_stage(self, forward_result, compression_fn=None):
        """
        Stage 2: 模拟网络传输 (可包含压缩)
        """
        start_time = time.time()
        
        # 应用压缩（如果有）
        if compression_fn is not None:
            forward_result['hidden_states'] = compression_fn(forward_result['hidden_states'])
        
        # 模拟传输延迟（基于激活大小，假设 100MB/s）
        activation_size = forward_result['hidden_states'].element_size() * \
                         forward_result['hidden_states'].nelement()
        time.sleep(activation_size / (100 * 1024 * 1024))
        
        self.stage2_time += time.time() - start_time
        return forward_result
    
    def server_training_stage(self, server_model, transmit_result, target, mask, args):
        """
        Stage 3: 服务器训练
        """
        start_time = time.time()
        
        hidden_states = transmit_result['hidden_states']
        client_layer_count = transmit_result['client_layer_count']
        presents = transmit_result['presents']
        
        # 激活混洗（如果启用）
        if args.enable_activation_shuffle:
            batch_size = hidden_states.size(0)
            if batch_size > 1:
                perm = torch.randperm(batch_size)
                hidden_states = hidden_states[perm]
                if target is not None:
                    target = target[perm]
        
        # Additional Forward
        client_hidden_states = hidden_states.clone().detach().requires_grad_(True)
        hidden_states.requires_grad_(True)
        
        # 服务器前向传播
        input_shape = (hidden_states.size(0), hidden_states.size(1))
        _, lm_loss = server_model(
            input_shape,
            client_hidden_states,
            presents,
            lm_labels=target,
            lm_mask=mask,
            label_smooth=args.label_smooth,
            client_layer_count=client_layer_count,
        )
        
        lm_loss = lm_loss.mean()
        
        # 反向传播
        if args.fp16:
            with amp.scale_loss(lm_loss, optimizer_server) as scaled_loss:
                scaled_loss.backward()
        else:
            lm_loss.backward()
        
        self.stage3_time += time.time() - start_time
        return lm_loss
    
    def run_pipeline_step(self, client_model, server_model, input_data, 
                         target, mask, optimizer_server, args):
        """
        运行单步流水线（简化版本，串行执行但计时）
        """
        # Stage 1: 客户端前向
        forward_result = self.device_forward_stage(client_model, input_data, 0)
        
        # Stage 2: 传输（这里简化为直接传递）
        transmit_result = forward_result
        
        # Stage 3: 服务器训练
        loss = self.server_training_stage(server_model, transmit_result, target, mask, args)
        
        return loss


def create_pipeline_scheduler(args):
    """
    创建流水线调度器（如果启用）
    """
    if args.enable_pipeline:
        return SplitFrozenPipeline()
    return None

def evaluate(model_client, model_server, valid_loader,args):
    model_client.eval()
    model_server.eval()
    device = torch.device("cuda")
    model_server = model_server.to(device)

    avg_lm_loss = AverageMeter()

    with torch.no_grad():
        for idx, data in enumerate(valid_loader):
            data = {key: value.to(device) for key, value in data.items()}

            _input = data["input"]
            _target = data["target"]
            _msk = data["mask"]

            hidden_states, presents, _ = model_client(_input)

            _, _loss = model_server(
                _input.shape, hidden_states, presents, lm_labels=_target, lm_mask=_msk
            )
            loss = _loss.mean()

            avg_lm_loss.update(loss.item())

            if idx % 100 == 0:
                print("eval samples:", idx, "loss:", loss.float())

        print("average loss", avg_lm_loss.avg)
    return avg_lm_loss.avg, math.exp(avg_lm_loss.avg)


def train_validate(
    model_client,
    model_server,
    client_models,
    optimizers,
    optimizer_server,
    scheduler_server,
    train_loader_list,
    valid_loader,
    args,
    num_clients,
    train_step=0,
    epoch=0,
):
    """
    Function to train and validate federated learning models.

    Args:
        model_Client (torch.nn.Module): Client-side GPT-2 model.
        model_Server (torch.nn.Module): Server-side GPT-2 model.
        client_models (list): List of client GPT-2 models.
        optimizers (list): Optimizers for client models.
        optimizer_Server (torch.optim.Optimizer): Optimizer for server model.
        scheduler_Server (torch.optim.lr_scheduler): Learning rate scheduler for server optimizer.
        train_loader_list (list): List of train loaders for clients.
        valid_loader (torch.utils.data.DataLoader): Validation loader.
        args (argparse.Namespace): Command-line arguments.
        num_clients (int): Number of clients.
        train_step (int, optional): Current training step. Default is 0.
        epoch (int, optional): Current epoch. Default is 0.

    Returns:
        Train step
    """
    model_client.train()
    model_server.train()
    # Meter to average language model loss
    avg_lm_loss = AverageMeter()
    print("start to train the model................", epoch)
    
    # 日志: 打印训练配置信息
    if args.rank == 0:
        print("=" * 80)
        print(f"[Train Config] Mode: {args.train_mode}, Epoch: {epoch}")
        print(f"[Train Config] Clients: {args.num_clients}, Client Layers: {args.client_layers_list}")
        print(f"[Train Config] Cut Layer: {args.cut_layer}, Activation Shuffle: {args.enable_activation_shuffle}")
    
    log_start_time = time.time()

    # Meter to average language model loss
    best_val_ppl = None

    device = torch.device("cuda")

    # # by lwc, RandomSampler 不支持 set_epoch，单 GPU 模式下跳过
    # train_loader0.sampler.set_epoch(epoch) 

    # Initialize global client model
    net_glob_client = GPT2LMModel_Client(config)
    net_glob_client = net_glob_client.to(device)
    # Load weights to global client model
    net_glob_client.load_weight(state_dict)
    if args.lora_dim > 0:
        lora.mark_only_lora_as_trainable(net_glob_client)
    net_glob_client.train()
    w_glob_client = net_glob_client.state_dict()

    # aggregate every 100 train_step
    aggregate_step = 100

    # Initialize pipeline for three-stage parallelism (if enabled)
    pipeline = None
    if args.enable_pipeline and args.train_mode == "splitfrozen":
        pipeline = create_pipeline_scheduler(args)
        print(f"[SplitFrozen] Three-stage pipeline enabled")

    # Activation Shuffling buffers
    if args.enable_activation_shuffle:
        activation_buffer = []  # Store (hidden_states, layer_count, client_idx) for shuffling
        labels_buffer = []

    w_locals_client = []

    # 计算总批次数（取所有客户端数据加载器中最小的批次数量）
    total_batches = min([len(loader) for loader in train_loader_list[:args.num_clients]])
    
    # 打印训练配置信息
    if args.rank == 0:
        print(f"[Train Config] Total batches per epoch: {total_batches}")
        print("=" * 80)
    
    # 进度条描述信息
    progress_desc = f"Train [Mode: {args.train_mode}]"
    if tqdm is not None:
        progress_bar = tqdm(
            total=total_batches * args.num_clients,  # 总迭代次数 = 批次数 × 客户端数
            desc=progress_desc,
            unit="step",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )
    
    # get train data from different client train dataset (动态支持任意客户端数量)
    # 使用 train_loader_list[:num_clients] 来支持动态客户端数量
    for idx, data in enumerate(zip(*train_loader_list[:args.num_clients])):
        # The client interacts with the server in turn
        for i in range(args.num_clients):
            # 更新进度条 - 显示当前客户端信息
            if tqdm is not None:
                client_phase = "Forward" if args.train_mode == "splitfrozen" else "Forward+Backward"
                progress_bar.set_postfix({
                    "Client": f"{i+1}/{args.num_clients}",
                    "Phase": client_phase,
                    "Epoch": epoch
                })
            else:
                # 非 tqdm 模式下的简单打印
                if args.rank == 0 and idx % 50 == 0:
                    print(f"[Epoch {epoch}] Batch {idx+1}/{total_batches}, Client {i+1}/{args.num_clients}")
            client_data = {key: value.to(device) for key, value in data[i].items()}

            _input = client_data["input"]
            _target = client_data["target"]
            _msk = client_data["mask"]

            client_models[i].train()

            _input = _input.to(device)

            # 日志: 客户端前向传播开始（每3个batch显示一次，避免输出过于冗长）
            if args.rank == 0 and idx % 3 == 0:
                print(f"[Epoch {epoch}] Client {i+1}/{args.num_clients}: Starting forward pass (layers={client_models[i].num_layers})")

            hidden_states, presents, w_client = client_models[i](_input)
            
            # 日志: 客户端前向传播完成
            if args.rank == 0 and idx % 3 == 0:
                print(f"[Epoch {epoch}] Client {i+1}/{args.num_clients}: Forward complete, hidden_states shape={hidden_states.shape}")
            train_step += 1
            
            # 获取客户端层数（用于 Additional Forward）
            client_layer_count = client_models[i].num_layers

            # SplitFrozen 模式下客户端不更新，不需要聚合客户端权重
            if args.train_mode == "splitlora":
                if (train_step + num_clients) % aggregate_step <= num_clients:
                    w_locals_client.append(copy.deepcopy(w_client))

            client_hidden_states = hidden_states.clone().detach().requires_grad_(True)
            
            # Activation Shuffling: 收集所有设备的激活，聚合后打乱（处理 Non-IID 数据）
            # 论文描述: "Activations from all devices are aggregated and shuffled at the edge server"
            if args.enable_activation_shuffle and args.train_mode == "splitfrozen":
                # 存储当前客户端的激活用于后续聚合
                activation_buffer.append(client_hidden_states)
                if _target is not None:
                    labels_buffer.append(_target)
                
                # 如果收集完所有客户端的激活，进行聚合和打乱
                if len(activation_buffer) == args.num_clients:
                    # 沿着 batch 维度 concat: [batch_size*num_clients, seq_len, hidden_dim]
                    all_hidden = torch.cat(activation_buffer, dim=0)
                    all_labels = torch.cat(labels_buffer, dim=0) if labels_buffer[0] is not None else None
                    
                    # 打乱
                    batch_size_total = all_hidden.size(0)
                    if batch_size_total > 1:
                        perm = torch.randperm(batch_size_total)
                        all_hidden = all_hidden[perm]
                        if all_labels is not None:
                            all_labels = all_labels[perm]
                    
                    # 重新分割回各个客户端
                    hidden_states_list = torch.split(all_hidden, client_hidden_states.size(0), dim=0)
                    client_hidden_states = hidden_states_list[i]  # 使用当前客户端的索引
                    
                    if all_labels is not None:
                        labels_list = torch.split(all_labels, _target.size(0), dim=0)
                        _target = labels_list[i]
                    
                    # 清空 buffer，准备下一轮
                    activation_buffer = []
                    labels_buffer = []
            
            # 确保 hidden_states 有梯度（SplitFrozen 模式需要）
            hidden_states.requires_grad_(True)

            # 日志: 服务器接收客户端激活，开始前向传播
            if args.rank == 0 and idx % 3 == 0:
                print(f"[Epoch {epoch}] Server: Receiving Client {i+1} hidden_states, shape={client_hidden_states.shape}, client_layers={client_layer_count}")

            _, _lm_loss = model_server(
                _input.shape,
                client_hidden_states,
                presents,
                lm_labels=_target,
                lm_mask=_msk,
                label_smooth=args.label_smooth,
                client_layer_count=client_layer_count,  # 启用 Additional Forward
            )

            _lm_loss = _lm_loss.mean()

            is_update = train_step % args.grad_acc == 0
            avg_lm_loss.update(_lm_loss.item())

            # 根据 train_mode 选择传入哪个优化器
            optimizer_i = optimizers[i] if args.train_mode == "splitlora" else None

            # 统一调用 optimizer_step，内部会根据 train_mode 区分行为
            optimizer_step(
                _lm_loss / args.grad_acc,
                optimizer_server,
                model_server,
                optimizer_i,
                scheduler_server,
                client_hidden_states,
                hidden_states,
                args,
                is_update=is_update,
            )
            
                # 日志: 服务器后向传播和 LoRA 更新完成
            lr_now = optimizer_server.param_groups[0]["lr"]
            log_msg = f"[Epoch {epoch}] Server: Backward & LoRA update complete, loss={_lm_loss.item():.4f}, lr={lr_now:.6f}"
            if args.rank == 0:
                print(log_msg)
                # 实时保存每个 batch 的 loss 到日志文件
                if hasattr(args, 'log_file') and args.log_file:
                    # 格式: epoch,step(client_idx),lr,loss,client_layers
                    args.log_file.write(f"{epoch},{train_step}_{i+1},{lr_now},{_lm_loss.item():.4f},{client_layer_count}\n")
                    args.log_file.flush()
            
            # 日志: 当前批次所有客户端处理完成
            if args.rank == 0 and i == args.num_clients - 1:
                print(f"[Epoch {epoch}] ===== Batch {idx+1}/{total_batches} completed, avg_loss so far: {avg_lm_loss.avg:.4f} =====")

            # aggregate  client LoRA model every 100 train_step
            # SplitFrozen 模式下客户端不更新 LoRA，不需要聚合
            if train_step % aggregate_step == 0 and args.train_mode == "splitlora":
                temp_dict = {}
                w_locals_client_lora = []  # only aggregate lora-values

                for w_client in w_locals_client:
                    for key, value in w_client.items():
                        if key.endswith("lora_A"):
                            temp_dict[key] = value
                        if key.endswith("lora_B"):
                            temp_dict[key] = value
                    w_locals_client_lora.append(copy.deepcopy(temp_dict))

                if len(w_locals_client_lora) > 0:
                    w_glob_client_lora = fed_avg(w_locals_client_lora)

                    w_glob_client_lora_new = {}

                    for key, value in w_glob_client_lora.items():
                        new_key = "transformer_Client." + key
                        w_glob_client_lora_new[new_key] = value

                    for key, value in w_glob_client.items():
                        if key.endswith("lora_A"):
                            w_glob_client[key] = w_glob_client_lora_new[key]
                        if key.endswith("lora_B"):
                            w_glob_client[key] = w_glob_client_lora_new[key]

                    net_glob_client.load_state_dict(w_glob_client)
                    for client_model in client_models:
                        client_model.load_state_dict(w_glob_client)

                w_locals_client = []

            # 更新进度条
            if tqdm is not None:
                progress_bar.update(1)
        
        # 外层循环结束（每个 batch 结束后）
        # 非 tqdm 模式下打印进度
        if tqdm is None and args.rank == 0 and (idx + 1) % 10 == 0:
            print(f"[Epoch {epoch}] Processed {idx + 1}/{total_batches} batches")

    # 关闭进度条
    if tqdm is not None:
        progress_bar.close()

    # Output the training process data
    if train_step % args.log_interval == 0:
        elapsed = time.time() - log_start_time
        lr = optimizer_server.param_groups[0]["lr"]
        log_str = (
            f"| epoch {epoch:3d} step {train_step:>8d} | {idx*3 + 1:>6d} batches | "
            f"lr {lr:.3g} | ms/batch {elapsed * 1000 / args.log_interval:5.2f} | "
            f"loss {avg_lm_loss.val:5.2f} | avg loss {avg_lm_loss.avg:5.2f} | "
            f"ppl {math.exp(avg_lm_loss.avg):5.2f}"
        )

        log_list.append(log_str)

        if args.rank == 0:
            print(log_str)
            # 写入日志文件
            if hasattr(args, 'log_file') and args.log_file:
                args.log_file.write(f"{epoch},{train_step},{lr},{avg_lm_loss.val},{avg_lm_loss.avg},{math.exp(avg_lm_loss.avg)}\n")
                args.log_file.flush()
        log_start_time = time.time()
        avg_lm_loss.reset()

    # save checkpoint at each save_interval
    if train_step % args.save_interval == 0:
        save_checkpoint(
            w_glob_client, model_server, args, train_step, num_clients
        )
    distributed_sync(args)

    if train_step % args.eval_interval == 0:
        eval_start_time = time.time()

        valid_loss, valid_ppl = evaluate(
            net_glob_client, model_server, valid_loader, args
        )
        if best_val_ppl is None or valid_ppl < best_val_ppl:
            best_val_ppl = valid_ppl

        log_str = (
            f"| Eval {train_step // args.eval_interval:3d} at step {train_step:>8d} | "
            f"time: {time.time() - eval_start_time:5.2f}s | valid loss {valid_loss:5.2f} | "
            f"valid ppl {valid_ppl:5.2f} | best ppl {best_val_ppl:5.2f} "
        )
        log_list.append(log_str)

        if args.rank == 0:
            print("-" * 100)
            print(log_str)
            print("-" * 100)

        net_glob_client.train()
        model_server.train()
        distributed_sync(args)

    # Save training process
    if train_step == args.max_step:
        df = pd.DataFrame(log_list, columns=["Log"])
        df.to_excel(
            f"{args.model_card} rank={args.lora_dim} num={num_clients} block=3 seed={args.random_seed}.xlsx",
            sheet_name="Sheet1",
            index=False,
        )
        # 关闭进度条
        if tqdm is not None:
            progress_bar.close()
        return train_step

    # Save the final checkpoint
    if train_step == args.max_step:
        save_checkpoint(w_glob_client, model_server, args, train_step, num_clients)
    distributed_sync(args)
    return train_step


if __name__ == "__main__":
    args = parser.parse_args()
    
    # 解析 client_layers 参数
    args.client_layers_list = [int(x.strip()) for x in args.client_layers.split(',')]
    
    parse_gpu(args)
    print_args(args)

    if args.fp16:
        try:
            from apex import amp
        except Exception:
            warnings.warn("Could not import amp, apex may not be installed")

    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)

    if args.rank == 0:
        args.logging = create_exp_dir(args.work_dir)
        
        # 创建带时间戳的训练日志文件
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_file_name = f"train_log_{timestamp}.txt"
        log_file_path = os.path.join(args.work_dir, log_file_name)
        args.log_file = open(log_file_path, 'w', encoding='utf-8')
        
        # 写入训练配置信息
        args.log_file.write(f"=" * 80 + "\n")
        args.log_file.write(f"Training Log - {timestamp}\n")
        args.log_file.write(f"=" * 80 + "\n")
        args.log_file.write(f"Train Mode: {args.train_mode}\n")
        args.log_file.write(f"Num Clients: {args.num_clients}\n")
        args.log_file.write(f"Client Layers: {args.client_layers_list}\n")
        args.log_file.write(f"Cut Layer: {args.cut_layer}\n")
        args.log_file.write(f"Activation Shuffle: {args.enable_activation_shuffle}\n")
        args.log_file.write(f"Learning Rate: {args.lr}\n")
        args.log_file.write(f"Max Epoch: {args.max_epoch}\n")
        args.log_file.write(f"=" * 80 + "\n")
        args.log_file.write(f"epoch,step,lr,loss,client_layers\n")
        args.log_file.flush()
        print(f"[Log] Training log saved to: {log_file_path}")

# =============================================================================
# 兼容方案: 动态客户端数量支持
# =============================================================================

def create_train_data_loaders(args, num_clients):
    """
    动态创建训练数据加载器列表
    
    Args:
        args: 命令行参数
        num_clients: 客户端数量
    
    Returns:
        train_data_list: 训练数据列表
        train_loader_list: 训练数据加载器列表
    """
    # 获取训练数据路径列表（兼容旧版本）
    train_data_paths = []
    for i in range(num_clients):
        # 尝试获取 train_data0, train_data1, train_data2 等
        path_attr = f'train_data{i}'
        if hasattr(args, path_attr):
            train_data_paths.append(getattr(args, path_attr))
        else:
            # 如果没有对应属性，使用第一个作为默认值
            train_data_paths.append(args.train_data0)
    
    # 创建训练数据集列表
    train_data_list = []
    for i, data_path in enumerate(train_data_paths):
        train_data = FT_Dataset(
            data_path,
            args.train_batch_size,
            args.seq_len,
            joint_lm=args.obj == "jlm",
        )
        train_data_list.append(train_data)
    
    # 创建 sampler 列表
    train_sampler_list = []
    for train_data in train_data_list:
        if args.platform == 'cpu' or args.platform == 'single':
            sampler = torch.utils.data.RandomSampler(train_data, replacement=False)
        else:
            sampler = torch.utils.data.distributed.DistributedSampler(
                train_data, seed=args.random_seed, shuffle=True
            )
        train_sampler_list.append(sampler)
    
    # 创建 DataLoader 列表
    train_loader_list = []
    for train_data, train_sampler in zip(train_data_list, train_sampler_list):
        loader = DataLoader(
            train_data,
            batch_size=args.train_batch_size,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
            sampler=train_sampler,
        )
        train_loader_list.append(loader)
    
    return train_data_list, train_loader_list


# 原始数据加载代码（保留用于兼容性）
# Create train dataset and valid dataset
train_data0 = FT_Dataset(
    args.train_data0,
    args.train_batch_size,
    args.seq_len,
    joint_lm=args.obj == "jlm",
)

train_data1 = FT_Dataset(
    args.train_data1,
    args.train_batch_size,
    args.seq_len,
    joint_lm=args.obj == "jlm",
)

train_data2 = FT_Dataset(
    args.train_data2,
    args.train_batch_size,
    args.seq_len,
    joint_lm=args.obj == "jlm",
)

# 使用动态加载器（兼容方案：支持任意数量的客户端）
# 创建训练数据列表和加载器列表
train_data_list, train_loader_list = create_train_data_loaders(args, args.num_clients)

# 兼容旧版本：从列表中提取前3个数据加载器（如果有）
train_loader0 = train_loader_list[0] if len(train_loader_list) > 0 else None
train_loader1 = train_loader_list[1] if len(train_loader_list) > 1 else train_loader_list[0]
train_loader2 = train_loader_list[2] if len(train_loader_list) > 2 else train_loader_list[0]

valid_data = FT_Dataset(
    args.valid_data,
    args.valid_batch_size,
    args.seq_len,
)

# 保留旧版 sampler 和 dataloader 创建代码（用于兼容）
# 实际上现在使用 create_train_data_loaders 创建的 loader，旧代码作为备用
valid_sampler = torch.utils.data.SequentialSampler(valid_data)

valid_loader = DataLoader(
    valid_data,
    batch_size=args.valid_batch_size,
    num_workers=0,
    shuffle=False,
    pin_memory=False,
    drop_last=False,
    sampler=valid_sampler,
)

if args.model_card == "gpt2.sm":
    config = GPT2Config(
        n_embd=768,
        n_layer=12,
        n_head=12,
        lora_attn_dim=args.lora_dim,
        lora_attn_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
elif args.model_card == "gpt2.md":
    config = GPT2Config(
        n_embd=1024,
        n_layer=24,
        n_head=16,
        lora_attn_dim=args.lora_dim,
        lora_attn_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
elif args.model_card == "gpt2.lg":
    config = GPT2Config(
        n_embd=1280,
        n_layer=36,
        n_head=20,
        lora_attn_dim=args.lora_dim,
        lora_attn_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

lm_net_Client = GPT2LMModel_Client(config)
lm_net_Server = GPT2LMModel_Server(config, cut_layer=args.cut_layer)

state_dict = torch.load(args.init_checkpoint)
if args.init_checkpoint is not None:
    print("loading model pretrained weight.")
    lm_net_Client.load_weight(state_dict)
    lm_net_Server.load_weight(state_dict)

    lm_net_Client = lm_net_Client.cuda()
    lm_net_Server = lm_net_Server.cuda()

    if args.lora_dim > 0:
        lora.mark_only_lora_as_trainable(lm_net_Client)
        lora.mark_only_lora_as_trainable(lm_net_Server)

    optimizer_Server = create_adam_optimizer_from_args(lm_net_Server, args)
    
    # SplitFrozen 模式下客户端模型不需要优化器
    if args.train_mode == "splitfrozen":
        optimizer_Client = None
    else:
        optimizer_Client = create_adam_optimizer_from_args(lm_net_Client, args)

    # nums of clients (使用配置参数):
    num_clients = args.num_clients
    client_models = []
    optimizers = []

    # Create client models for different clients with heterogeneous layer allocation
    for i in range(num_clients):
        # 使用 client_layers_list 中指定的层数
        client_num_layers = args.client_layers_list[i] if i < len(args.client_layers_list) else 3
        client_model = GPT2LMModel_Client(config, num_layers=client_num_layers)
        
        # SplitFrozen 模式下冻结客户端模型
        if args.train_mode == "splitfrozen":
            client_model = freeze_client_model(client_model)
        
        client_model.load_weight(state_dict)
        client_model = client_model.cuda()
        if args.lora_dim > 0:
            lora.mark_only_lora_as_trainable(client_model)
        
        # SplitFrozen 模式下客户端不需要优化器
        if args.train_mode == "splitfrozen":
            optimizer = None
        else:
            optimizer = create_adam_optimizer_from_args(client_model, args)
        
        client_models.append(client_model)
        optimizers.append(optimizer)

    if args.max_step is None:
        args.max_step = (
            args.max_epoch * train_data0.num_batches * 3 + args.world_size - 1
        ) // args.world_size
        print("set max_step:", args.max_step)

    # SplitFrozen 模式下客户端不需要优化器和 scheduler
    if args.train_mode == "splitlora":
        scheduler_Client = create_optimizer_scheduler(optimizer_Client, args)
        if args.fp16:
            lm_net_Client, optimizer_Client = amp.initialize(
                lm_net_Client, optimizer_Client, opt_level="O1"
            )
        lm_net_Client, optimizer_Client = distributed_opt(
            args, lm_net_Client, optimizer_Client, grad_acc=args.grad_acc
        )
    else:
        scheduler_Client = None
    
    scheduler_Server = create_optimizer_scheduler(optimizer_Server, args)
    
    if args.fp16:
        lm_net_Server, optimizer_Server = amp.initialize(
            lm_net_Server, optimizer_Server, opt_level="O1"
        )
    lm_net_Server, optimizer_Server = distributed_opt(
        args, lm_net_Server, optimizer_Server, grad_acc=args.grad_acc
    )

    log_list = []

    try:
        train_step = 0
        for epoch in itertools.count(start=1):
            train_step = train_validate(
                model_client=lm_net_Client,
                model_server=lm_net_Server,
                client_models=client_models,
                optimizers=optimizers,
                optimizer_server=optimizer_Server,
                scheduler_server=scheduler_Server,
                train_loader_list=train_loader_list,
                valid_loader=valid_loader,
                args=args,
                num_clients=args.num_clients,
                train_step=train_step,
                epoch=epoch,
            )

            if train_step >= args.max_step or (
                args.max_epoch is not None and epoch >= args.max_epoch
            ):
                if args.rank == 0:
                    print("-" * 100)
                    print("End of training")
                    # 关闭日志文件
                    if hasattr(args, 'log_file') and args.log_file:
                        args.log_file.write("=" * 80 + "\n")
                        args.log_file.write(f"Training completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                        args.log_file.write("=" * 80 + "\n")
                        args.log_file.close()
                        print(f"[Log] Training log saved")
                break
    except KeyboardInterrupt:
        if args.rank == 0:
            print("-" * 100)
            print("Exiting from training early")
            # 关闭日志文件
            if hasattr(args, 'log_file') and args.log_file:
                args.log_file.write("=" * 80 + "\n")
                args.log_file.write(f"Training interrupted at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                args.log_file.write("=" * 80 + "\n")
                args.log_file.close()
                print(f"[Log] Training log saved")

    distributed_sync(args)
    print("cleanup dist ...")
    cleanup(args)
