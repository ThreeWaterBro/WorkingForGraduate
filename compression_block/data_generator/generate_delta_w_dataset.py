"""
生成模型更新(ΔW)数据集

用途：为IB BLOCK的离线预训练生成训练数据
原理：在服务器上运行标准的单机微调，收集每一步的参数更新 ΔW = θ_new - θ_old
"""

import os
import torch
import argparse
from tqdm import tqdm
from federatedscope.core.configs.config import global_cfg
from federatedscope.core.cmd_args import parse_args
from federatedscope.core.auxiliaries.data_builder import get_data
from federatedscope.core.auxiliaries.utils import setup_seed
from federatedscope.core.auxiliaries.logging import update_logger
from federatedscope.llm.dataloader.dataloader import load_llm_dataset


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Generate ΔW dataset for IB BLOCK pre-training')
    
    parser.add_argument('--cfg',
                        dest='cfg_file',
                        default='federatedscope/llm/yamls_adapter/gsm8k-parallel-adapter-ib-noquant.yaml',
                        type=str,
                        help='Config file path')
    
    parser.add_argument('--output_dir',
                        type=str,
                        default='./delta_w_dataset',
                        help='Output directory for ΔW samples')
    
    parser.add_argument('--num_steps',
                        type=int,
                        default=2000,
                        help='Number of training steps to generate ΔW samples')
    
    parser.add_argument('--data_subset_ratio',
                        type=float,
                        default=0.3,
                        help='Ratio of training data to use (for faster generation)')
    
    parser.add_argument('opts',
                        default=None,
                        nargs=argparse.REMAINDER,
                        help='Modify config options using the command-line')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()
    
    # 初始化配置
    init_cfg = global_cfg.clone()
    init_cfg.merge_from_file(args.cfg_file)
    init_cfg.merge_from_list(args.opts)
    
    # 关键配置修改（单机训练）
    init_cfg.federate.client_num = 1
    init_cfg.federate.mode = 'standalone'
    init_cfg.train.local_update_steps = args.num_steps
    
    # 禁用IB压缩（我们只是收集原始ΔW）
    if hasattr(init_cfg.train, 'ib_grad'):
        init_cfg.train.ib_grad.use = False
    
    update_logger(init_cfg, clear_before_add=True)
    setup_seed(init_cfg.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"📁 Output directory: {args.output_dir}")
    
    # 加载数据
    print("📊 Loading dataset...")
    data, modified_cfg = get_data(init_cfg.clone())
    init_cfg.merge_from_other_cfg(modified_cfg)
    
    # 获取训练数据
    train_loader = data[1]['train']  # client 1's data
    
    # 数据子集（加速生成）- 通过限制迭代次数实现
    if args.data_subset_ratio < 1.0:
        # 计算要使用的batch数量
        total_batches = len(train_loader)
        use_batches = max(1, int(total_batches * args.data_subset_ratio))
        print(f"  Using {use_batches}/{total_batches} batches ({args.data_subset_ratio*100:.0f}% of data)")
    else:
        use_batches = len(train_loader)
        print(f"  Using all {use_batches} batches")
    
    # 构建模型
    print("🤖 Building model...")
    from federatedscope.core.auxiliaries.model_builder import get_model
    model = get_model(init_cfg, data)
    
    # 【修复】激活adapter（如果使用adapterhub）
    if hasattr(model, 'active_adapters') and hasattr(model, 'set_active_adapters'):
        try:
            from adapters import Stack
            # 检查已添加的adapter名称
            if hasattr(model, 'adapters_config') and model.adapters_config:
                adapter_names = list(model.adapters_config.adapters.keys())
                if adapter_names:
                    print(f"  Activating adapters: {adapter_names}")
                    model.active_adapters = Stack(*adapter_names)
        except Exception as e:
            print(f"  Warning: Could not activate adapters: {e}")
    
    # 只训练Adapter参数
    for name, param in model.named_parameters():
        if 'adapter' not in name:
            param.requires_grad = False
    
    # 🕵️ 诊断可训练参数
    print("\n🕵️  Diagnosing trainable parameters...")
    max_param_size = 0
    max_param_name = ""
    max_param_shape = None
    trainable_count = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            numel = param.numel()
            trainable_count += 1
            print(f"  - Name: {name}")
            print(f"    Shape: {param.shape}, Size: {numel:,}")
            if numel > max_param_size:
                max_param_size = numel
                max_param_name = name
                max_param_shape = param.shape
    
    print(f"\n🔥 Summary:")
    print(f"  Total trainable parameters: {trainable_count}")
    print(f"  Largest trainable parameter:")
    print(f"    - Name: {max_param_name}")
    print(f"    - Shape: {max_param_shape}")
    print(f"    - Size: {max_param_size:,}")
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total trainable elements: {trainable_params:,}")
    
    # 优化器
    from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
    optimizer = get_optimizer(model, **init_cfg.train.optimizer)
    
    # 开始生成ΔW
    print(f"\n🔥 Generating {args.num_steps} ΔW samples...")
    model.train()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    step = 0
    epoch = 0
    saved_count = 0
    batch_count = 0  # 跟踪实际使用的batch数
    
    with tqdm(total=args.num_steps, desc="Generating ΔW") as pbar:
        while step < args.num_steps:
            epoch += 1
            batch_count = 0  # 每个epoch重置
            
            for batch in train_loader:
                if step >= args.num_steps:
                    break
                
                # 【数据子集限制】只使用指定数量的batch
                if batch_count >= use_batches:
                    break
                batch_count += 1
                
                # 【关键】保存当前参数（θ_old）
                params_old = {}
                for name, param in model.named_parameters():
                    if param.requires_grad and 'adapter' in name:
                        params_old[name] = param.data.clone().detach().cpu()
                
                # 前向传播
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 【修复】将 attention_mask 转换为 long 类型（兼容 argmax）
                if 'attention_mask' in batch and batch['attention_mask'].dtype == torch.bool:
                    batch['attention_mask'] = batch['attention_mask'].long()
                
                outputs = model(**batch)
                loss = outputs.loss
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # 优化器步进
                optimizer.step()
                optimizer.zero_grad()
                
                # 【关键】计算参数更新 ΔW = θ_new - θ_old
                delta_w = {}
                for name, param in model.named_parameters():
                    if param.requires_grad and 'adapter' in name:
                        theta_new = param.data.detach().cpu()
                        theta_old = params_old[name]
                        delta_w[name] = theta_new - theta_old
                
                # 保存ΔW（每10步保存一次以节省空间）
                if step % 10 == 0:
                    save_path = os.path.join(args.output_dir, f'delta_w_step_{step:06d}.pt')
                    torch.save({
                        'step': step,
                        'epoch': epoch,
                        'delta_w': delta_w,
                        'loss': loss.item(),
                        'metadata': {
                            'num_params': len(delta_w),
                            'total_elements': sum(v.numel() for v in delta_w.values())
                        }
                    }, save_path)
                    saved_count += 1
                
                step += 1
                pbar.update(1)
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'saved': saved_count})
    
    # 保存数据集元信息
    metadata = {
        'total_steps': step,
        'total_samples': saved_count,
        'config': {
            'model': init_cfg.model.type,
            'dataset': init_cfg.data.type,
            'adapter': {
                'use': init_cfg.llm.adapter.use,
                'args': init_cfg.llm.adapter.args
            },
            'optimizer': {
                'type': init_cfg.train.optimizer.type,
                'lr': init_cfg.train.optimizer.lr
            }
        },
        'trainable_params': trainable_params
    }
    
    metadata_path = os.path.join(args.output_dir, 'dataset_metadata.pt')
    torch.save(metadata, metadata_path)
    
    print(f"\n✅ Dataset generation complete!")
    print(f"  Total ΔW samples saved: {saved_count}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Metadata saved to: {metadata_path}")


if __name__ == '__main__':
    main()
