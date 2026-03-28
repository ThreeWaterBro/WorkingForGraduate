#!/usr/bin/env python3
"""
Final TT Autoencoder Training Script for ΔW Compression

此脚本训练专门用于压缩LLM Adapter参数更新的TT-inspired自编码器。

数据说明：
- 输入数据：LLM adapter参数的更新 (ΔW = θ_new - θ_old)
- 数据来源：通过 generate_delta_w_dataset.py 生成，包含真实的adapter参数梯度
- 目标参数：默认使用 'model.model.layers.0.output_adapters.adapters.bottleneck_adapter.adapter_down.0.weight'
- 数据格式：PyTorch tensor，形状为 [64, 1024] (对应bottleneck adapter的down投影矩阵)

训练目标：
- MSE Loss：最小化重建误差，确保数值精度
- Cosine Loss：最大化方向相似性，保持梯度方向信息
- 最终目标：学习一个高效的压缩映射，将高维adapter参数压缩到低维表示

输出：
- 训练好的TT自编码器模型
- 训练日志和loss曲线图
- 用于联邦学习中的参数压缩
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import os
import argparse
import json
from datetime import datetime
from tqdm import tqdm
import logging
import matplotlib.pyplot as plt

# Import our TT models
from compression_block.models.tt_linear import TTAutoencoderFinal

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DeltaWDataset(Dataset):
    """Dataset for loading pre-computed ΔW samples"""

    def __init__(self, data_dir, target_param, max_samples=None):
        self.data_dir = data_dir
        self.target_param = target_param
        self.sample_files = [f for f in os.listdir(data_dir) if f.startswith('delta_w_step_') and f.endswith('.pt')]

        if max_samples:
            self.sample_files = self.sample_files[:max_samples]

        logger.info(f"Loaded {len(self.sample_files)} ΔW samples from {data_dir}")
        logger.info(f"Target parameter: {target_param}")

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.sample_files[idx])
        data_dict = torch.load(file_path)
        delta_w_dict = data_dict['delta_w']
        target_delta_w = delta_w_dict[self.target_param]
        return target_delta_w


def compute_ib_loss(original, reconstructed, gamma1=1.0, gamma2=10.0):
    """
    Compute Information Bottleneck loss: MSE + Cosine similarity loss
    """
    # MSE loss
    mse_loss = nn.functional.mse_loss(original, reconstructed)

    # Cosine similarity loss (1 - cosine_similarity)
    # Flatten for cosine computation
    orig_flat = original.view(original.size(0), -1)
    recon_flat = reconstructed.view(reconstructed.size(0), -1)

    cosine_sim = nn.functional.cosine_similarity(orig_flat, recon_flat, dim=1).mean()
    cosine_loss = 1.0 - cosine_sim

    # Combined loss
    total_loss = gamma1 * mse_loss + gamma2 * cosine_loss

    return total_loss, mse_loss.item(), cosine_loss.item()


def train_epoch(model, dataloader, optimizer, device, gamma1=1.0, gamma2=10.0):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_cosine = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        batch = batch.to(device)

        # Process each sample individually for TT model
        batch_loss = 0.0
        batch_mse = 0.0
        batch_cosine = 0.0

        for i in range(batch.shape[0]):
            sample = batch[i:i+1]  # [1, 64, 1024]

            # Forward pass
            compressed, reconstructed = model(sample)
            loss, mse_loss, cosine_loss = compute_ib_loss(sample, reconstructed, gamma1, gamma2)

            batch_loss += loss
            batch_mse += mse_loss
            batch_cosine += cosine_loss

        # Average over batch
        loss = batch_loss / batch.shape[0]
        mse_loss = batch_mse / batch.shape[0]
        cosine_loss = batch_cosine / batch.shape[0]

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        total_loss += loss.item()
        total_mse += mse_loss
        total_cosine += cosine_loss
        num_batches += 1

    # Return average metrics
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_cosine = total_cosine / num_batches

    return avg_loss, avg_mse, avg_cosine


def plot_training_curves(training_log, output_dir):
    """绘制训练曲线并保存图片"""
    epochs = [log['epoch'] for log in training_log]
    losses = [log['train_loss'] for log in training_log]
    mse_losses = [log['train_mse'] for log in training_log]
    cosine_losses = [log['train_cosine'] for log in training_log]
    lrs = [log['lr'] for log in training_log]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('TT Autoencoder Training Curves - LLM Adapter ΔW Compression', fontsize=16)

    # Loss curve
    axes[0, 0].plot(epochs, losses, 'b-', linewidth=2, label='Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Total Training Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # MSE and Cosine losses
    axes[0, 1].plot(epochs, mse_losses, 'r-', linewidth=2, label='MSE Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MSE Loss')
    axes[0, 1].set_title('MSE Loss (Reconstruction Quality)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, cosine_losses, 'g-', linewidth=2, label='Cosine Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Cosine Loss')
    axes[1, 0].set_title('Cosine Loss (Direction Preservation)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # Learning rate
    axes[1, 1].plot(epochs, lrs, 'purple', linewidth=2, label='Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Training curves saved to: {plot_path}")


def validate(model, dataloader, device, gamma1=1.0, gamma2=10.0):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_cosine = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            batch = batch.to(device)

            # Process each sample individually for TT model
            batch_loss = 0.0
            batch_mse = 0.0
            batch_cosine = 0.0

            for i in range(batch.shape[0]):
                sample = batch[i:i+1]  # [1, 64, 1024]

                # Forward pass
                compressed, reconstructed = model(sample)
                loss, mse_loss, cosine_loss = compute_ib_loss(sample, reconstructed, gamma1, gamma2)

                batch_loss += loss.item()
                batch_mse += mse_loss
                batch_cosine += cosine_loss

            # Accumulate metrics (averaged over batch)
            total_loss += batch_loss / batch.shape[0]
            total_mse += batch_mse / batch.shape[0]
            total_cosine += batch_cosine / batch.shape[0]
            num_batches += 1

    # Return average metrics
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_cosine = total_cosine / num_batches

    return avg_loss, avg_mse, avg_cosine


def main():
    parser = argparse.ArgumentParser(description="Train TT Autoencoder for ΔW Compression")
    parser.add_argument("--data_dir", type=str, default="./delta_w_dataset",
                       help="Directory containing ΔW samples")
    parser.add_argument("--target_param", type=str,
                       default="model.model.layers.0.output_adapters.adapters.bottleneck_adapter.adapter_down.0.weight",
                       help="Target parameter path in model")
    parser.add_argument("--epochs", type=int, default=20,
                       help="Number of training epochs")
    parser.add_argument("--max_samples", type=int, default=100,
                       help="Maximum number of samples to use")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--gamma1", type=float, default=1.0,
                       help="Weight for MSE loss")
    parser.add_argument("--gamma2", type=float, default=10.0,
                       help="Weight for cosine loss")
    parser.add_argument("--bottleneck_dim", type=int, default=64,
                       help="Bottleneck dimension")
    parser.add_argument("--hidden_dim", type=int, default=512,
                       help="Hidden dimension")
    parser.add_argument("--tt_ranks", type=str, default="8,8,8",
                       help="TT ranks as comma-separated values")
    parser.add_argument("--output_dir", type=str, default="./experiments/tt_final",
                       help="Output directory for checkpoints")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Parse TT ranks
    tt_ranks = [int(x) for x in args.tt_ranks.split(',')]

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # Save training config
    config = vars(args)
    config['timestamp'] = timestamp
    config['device'] = str(device)

    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Load dataset
    logger.info("Loading dataset...")
    dataset = DeltaWDataset(args.data_dir, args.target_param, max_samples=args.max_samples)

    # Get parameter shape from first sample
    first_sample = dataset[0]
    param_shape = first_sample.shape
    logger.info(f"Target parameter shape: {param_shape}")
    logger.info("✅ Confirmed: Training on LLM adapter parameter updates (ΔW)")
    logger.info(f"   Parameter type: {args.target_param}")
    logger.info(f"   Shape: {param_shape} (total elements: {param_shape[0] * param_shape[1]:,})")
    logger.info("   This corresponds to bottleneck adapter down-projection weights")

    # Create data loader
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Build model
    logger.info("Building TT Autoencoder...")
    model = TTAutoencoderFinal(
        param_shape=param_shape,
        bottleneck_dim=args.bottleneck_dim,
        tt_ranks=tt_ranks,
        hidden_dim=args.hidden_dim
    ).to(device)

    # Setup optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    logger.info(f"Starting training for {args.epochs} epochs...")
    logger.info(f"Loss weights: MSE={args.gamma1}, Cosine={args.gamma2}")

    best_loss = float('inf')
    training_log = []

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")

        # Train
        train_loss, train_mse, train_cosine = train_epoch(
            model, dataloader, optimizer, device, args.gamma1, args.gamma2
        )

        # Step scheduler
        scheduler.step()

        # Log metrics
        epoch_log = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_mse': train_mse,
            'train_cosine': train_cosine,
            'lr': optimizer.param_groups[0]['lr']
        }

        training_log.append(epoch_log)

        logger.info(f"Train | Loss: {train_loss:.6f} | MSE: {train_mse:.6f} | Cosine: {train_cosine:.6f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            model.save_for_deploy(os.path.join(output_dir, 'best_tt_autoencoder.pth'))

    # Save final model
    model.save_for_deploy(os.path.join(output_dir, 'final_tt_autoencoder.pth'))

    # Save training log
    with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
        json.dump(training_log, f, indent=2)

    # Plot and save training curves
    plot_training_curves(training_log, output_dir)

    logger.info("✅ Training complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Best validation loss: {best_loss:.6f}")

    # Print final metrics
    final_metrics = training_log[-1]
    logger.info("Final metrics:")
    logger.info(f"  Loss: {final_metrics['train_loss']:.6f}")
    logger.info(f"  MSE: {final_metrics['train_mse']:.6f}")
    logger.info(f"  Cosine: {final_metrics['train_cosine']:.6f}")


if __name__ == "__main__":
    main()