# Compression Block for Federated Learning Adapter Parameter Updates
#
# Reference Paper: FedSA-LoRA - Selective Aggregation for Low-Rank Adaptation in Federated Learning (ICLR 2025)
# Reference: FrankenSplit - Communication-Efficient Federated Deep Learning (Information Bottleneck Theory)
#
# This module provides two compression strategies for reducing communication overhead
# in federated fine-tuning of Large Language Models:
#
# 1. TT Compression (Tensor Train Decomposition)
#    - Uses TT-inspired autoencoder to compress adapter parameter updates (ΔW)
#    - Achieves ~1000x compression ratio
#    - Reference: `compression_block/models/tt_linear.py`
#
# 2. IB Compression (Information Bottleneck)
#    - Based on mutual information theory from FrankenSplit
#    - Learns adaptive bottleneck representation for gradient compression
#    - Reference: `compression_block/misc/ib_grad_codec.py`
#
# Quick Start:
#   from compression_block.models.tt_linear import TTAutoencoderFinal
#   compressor = TTAutoencoderFinal(param_shape=(64, 1024), bottleneck_dim=64)
#   compressed, reconstructed = compressor(delta_w)
