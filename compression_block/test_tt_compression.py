#!/usr/bin/env python3
"""
Test TT compression functionality
"""

import torch
from compression_block.models.tt_linear import TTAutoencoderFinal

def test_tt_compression():
    """Test TT compression with dummy adapter parameters"""
    print("Testing TT compression...")

    # Create dummy adapter parameters (similar to LoRA)
    param_shape = (64, 1024)  # Typical adapter shape
    dummy_param = torch.randn(*param_shape)

    # Load TT compressor
    try:
        compressor = TTAutoencoderFinal.load_for_deploy(
            "./experiments/tt_final/20260113_044944/final_tt_autoencoder.pth"
        )
        print("✓ TT compressor loaded successfully")

        # Test forward pass
        compressed, reconstructed = compressor(dummy_param)

        print(f"✓ Forward pass successful:")
        print(f"  Input shape: {dummy_param.shape}")
        print(f"  Compressed shape: {compressed.shape}")
        print(f"  Reconstructed shape: {reconstructed.shape}")

        # Calculate reconstruction error
        mse_loss = torch.nn.functional.mse_loss(reconstructed, dummy_param)
        cosine_sim = torch.nn.functional.cosine_similarity(
            reconstructed.flatten(), original_flat.flatten(), dim=0
        )

        print(f"✓ Reconstruction metrics:")
        print(".6f")
        print(".4f")

        # Test compression ratio
        original_bytes = dummy_param.numel() * dummy_param.element_size()
        compressed_bytes = compressed.numel() * compressed.element_size()
        compression_ratio = compressed_bytes / original_bytes

        print(f"✓ Compression metrics:")
        print(f"  Original size: {original_bytes} bytes")
        print(f"  Compressed size: {compressed_bytes} bytes")
        print(".2f")

        return True

    except Exception as e:
        print(f"✗ TT compression test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_tt_compression()
    exit(0 if success else 1)