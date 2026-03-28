#!/usr/bin/env python
"""
ElasticSplit端到端测试脚本
用于验证单机模拟运行
"""

import torch
import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(__file__))


def test_device_classifier():
    """测试设备分级器"""
    print("\n--- Testing DeviceClassifier ---")
    from elastic_split import DeviceClassifier
    
    classifier = DeviceClassifier()
    device_type, capacity = classifier.classify_device()
    
    print(f"Device Type: {device_type}")
    print(f"Capacity: {capacity}")
    
    assert device_type in ['FROZEN', 'ACTIVE'], f"Invalid device type: {device_type}"
    print("DeviceClassifier test passed")
    return True


def test_quantization():
    """测试量化器"""
    print("\n--- Testing ActivationQuantizer ---")
    from elastic_split.quantization import ActivationQuantizer
    
    quantizer = ActivationQuantizer(bits=8)
    
    # 创建测试数据
    activations = torch.randn(2, 10, 768)  # [batch, seq_len, hidden]
    
    # 量化
    quantized, meta = quantizer.quantize_batch(activations)
    
    # 反量化
    dequantized = quantizer.dequantize_batch(quantized, meta)
    
    # 检查误差
    error = (activations - dequantized).abs().mean()
    print(f"Quantization error: {error:.6f}")
    
    assert error < 0.1, f"Quantization error too large: {error}"
    print("ActivationQuantizer test passed")
    return True


def test_staleness_handler():
    """测试Staleness处理器"""
    print("\n--- Testing StalenessHandler ---")
    from elastic_split import StalenessHandler
    from elastic_split.staleness import ClientUpdate
    
    handler = StalenessHandler(max_staleness=5, decay_func='exponential')
    
    # 创建测试更新
    update = ClientUpdate(
        client_id=0,
        client_type='ACTIVE',
        version=1,
        staleness=2
    )
    
    weight = handler.compute_weight(update)
    print(f"Staleness weight: {weight}")
    
    assert 0 <= weight <= 1, f"Invalid weight: {weight}"
    print("StalenessHandler test passed")
    return True


def test_client_initialization():
    """测试Client初始化"""
    print("\n--- Testing ElasticClient Initialization ---")
    from elastic_split import ElasticClient
    
    try:
        client = ElasticClient(
            client_id=0,
            model_name='gpt2',
            split_point=3,
            auto_classify=False
        )
        client.mode = 'FROZEN'
        
        print(f"Client mode: {client.mode}")
        print(f"Client split_point: {client.split_point}")
        
        print("ElasticClient initialization test passed")
        return True
    except ImportError as e:
        print(f"Skipping test (dependency missing): {e}")
        return None
    except Exception as e:
        print(f"Test failed: {e}")
        return False


def test_central_server():
    """测试Central Server"""
    print("\n--- Testing CentralServer Initialization ---")
    from elastic_split import CentralServer
    
    try:
        server = CentralServer(
            model_name='gpt2',
            cut_layer=3,
            lora_rank=8
        )
        
        print(f"Central Server device: {server.device}")
        print(f"Central Server cut_layer: {server.cut_layer}")
        
        print("CentralServer initialization test passed")
        return True
    except ImportError as e:
        print(f"Skipping test (dependency missing): {e}")
        return None
    except Exception as e:
        print(f"Test failed: {e}")
        return False


def test_aggregation_server():
    """测试Aggregation Server"""
    print("\n--- Testing AggregationServer ---")
    from elastic_split import AggregationServer
    
    server = AggregationServer(
        lora_rank=8,
        aggregation_interval=10,
        enable_heterogeneous=True
    )
    
    print(f"Aggregation Server version: {server.current_version}")
    print(f"Heterogeneous enabled: {server.enable_heterogeneous}")
    
    print("AggregationServer test passed")
    return True


def test_pipeline():
    """测试流水线"""
    print("\n--- Testing SplitFrozenPipeline ---")
    from elastic_split import SplitFrozenPipeline
    
    pipeline = SplitFrozenPipeline(num_workers=2)
    
    print(f"Pipeline num_workers: {pipeline.num_workers}")
    
    print("SplitFrozenPipeline test passed")
    return True


def test_logger():
    """测试日志记录器"""
    print("\n--- Testing ExperimentLogger ---")
    from elastic_split.logger import ExperimentLogger, ClientUpdateLog, AggregationLog
    
    logger = ExperimentLogger('test_experiment', log_dir='./test_logs')
    
    # 创建测试日志
    client_log = ClientUpdateLog(
        client_id=0,
        client_type='FROZEN',
        round=1,
        timestamp=0.0,
        forward_time_ms=100.0,
        transmission_time_ms=50.0,
        grad_norm=0.5
    )
    
    logger.log_client_update(client_log)
    
    agg_log = AggregationLog(
        round=1,
        timestamp=0.0,
        num_frozen_updates=3,
        num_active_updates=2,
        global_loss=0.5
    )
    
    logger.log_aggregation(agg_log)
    
    # 获取指标
    conv = logger.get_convergence_metrics()
    print(f"Convergence metrics: {conv}")
    
    print("ExperimentLogger test passed")
    return True


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("ElasticSplit End-to-End Tests")
    print("=" * 60)
    
    tests = [
        test_device_classifier,
        test_quantization,
        test_staleness_handler,
        test_client_initialization,
        test_central_server,
        test_aggregation_server,
        test_pipeline,
        test_logger,
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for test in tests:
        try:
            result = test()
            if result is True:
                passed += 1
            elif result is None:
                skipped += 1
            else:
                failed += 1
        except Exception as e:
            print(f"Test failed with exception: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {skipped} skipped")
    print("=" * 60)
    
    if failed == 0:
        print("\nAll tests passed! Ready for A100 deployment.")
    else:
        print("\nSome tests failed. Please fix issues before deployment.")
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
