#  ------------------------------------------------------------------------------------------
#  ElasticSplit 流水线模块
#  功能: SplitFrozen三阶段流水线并行实现，支持真实并发
#  ------------------------------------------------------------------------------------------

"""
流水线模块

实现SplitFrozenPipeline类：
- 阶段1: Device Forward (多Client并行)
- 阶段2: Activation Transmission (与阶段1重叠)
- 阶段3: Server Training (与阶段2重叠)

Reference:
    SplitFrozen论文第III-B节"Pipeline Parallelism"
"""

# 本地实现，不依赖gpt2_ft_sfl.py（避免args未定义问题）
import threading
import queue
import time
from typing import Callable, Dict, Any, Optional, List
from dataclasses import dataclass
import torch


@dataclass
class PipelineStats:
    """流水线统计信息"""
    stage1_time: float = 0.0
    stage2_time: float = 0.0
    stage3_time: float = 0.0
    total_batches: int = 0
    avg_latency: float = 0.0


class SplitFrozenPipeline:
    """
    SplitFrozen三阶段流水线真实并发实现

    三个阶段可以重叠执行:
    - 阶段1: Device Forward (多Client并行)
    - 阶段2: Activation Transmission (网络传输)
    - 阶段3: Server Training (Server端反向传播)

    Attributes:
        num_workers: Client数量
        max_queue_size: 队列最大长度
        bandwidth: 网络带宽 (bytes/s)
    """

    def __init__(
        self,
        num_workers: int = 4,
        max_queue_size: int = 20,
        bandwidth: float = 100 * 1024 * 1024  # 100MB/s
    ):
        """
        初始化流水线执行器

        Args:
            num_workers: Client数量
            max_queue_size: 队列最大长度
            bandwidth: 网络带宽 (bytes/s)
        """
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        self.bandwidth = bandwidth

        # 阶段间队列
        self.forward_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)  # Client -> Server
        self.transmit_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)  # 传输完成
        self.result_queue: queue.Queue = queue.Queue()  # 训练结果

        # 外部输入队列
        self.input_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)

        # 停止信号
        self.stop_event = threading.Event()

        # 统计信息
        self.stats = PipelineStats()

        # 线程句柄
        self.client_threads: List[threading.Thread] = []
        self.transmit_thread: Optional[threading.Thread] = None
        self.server_thread: Optional[threading.Thread] = None

    def start(
        self,
        client_forward_fn: Callable,
        server_train_fn: Callable,
        num_clients: Optional[int] = None
    ):
        """
        启动流水线

        Args:
            client_forward_fn: Client前向传播函数，签名为 fn(client_id, batch_data) -> Dict
            server_train_fn: Server训练函数，签名为 fn(activations, labels) -> float (loss)
            num_clients: Client数量，默认为self.num_workers
        """
        num_clients = num_clients or self.num_workers

        # 阶段1线程池（每个Client一个线程）
        self.client_threads = []
        for i in range(num_clients):
            t = threading.Thread(
                target=self._client_worker,
                args=(i, client_forward_fn),
                daemon=True
            )
            t.start()
            self.client_threads.append(t)

        # 阶段2线程（传输协程）
        self.transmit_thread = threading.Thread(
            target=self._transmit_worker,
            args=(server_train_fn,),
            daemon=True
        )
        self.transmit_thread.start()

        # 阶段3线程（Server训练）
        self.server_thread = threading.Thread(
            target=self._server_worker,
            args=(server_train_fn,),
            daemon=True
        )
        self.server_thread.start()

    def _client_worker(self, client_id: int, forward_fn: Callable):
        """阶段1: Client前向传播工作线程"""
        while not self.stop_event.is_set():
            try:
                # 获取输入数据
                batch_data = self.input_queue.get(timeout=0.5)

                start_time = time.time()

                # 执行Client前向
                result = forward_fn(client_id, batch_data)

                elapsed = time.time() - start_time
                self.stats.stage1_time += elapsed

                # 放入传输队列
                self.forward_queue.put({
                    'client_id': client_id,
                    'activations': result.get('activations'),
                    'labels': result.get('labels'),
                    'metadata': result
                }, timeout=1.0)

            except queue.Empty:
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    print(f"Client {client_id} error: {e}")

    def _transmit_worker(self, train_fn: Callable):
        """阶段2: 传输工作线程"""
        while not self.stop_event.is_set():
            try:
                data = self.forward_queue.get(timeout=0.5)

                start_time = time.time()

                # 模拟传输延迟（基于激活值大小）
                if data.get('activations') is not None:
                    activations = data['activations']
                    activation_size = activations.element_size() * activations.nelement()
                    transmit_time = activation_size / self.bandwidth
                    time.sleep(min(transmit_time, 0.01))  # 最多10ms模拟

                elapsed = time.time() - start_time
                self.stats.stage2_time += elapsed

                # 放入训练队列
                self.transmit_queue.put(data, timeout=1.0)

            except queue.Empty:
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    print(f"Transmit worker error: {e}")

    def _server_worker(self, train_fn: Callable):
        """阶段3: Server训练工作线程"""
        batch_buffer = []

        while not self.stop_event.is_set():
            try:
                # 收集一批数据（动态batching）
                data = self.transmit_queue.get(timeout=0.5)
                batch_buffer.append(data)

                # 达到batch_size或超时则训练
                if len(batch_buffer) >= self.num_workers:
                    start_time = time.time()

                    # 堆叠batch
                    activations_list = []
                    labels_list = []
                    for d in batch_buffer:
                        if d.get('activations') is not None:
                            activations_list.append(d['activations'])
                        if d.get('labels') is not None:
                            labels_list.append(d['labels'])

                    if activations_list:
                        # 执行Server训练
                        stacked_acts = torch.stack(activations_list)
                        stacked_labels = torch.stack(labels_list) if labels_list else None

                        loss = train_fn(stacked_acts, stacked_labels)

                        elapsed = time.time() - start_time
                        self.stats.stage3_time += elapsed
                        self.stats.total_batches += 1

                    # 清空buffer
                    batch_buffer = []

                    # 返回结果
                    self.result_queue.put({'loss': loss if 'loss' in locals() else 0.0})

            except queue.Empty:
                if batch_buffer:
                    # 处理剩余数据
                    start_time = time.time()

                    activations_list = [d['activations'] for d in batch_buffer if d.get('activations') is not None]
                    labels_list = [d['labels'] for d in batch_buffer if d.get('labels') is not None]

                    if activations_list:
                        stacked_acts = torch.stack(activations_list)
                        stacked_labels = torch.stack(labels_list) if labels_list else None

                        loss = train_fn(stacked_acts, stacked_labels)

                        elapsed = time.time() - start_time
                        self.stats.stage3_time += elapsed
                        self.stats.total_batches += 1

                        self.result_queue.put({'loss': loss})

                    batch_buffer = []
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    print(f"Server worker error: {e}")

    def submit_data(self, client_id: int, batch_data: Dict):
        """
        提交数据到流水线（外部调用）

        Args:
            client_id: Client ID
            batch_data: 批次数据字典
        """
        self.input_queue.put(batch_data, timeout=5.0)

    def get_results(self, timeout: float = 1.0) -> Optional[Dict]:
        """
        获取训练结果

        Args:
            timeout: 超时时间

        Returns:
            结果字典，包含loss
        """
        try:
            return self.result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        """停止流水线"""
        self.stop_event.set()

        # 等待所有线程结束
        for t in self.client_threads:
            t.join(timeout=2.0)

        if self.transmit_thread:
            self.transmit_thread.join(timeout=2.0)
        if self.server_thread:
            self.server_thread.join(timeout=2.0)

        # 计算平均延迟
        if self.stats.total_batches > 0:
            total_time = self.stats.stage1_time + self.stats.stage2_time + self.stats.stage3_time
            self.stats.avg_latency = total_time / self.stats.total_batches

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取流水线统计信息

        Returns:
            统计信息字典
        """
        return {
            'stage1_time': self.stats.stage1_time,
            'stage2_time': self.stats.stage2_time,
            'stage3_time': self.stats.stage3_time,
            'total_batches': self.stats.total_batches,
            'avg_latency': self.stats.avg_latency,
            'queue_sizes': {
                'input': self.input_queue.qsize(),
                'forward': self.forward_queue.qsize(),
                'transmit': self.transmit_queue.qsize(),
            }
        }


def create_pipeline(
    num_workers: int = 4,
    bandwidth: float = 100 * 1024 * 1024
) -> SplitFrozenPipeline:
    """
    创建流水线执行器

    Args:
        num_workers: Client数量
        bandwidth: 网络带宽 (bytes/s)

    Returns:
        SplitFrozenPipeline实例

    Example:
        >>> pipeline = create_pipeline(num_workers=3)
        >>> pipeline.start(client_forward_fn, server_train_fn)
        >>> # ... 运行训练 ...
        >>> pipeline.stop()
    """
    return SplitFrozenPipeline(
        num_workers=num_workers,
        bandwidth=bandwidth
    )


__all__ = ['SplitFrozenPipeline', 'PipelineStats', 'create_pipeline']
