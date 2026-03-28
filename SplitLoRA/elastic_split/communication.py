#  ------------------------------------------------------------------------------------------
#  ElasticSplit 通信接口模块
#  功能: 定义三服务器架构中的消息类型和通信接口
#  ------------------------------------------------------------------------------------------

"""
通信接口模块

定义三服务器架构中的消息类型和通信接口：

消息流:
1. Client -> Central: 发送激活值 (ACTIVATIONS)
2. Central -> Client: 返回梯度 (GRADIENTS)
3. Client -> Aggregation: 上传LoRA更新 (LORA_UPDATE)
4. Aggregation -> Client: 下发全局LoRA (GLOBAL_LORA)

Reference:
    SplitLoRA论文第III节
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional
import time


class MessageType(Enum):
    """消息类型枚举"""

    # Client -> Central
    ACTIVATIONS = "activations"           # 发送激活值

    # Central -> Client
    GRADIENTS = "gradients"               # 返回梯度

    # Client -> Aggregation
    LORA_UPDATE = "lora_update"           # 上传LoRA

    # Aggregation -> Client
    GLOBAL_LORA = "global_lora"           # 下发全局LoRA

    # 同步请求
    SYNC_REQUEST = "sync_request"         # 同步请求
    SYNC_RESPONSE = "sync_response"        # 同步响应

    # 状态消息
    HEARTBEAT = "heartbeat"               # 心跳
    STATUS = "status"                     # 状态


@dataclass
class Message:
    """消息格式"""

    msg_type: MessageType
    client_id: int
    payload: Dict[str, Any]
    timestamp: float

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class CommunicationHandler:
    """
    通信处理器基类

    实现网络通信接口，支持gRPC/HTTP/WebSocket等
    """

    def __init__(self, server_addr: str = "localhost:8000"):
        """
        初始化通信处理器

        Args:
            server_addr: 服务器地址
        """
        self.server_addr = server_addr

    def send_message(self, message: Message) -> bool:
        """
        发送消息

        Args:
            message: 消息对象

        Returns:
            是否发送成功
        """
        raise NotImplementedError("Subclass must implement send_message")

    def receive_message(self, timeout: float = 5.0) -> Optional[Message]:
        """
        接收消息

        Args:
            timeout: 超时时间

        Returns:
            消息对象或None
        """
        raise NotImplementedError("Subclass must implement receive_message")


class InMemoryCommunicationHandler(CommunicationHandler):
    """
    内存通信处理器 (用于本地测试)

    不执行实际网络通信，仅用于本地模拟
    """

    def __init__(self):
        super().__init__()
        self.message_queue = []
        self.response_store = {}

    def send_message(self, message: Message) -> bool:
        """发送消息到队列"""
        self.message_queue.append(message)
        return True

    def receive_message(self, timeout: float = 5.0) -> Optional[Message]:
        """从队列接收消息"""
        if self.message_queue:
            return self.message_queue.pop(0)
        return None

    def set_response(self, client_id: int, response: Any):
        """设置响应"""
        self.response_store[client_id] = response

    def get_response(self, client_id: int) -> Any:
        """获取响应"""
        return self.response_store.get(client_id)
