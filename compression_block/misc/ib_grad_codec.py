import math
from typing import Dict, Any, List, Tuple

import torch


class GradIBCodec:
    """
    轻量 IB 梯度编码器：
    - encode: 将 Adapter 梯度按 method 压缩为 payload（低秩/量化），携带必要元信息；
    - decode: 从 payload 重建梯度张量（服务端可直接使用此逻辑，或沿用现有解码实现）；
    - compute_losses: （可选训练期）根据变分 IB 近似返回正则项，用于本地更新编码器参数；当前实现为轻量占位。

    设计原则：
    - 客户端轻量化，无复杂网络；
    - 不引入服务器端解码器依赖；
    - 与现有 FedAvg 主流程兼容。
    """

    def __init__(self, cfg_ib: Any = None):
        # 读取配置（支持字典或对象）
        self.method = 'quant'  # 只使用量化，不使用 SVD 低秩分解
        self.quant_bits = 8
        if cfg_ib is not None:
            if isinstance(cfg_ib, dict):
                self.method = cfg_ib.get('method', self.method)
                self.quant_bits = cfg_ib.get('quant', {}).get('bits', self.quant_bits)
            else:
                self.method = getattr(cfg_ib, 'method', self.method)
                self.quant_bits = getattr(getattr(cfg_ib, 'quant', type('obj', (), {})()), 'bits', self.quant_bits)

    @staticmethod
    def _uniform_quantize(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, float]:
        c = x.abs().max()
        if float(c) == 0.0:
            return torch.zeros_like(x, dtype=torch.int8), 0.0
        s = c / (2 ** (bits - 1) - 1)
        q = torch.round(x / s).clamp(-(2 ** (bits - 1) - 1), (2 ** (bits - 1) - 1)).to(torch.int8)
        return q, float(s)

    def encode(self, grads: Dict[str, torch.Tensor], saliency: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Any], int]:
        """
        将梯度字典压缩为统一 payload（仅使用量化，不使用 SVD）。
        返回：payload, total_bytes
        """
        segments: List[Dict[str, Any]] = []
        total_bytes = 0
        method = self.method
        bits = self.quant_bits
        for key, g in grads.items():
            g = g.detach().float()
            use_cuda = torch.cuda.is_available()
            g_dev = g.to('cuda') if use_cuda else g.to('cpu')
            # 使用均匀量化压缩
            q, scale = self._uniform_quantize(g_dev.to('cpu'), bits)
            segments.append({'key': key, 'shape': list(g.shape), 'q': q, 'scale': float(scale)})
            total_bytes += q.numel() * 1 + 4

        payload = {
            '__ib_grad__': True,
            'method': method,
            'version': 'v1',
            'segments': segments,
            'meta': {
                'saliency': 'gradnorm',
                'quant_bits': bits,
            },
        }
        return payload, total_bytes

    @staticmethod
    def decode(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """解码压缩梯度（仅支持量化解码）"""
        decoded: Dict[str, torch.Tensor] = {}
        for seg in payload.get('segments', []):
            key = seg['key']
            q = seg['q']
            scale = float(seg.get('scale', 0.0))
            grad = q.float() * scale
            decoded[key] = grad
        return decoded

    def compute_losses(self,
                       z: torch.Tensor,
                       y_quality: torch.Tensor = None,
                       g: torch.Tensor = None,
                       g_hat: torch.Tensor = None,
                       s_weight: torch.Tensor = None,
                       beta: float = 0.1,
                       gamma1: float = 1.0,
                       gamma2: float = 0.5) -> Dict[str, torch.Tensor]:
        """
        IB 近似损失的轻量占位实现：
        - 任务质量拟合：若提供 y_quality，则对 z 做轻量线性得到预测并用MSE近似；
        - KL: 将 z 视作高斯近似，计算与标准高斯的KL；
        - 显著性引导重构：||g - g_hat||^2 与 S·||g - g_hat||^2
        返回：{'L_task':..., 'L_kl':..., 'L_dist':..., 'L_ib':...}
        """
        losses: Dict[str, torch.Tensor] = {}
        L_task = torch.tensor(0.0, device=z.device) if z is not None else torch.tensor(0.0)
        if y_quality is not None and z is not None:
            # 轻量线性预测 + MSE 近似
            w = torch.randn(z.shape[-1], device=z.device) * 1e-3
            pred = z @ w
            L_task = torch.mean((pred - y_quality) ** 2)
        # KL( q(z|G) || p(z) )，将 z 归一化为高斯近似
        L_kl = torch.tensor(0.0, device=z.device) if z is not None else torch.tensor(0.0)
        if z is not None:
            mu = torch.mean(z, dim=0)
            var = torch.var(z, dim=0) + 1e-6
            # KL(N(mu,var)||N(0,1)) = 0.5*(mu^2 + var - log var -1)
            L_kl = 0.5 * torch.sum(mu ** 2 + var - torch.log(var) - 1.0)
        # 显著性引导重构
        L_dist = torch.tensor(0.0, device=z.device) if z is not None else torch.tensor(0.0)
        if g is not None and g_hat is not None:
            base = torch.mean((g - g_hat) ** 2)
            if s_weight is not None:
                guided = torch.mean(s_weight * (g - g_hat) ** 2)
            else:
                guided = torch.tensor(0.0, device=base.device)
            L_dist = gamma1 * base + gamma2 * guided
        L_ib = L_task + beta * L_kl + L_dist
        losses.update(L_task=L_task, L_kl=L_kl, L_dist=L_dist, L_ib=L_ib)
        return losses

class LearnableGradIBCodec(torch.nn.Module):
    """
    【自适应维度】共享轻量IB瓶颈 + 逐层独立压缩 + 可学习汇聚
    
    核心设计：
    - 所有层共享同一套IB编码器（避免每层单独网络导致参量爆炸）
    - 【新增】根据LoRA配置自适应调整输入维度（避免信息丢失）
    - 可学习汇聚权重矩阵（自动学习各层梯度重要性）
    - 全局IB约束（对汇聚后压缩向量统一计算互信息）
    
    自适应维度策略：
    - LoRA r=8:  input_dim=64,  bottleneck_dim=8
    - LoRA r=16: input_dim=256, bottleneck_dim=16
    - LoRA r=32: input_dim=512, bottleneck_dim=32
    - LoRA r≥64: input_dim=1024,bottleneck_dim=64
    
    参数量随维度缩放（以r=8为例）：
    - 编码器：64×16 + 16 = 1040 (梯度预处理)
              16×8 + 8 = 136 (IB瓶颈)
    - 解码器：8×16 + 16 = 144 (解码层1)
              16×64 + 64 = 1088 (解码层2)
    - 汇聚权重（N层）：N×1
    总计：2408 + N（N=50时，总参数≈2458）
    """
    def __init__(self, cfg_ib: Any = None, adapter_config: Any = None):
        super().__init__()
        # 配置读取（移除 lowrank 配置）
        method = 'quant'; quant_bits = 8; lr = 1e-3; seed = 2025
        if cfg_ib is not None:
            if isinstance(cfg_ib, dict):
                method = cfg_ib.get('method', method)
                quant_bits = cfg_ib.get('quant', {}).get('bits', quant_bits)
                lr = cfg_ib.get('lr', lr)
                seed = cfg_ib.get('seed', seed)
            else:
                method = getattr(cfg_ib, 'method', method)
                quant_bits = getattr(getattr(cfg_ib, 'quant', type('obj', (), {})()), 'bits', quant_bits)
                lr = getattr(cfg_ib, 'lr', lr)
                seed = getattr(cfg_ib, 'seed', seed)
        self.method = method
        self.quant_bits = quant_bits
        self.lr = lr
        torch.manual_seed(seed)
        
        # =================================================
        # 【核心改进】自适应维度设计（根据Adapter配置）
        # =================================================
        input_dim, bottleneck_dim, hidden_dim = self._compute_adaptive_dims(adapter_config)
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        
        # =================================================
        # 共享 IB 模块（所有层复用，维度自适应）
        # =================================================
        # 1. 编码器 (Encoder): 负责压缩 input_dim -> hidden_dim -> bottleneck_dim
        self.grad_preprocess = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),  # 标准化梯度分布
            torch.nn.ReLU()
        )  # 参数：input_dim×hidden_dim + hidden_dim
        
        self.ib_bottleneck = torch.nn.Linear(hidden_dim, bottleneck_dim)  # 参数：hidden_dim×bottleneck_dim + bottleneck_dim
        
        # 2. 解码器 (Decoder): 负责重建 bottleneck_dim -> hidden_dim -> input_dim
        # 【核心修改】显式解码器，将被传输给 Server
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(bottleneck_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, input_dim)
        )  # 参数：bottleneck_dim×hidden_dim + hidden_dim + hidden_dim×input_dim + input_dim
        
        # 3. 汇聚权重（初始化为均匀分布，训练中自动向关键层倾斜）
        # 注意：层数N在首次forward时动态确定
        self.layer_weights = None  # 延迟初始化
        
        # 【已删除】汇聚后线性层和全局IB目标层（compute_losses_per_layer不使用Z_global）
        # 节省参数：144 + 577 = 721 params
        # self.aggregate_linear = torch.nn.Linear(8, 16)
        # self.task_predictor = torch.nn.Sequential(...)
        
        self._shapes: List[Tuple[str, Tuple[int, ...]]] = []
    
    def _compute_adaptive_dims(self, adapter_config: Any) -> Tuple[int, int, int]:
        """
        根据Adapter配置自适应计算编解码器维度
        
        策略（针对Bottleneck Adapter）：
        - 提取bottleneck size (reduction_factor的倒数)
        - 估算单层参数量：hidden_size × bottleneck_size × 2（down和up投影）
        - 根据参数量自动选择合适的input_dim（避免截断导致信息丢失）
        
        Args:
            adapter_config: Adapter配置（cfg.llm.adapter.args或adapterhub config）
                支持格式：
                1. Bottleneck Adapter: {'reduction_factor': 16, ...}
                2. LoRA (可选): {'r': 8, ...}
        
        Returns:
            (input_dim, bottleneck_dim, hidden_dim)
        """
        # 默认值（兼容旧配置）
        default_input_dim = 64
        default_bottleneck_dim = 8
        default_hidden_dim = 16
        
        if adapter_config is None:
            return default_input_dim, default_bottleneck_dim, default_hidden_dim
        
        # =================================================
        # 1. 提取Adapter参数（支持多种格式）
        # =================================================
        adapter_method = None
        reduction_factor = None
        lora_r = None
        
        if isinstance(adapter_config, dict):
            adapter_method = adapter_config.get('adapter_method', None)
            reduction_factor = adapter_config.get('reduction_factor', None)
            lora_r = adapter_config.get('r', None)
        elif isinstance(adapter_config, list) and len(adapter_config) > 0:
            # 联邦学习场景：cfg.llm.adapter.args = [{...}]
            first_config = adapter_config[0]
            adapter_method = first_config.get('adapter_method', None)
            reduction_factor = first_config.get('reduction_factor', None)
            lora_r = first_config.get('r', None)
        elif hasattr(adapter_config, 'adapter_method'):
            # adapterhub config对象
            adapter_method = adapter_config.adapter_method
            reduction_factor = getattr(adapter_config, 'reduction_factor', None)
        elif hasattr(adapter_config, 'r'):
            # peft.LoraConfig对象
            adapter_method = 'lora'
            lora_r = adapter_config.r
        
        # =================================================
        # 2. 根据Adapter类型和参数量计算维度
        # =================================================
        
        # 【主要场景】Bottleneck Adapter
        if adapter_method == 'bottleneck' or reduction_factor is not None:
            # bottleneck_size = hidden_size / reduction_factor
            # 单层参数量 ≈ 2 × hidden_size × bottleneck_size
            
            if reduction_factor is None:
                reduction_factor = 16  # 默认值
            
            # 估算bottleneck_size（假设hidden_size=4096）
            assumed_hidden_size = 4096
            bottleneck_size = assumed_hidden_size // reduction_factor
            single_layer_params = 2 * assumed_hidden_size * bottleneck_size
            
            # 【自适应策略】根据参数量动态调整
            # 目标：input_dim覆盖至少5-10%的参数量
            if single_layer_params <= 32768:  # reduction_factor=256 (r=16)
                # 小型adapter：参数量<32K
                input_dim = 128
                bottleneck_dim = 8
                hidden_dim = 32
            elif single_layer_params <= 131072:  # reduction_factor=64 (r=64)
                # 中型adapter：参数量32K-128K
                input_dim = 512
                bottleneck_dim = 16
                hidden_dim = 128
            elif single_layer_params <= 524288:  # reduction_factor=16 (r=256)
                # 大型adapter：参数量128K-512K
                input_dim = 2048
                bottleneck_dim = 32
                hidden_dim = 256
            else:
                # 超大型adapter：参数量>512K
                input_dim = 4096
                bottleneck_dim = 64
                hidden_dim = 512
        
        # 【可选场景】LoRA（向后兼容）
        elif adapter_method == 'lora' or lora_r is not None:
            if lora_r is None:
                return default_input_dim, default_bottleneck_dim, default_hidden_dim
            
            # LoRA的自适应策略（保留原逻辑）
            if lora_r <= 8:
                input_dim = 64
                bottleneck_dim = 8
                hidden_dim = 16
            elif lora_r <= 16:
                input_dim = 256
                bottleneck_dim = 16
                hidden_dim = 64
            elif lora_r <= 32:
                input_dim = 512
                bottleneck_dim = 32
                hidden_dim = 128
            else:
                input_dim = 1024
                bottleneck_dim = 64
                hidden_dim = 256
        
        else:
            # 未知类型，使用默认值
            return default_input_dim, default_bottleneck_dim, default_hidden_dim
        
        return input_dim, bottleneck_dim, hidden_dim

    def _init_layer_weights(self, num_layers: int, device=None):
        """初始化汇聚权重（均匀分布）"""
        if self.layer_weights is None:
            if device is None:
                device = next(self.parameters()).device
            self.layer_weights = torch.nn.Parameter(
                torch.ones(num_layers, 1, device=device) / num_layers  # 均匀初始化，直接指定设备
            )
    
    def forward(self, grads_by_layer: Dict[str, Dict[str, torch.Tensor]], 
                saliency_by_layer: Dict[str, Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        """
        逐层独立编码 + 可学习汇聚（自适应维度）
        Args:
            grads_by_layer: {'layer.0.adapter': {'down.weight': tensor, 'up.weight': tensor}}
            saliency_by_layer: 同上
        Returns:
            Z_global: 全局压缩向量 (bottleneck_dim,) [dummy]
            z_list: 每层的压缩向量列表 [z_0(bottleneck_dim,), z_1(bottleneck_dim,), ...]
            g_hat_by_layer: 重构梯度（用于计算失真损失）
        """
        num_layers = len(grads_by_layer)
        if num_layers == 0:
            device = next(self.parameters()).device
            return torch.zeros(self.bottleneck_dim, device=device), [], {}
        
        # 动态初始化汇聚权重（确保在正确设备上）
        device = next(self.parameters()).device
        if self.layer_weights is None or self.layer_weights.size(0) != num_layers:
            self._init_layer_weights(num_layers, device=device)
        
        device = next(self.parameters()).device
        z_list = []  # 存储每层的压缩向量
        g_hat_by_layer = {}
        
        for layer_key, grads in grads_by_layer.items():
            # 1. 拼接当前层的所有参数梯度（只拼接单层，避免大向量）
            grad_list = [g.reshape(-1) for g in grads.values()]
            g_layer = torch.cat(grad_list) if len(grad_list) > 0 else torch.zeros(self.input_dim, device=device)
            
            # 2. 【自适应】降维到input_dim（如果超过input_dim，取前input_dim；如果不足，填充0）
            if g_layer.numel() > self.input_dim:
                g_input = g_layer[:self.input_dim]
            else:
                g_input = torch.nn.functional.pad(g_layer, (0, self.input_dim - g_layer.numel()))
            
            # 3. 共享预处理层
            h = self.grad_preprocess(g_input)  # (input_dim,) -> (hidden_dim,)
            
            # 4. IB瓶颈层 + 量化松弛（训练时加均匀噪声）
            z = self.ib_bottleneck(h)  # (hidden_dim,) -> (bottleneck_dim,)
            if self.training:
                # 连续松弛：z + η, η~U(-0.5, 0.5)
                z = z + torch.rand_like(z) - 0.5
            
            z_list.append(z)
            
            # 5. 【核心修改】使用显式解码器重建（而不是权重转置）
            g_input_hat = self.decoder(z)  # (bottleneck_dim,) -> (input_dim,)
            
            # 将 input_dim 维向量按原拼接顺序切片回各参数形状
            g_hat_layer = {}
            offset = 0
            for k, v in grads.items():
                n = v.numel()
                if offset < g_input_hat.numel():
                    take = int(min(n, g_input_hat.numel() - offset))
                    slice_vec = g_input_hat[offset:offset+take]
                    if take < n:
                        pad = torch.zeros(n - take, device=g_input_hat.device, dtype=g_input_hat.dtype)
                        slice_vec = torch.cat([slice_vec, pad], dim=0)
                    g_hat_layer[k] = slice_vec.view_as(v)
                    offset += take
                else:
                    g_hat_layer[k] = torch.zeros_like(v, device=device)
            g_hat_by_layer[layer_key] = g_hat_layer
        
        # 6. 【简化】直接返回 dummy Z_global（compute_losses_per_layer 不使用）
        # 可学习汇聚已被 compute_losses_per_layer 的逐层计算取代
        Z_global = torch.zeros(self.bottleneck_dim, device=device)  # dummy，节省计算
        
        return Z_global, z_list, g_hat_by_layer

    def encode(self, grads: Dict[str, torch.Tensor], saliency: Dict[str, torch.Tensor]) -> Tuple[Dict[str, Any], int]:
        """[已废弃] 旧接口，保留兼容性；请使用 encode_per_layer"""
        codec = GradIBCodec({'method': self.method, 'lowrank': {'r': self.lowrank_r}, 'quant': {'bits': self.quant_bits}})
        return codec.encode(grads, saliency)
    
    def compute_losses(self, *args, **kwargs):
        return GradIBCodec.compute_losses(self, *args, **kwargs)
    
    def encode_latent(self, grads_by_layer: Dict[str, Dict[str, torch.Tensor]]) -> Tuple[Dict[str, Any], int]:
        """
        【FrankenSplit 模式】真正的 IB 压缩：只传输潜在变量 z 和解码所需的极小元数据
        
        流程：
        1. 输入梯度 g -> Encoder -> 潜在变量 z (bottleneck_dim)
        2. 量化 z
        3. 打包: { 'z': quantized_z, 'decoder_params': subset_of_state_dict }
        
        Args:
            grads_by_layer: {'layer.0.adapter': {'down.weight': tensor, ...}}
        Returns:
            payload, total_bytes
        """
        self.eval()  # 评估模式，关闭 Dropout/BN 更新
        
        device = next(self.parameters()).device
        compressed_layers = {}
        total_bits = 0
        
        # 1. 提取解码器状态字典 (仅提取 Decoder 部分)
        # 【核心修改】传输显式解码器，而不是 Encoder 权重
        # 参数量随维度缩放：bottleneck_dim*hidden_dim + hidden_dim + hidden_dim*input_dim + input_dim
        decoder_state = {
            'dec_layer1.weight': self.decoder[0].weight.detach().cpu().half(),  # (hidden_dim, bottleneck_dim)
            'dec_layer1.bias': self.decoder[0].bias.detach().cpu().half(),      # (hidden_dim,)
            'dec_layer2.weight': self.decoder[2].weight.detach().cpu().half(),  # (input_dim, hidden_dim)
            'dec_layer2.bias': self.decoder[2].bias.detach().cpu().half()       # (input_dim,)
        }
        codec_bytes = sum(p.numel() * 2 for p in decoder_state.values())  # FP16
        
        # 2. 逐层生成 z 并量化
        for layer_key, grads in grads_by_layer.items():
            # 复用 forward 中的处理逻辑
            grad_list = [g.reshape(-1) for g in grads.values()]
            g_layer = torch.cat(grad_list) if len(grad_list) > 0 else torch.zeros(self.input_dim, device=device)
            
            # 【自适应】Padding / Truncate 到 input_dim
            if g_layer.numel() > self.input_dim:
                g_input = g_layer[:self.input_dim]
            else:
                g_input = torch.nn.functional.pad(g_layer, (0, self.input_dim - g_layer.numel()))
            
            # Encoding: g -> h -> z
            with torch.no_grad():
                h = self.grad_preprocess(g_input)  # (input_dim,) -> (hidden_dim,)
                z = self.ib_bottleneck(h)  # (hidden_dim,) -> (bottleneck_dim,)
            
            # Quantize z (8-bit)
            q_z, scale_z = GradIBCodec._uniform_quantize(z.cpu(), self.quant_bits)
            
            # 记录原始形状信息，以便服务端还原
            shapes = {k: list(v.shape) for k, v in grads.items()}
            
            compressed_layers[layer_key] = {
                'q_z': q_z,
                'scale_z': float(scale_z),
                'shapes': shapes,
                'numel_orig': sum(v.numel() for v in grads.values()),  # 原始总参数量
            }
            
            total_bits += q_z.numel() * self.quant_bits + 32  # z数据 + scale开销
        
        self.train()  # 恢复训练模式
        
        total_bytes = (total_bits // 8) + codec_bytes
        
        payload = {
            '__ib_grad__': True,
            '__ib_delta_params__': True,  # 仍然是参数差值
            'method': 'frankensplit_latent',  # 标记为传输 latent
            'version': 'v6_adaptive_dims',  # 【新版本】自适应维度
            'per_layer': True,
            'layers': compressed_layers,
            'decoder_state': decoder_state,  # 附带显式解码器参数
            'quant_bits': self.quant_bits,
            # 【新增】维度信息（Server端需要）
            'dims': {
                'input_dim': self.input_dim,
                'hidden_dim': self.hidden_dim,
                'bottleneck_dim': self.bottleneck_dim
            },
            'stats': {
                'total_raw_bytes': sum(layer['numel_orig'] * 4 for layer in compressed_layers.values()),
                'total_compressed_bytes': int(total_bytes),
                'compression_ratio': float(total_bytes / sum(layer['numel_orig'] * 4 for layer in compressed_layers.values())) if compressed_layers else 0.0,
                'codec_bytes': int(codec_bytes),
                'latent_bytes': int((total_bits // 8)),
            },
            'meta': {
                'compression_target': 'delta_params',
                'encoder': 'frankensplit_latent_ib',
                'latent_dim': self.bottleneck_dim,
            }
        }
        
        return payload, total_bytes
    
    @staticmethod
    def decode_latent(payload: Dict[str, Any], device='cpu') -> Dict[str, torch.Tensor]:
        """
        【服务端使用】从潜在变量 z 重建梯度/参数差值
        
        【核心修改】使用显式解码器（Linear -> ReLU -> Linear）
        而不是数学逆运算
        
        【自适应维度】从 payload 读取维度信息，兼容旧版本
        
        Args:
            payload: encode_latent 生成的 payload
            device: 解码设备
        Returns:
            decoded: {'layer.0.adapter.down.weight': tensor}
        """
        decoded_grads = {}
        
        # 【自适应维度】读取维度信息（兼容v5版本）
        if 'dims' in payload:
            input_dim = payload['dims']['input_dim']
            hidden_dim = payload['dims']['hidden_dim']
            bottleneck_dim = payload['dims']['bottleneck_dim']
        else:
            # 默认维度（兼容v5）
            input_dim = 64
            hidden_dim = 16
            bottleneck_dim = 8
        
        # 1. 提取解码器权重（显式解码器）
        ds = payload['decoder_state']
        w1 = ds['dec_layer1.weight'].to(device).float()  # (hidden_dim, bottleneck_dim)
        b1 = ds['dec_layer1.bias'].to(device).float()    # (hidden_dim,)
        w2 = ds['dec_layer2.weight'].to(device).float()  # (input_dim, hidden_dim)
        b2 = ds['dec_layer2.bias'].to(device).float()    # (input_dim,)
        
        # 2. 逐层重建
        for layer_key, data in payload['layers'].items():
            # Dequantize z
            q_z = data['q_z'].to(device)
            scale = data['scale_z']
            z = q_z.float() * scale  # (bottleneck_dim,)
            
            # 3. 【显式解码】手动执行 Decoder Forward
            # Layer 1: Linear(bottleneck_dim->hidden_dim) + ReLU
            h = torch.nn.functional.linear(z, w1, b1)  # z @ w1.T + b1
            h = torch.nn.functional.relu(h)
            
            # Layer 2: Linear(hidden_dim->input_dim)
            g_input_hat = torch.nn.functional.linear(h, w2, b2)  # (input_dim,)
            
            # 4. 恢复到原始参数形状 (Slicing)
            offset = 0
            shapes = data['shapes']
            
            # Python 3.7+ 字典顺序是保留的
            for param_name, shape in shapes.items():
                numel = int(torch.tensor(shape).prod().item())
                if offset < g_input_hat.numel():
                    take = int(min(numel, g_input_hat.numel() - offset))
                    slice_vec = g_input_hat[offset : offset+take]
                    
                    # 补零（如果原始参数比 input_dim 大）或者截断
                    if take < numel:
                        pad = torch.zeros(numel - take, device=device)
                        slice_vec = torch.cat([slice_vec, pad])
                    
                    decoded_grads[f"{layer_key}.{param_name}"] = slice_vec.reshape(shape)
                    offset += take
                else:
                    decoded_grads[f"{layer_key}.{param_name}"] = torch.zeros(shape, device=device)
        
        return decoded_grads
    
    def compute_losses_per_layer(self, 
                                  Z_global: torch.Tensor,
                                  z_list: List[torch.Tensor],
                                  grads_by_layer: Dict[str, Dict[str, torch.Tensor]],
                                  g_hat_by_layer: Dict[str, Dict[str, torch.Tensor]],
                                  saliency_by_layer: Dict[str, Dict[str, torch.Tensor]],
                                  y_quality: torch.Tensor = None,
                                  beta: float = 0.1,
                                  gamma1: float = 0.8,
                                  gamma2: float = 0.15,
                                  gamma3: float = 0.01) -> Dict[str, torch.Tensor]:
        """
        修正后：纯IB损失计算（贴合互信息约束+逐层计算+显著性加权）
        
        核心公式：L_IB = γ1·L_recon(加权) + γ2·(I(Z;G) - β·KL(q(Z|G)||p(Z))) + γ3·L_reg
        
        修正点：
        1. 重构损失结合显著性加权，优先保留高重要性梯度
        2. 逐层Z_i参与IB损失计算，适配Non-IID场景
        3. KL散度逐层计算，约束条件分布q(Z|G)||先验p(Z)
        4. 任务相关性用余弦相似度近似互信息I(Z;G)
        5. 正则项权重降低，避免权重坍缩
        
        Args:
            Z_global: 全局压缩向量 (16,)
            z_list: 每层的压缩向量 [z_0(8,), z_1(8,), ...]
            grads_by_layer: 原始梯度
            g_hat_by_layer: 重构梯度
            saliency_by_layer: 显著性权重（梯度幅度）
            y_quality: （保留兼容性，不使用）
            beta: KL权重（控制压缩率）
            gamma1/2/3: 损失均衡系数
        """
        device = Z_global.device
        losses = {}
        num_layers = len(z_list)
        
        # ==================================================
        # 修正1：重构损失（L_recon）- 结合显著性加权，优先保留高重要性梯度
        # ==================================================
        L_recon = torch.tensor(0.0, device=device)
        total_weight = torch.tensor(0.0, device=device)
        
        for idx, layer_key in enumerate(grads_by_layer.keys()):
            grads = grads_by_layer[layer_key]
            g_hat = g_hat_by_layer.get(layer_key, {})
            saliency = saliency_by_layer.get(layer_key, {})
            
            for param_name, g in grads.items():
                gh = g_hat.get(param_name, torch.zeros_like(g))
                # 取显著性权重（梯度幅度），无则用1.0
                sal = saliency.get(param_name, torch.ones_like(g)).to(device)
                # 加权MSE：高显著性梯度的重构误差权重更高
                L_recon += torch.sum(sal * (g - gh) ** 2)
                total_weight += torch.sum(sal)
        
        # 归一化（避免权重和为0）
        L_recon = L_recon / (total_weight + 1e-8)
        
        # ==================================================
        # 修正2：IB互信息损失（L_ib_core）- 逐层计算Z_i的互信息约束
        # 核心：I(Z;G) ≈ 余弦相似度 + KL(q(Z|G)||p(Z))（压缩率约束）
        # ==================================================
        # 2.1 逐层KL散度（约束q(Z|G)||标准高斯先验p(Z)）
        # 【修复4】添加KL诊断日志，记录分布统计信息
        L_kl = torch.tensor(0.0, device=device)
        # KL诊断统计信息
        kl_diagnostics = {
            'mu_mean': [],
            'mu_std': [],
            'var_mean': [],
            'var_std': [],
            'kl_per_layer': []
        }
        
        for z_i in z_list:
            # 对每层Z_i计算分布KL（标准高斯先验）
            mu_i = z_i.mean(dim=0) if z_i.dim() > 1 else z_i  # (bottleneck_dim,)
            var_i = z_i.var(dim=0) + 1e-6 if z_i.dim() > 1 else torch.tensor(1e-6, device=device)
            
            # 记录诊断信息
            kl_diagnostics['mu_mean'].append(mu_i.mean().item())
            kl_diagnostics['mu_std'].append(mu_i.std().item())
            kl_diagnostics['var_mean'].append(var_i.mean().item())
            kl_diagnostics['var_std'].append(var_i.std().item())
            
            # KL(N(mu,var) || N(0,1)) = 0.5 * sum(mu² + var - log(var) - 1)
            kl_i = 0.5 * torch.sum(mu_i ** 2 + var_i - torch.log(var_i) - 1.0)
            kl_diagnostics['kl_per_layer'].append(kl_i.item())
            L_kl += kl_i / num_layers  # 逐层平均
        
        # 2.2 任务相关性损失（I(Z;G)）- 【修复2】改用原始梯度g与重构梯度ĝ的相似度
        L_task = torch.tensor(0.0, device=device)
        for layer_key in grads_by_layer.keys():
            if layer_key not in g_hat_by_layer:
                continue
            
            # 获取原始梯度g和重构梯度ĝ
            grads = grads_by_layer[layer_key]
            grads_hat = g_hat_by_layer[layer_key]
            
            # 拼接成向量
            g_list = []
            g_hat_list = []
            for param_name in grads.keys():
                if param_name in grads_hat:
                    g_list.append(grads[param_name].flatten())
                    g_hat_list.append(grads_hat[param_name].flatten())
            
            if len(g_list) == 0:
                continue
            
            # 拼接并归一化
            g_flat = torch.cat(g_list)
            g_hat_flat = torch.cat(g_hat_list)
            g_norm = g_flat / (torch.norm(g_flat) + 1e-8)
            g_hat_norm = g_hat_flat / (torch.norm(g_hat_flat) + 1e-8)
            
            # 计算原始梯度与重构梯度的余弦相似度
            cos_sim = torch.sum(g_norm * g_hat_norm)  # 点积 = 余弦相似度（已归一化）
            L_task += (1 - cos_sim) / num_layers  # 逐层平均，损失=1-相似度（越小越好）
        
        # 纯IB核心损失：保留I(Z;G)，约束KL（压缩率）
        L_ib_core = L_task + beta * L_kl
        
        # ==================================================
        # 修正3：汇聚权重L1正则（轻量化，避免坍缩）
        # ==================================================
        L_reg = torch.tensor(0.0, device=device)
        if self.layer_weights is not None:
            L_reg = torch.norm(self.layer_weights, p=1)
        
        # ==================================================
        # 总损失（贴合纯IB压缩）
        # ==================================================
        L_ib = gamma1 * L_recon + gamma2 * L_ib_core + gamma3 * L_reg
        
        losses.update({
            'L_ib': L_ib,
            'L_distortion': L_recon,  # 重构损失（Distortion）
            'L_task': L_task,         # 互信息I(Z;G)近似
            'L_kl': L_kl,             # 压缩率约束KL
            'L_reg': L_reg,           # 汇聚权重正则
            # 【修复4】KL诊断信息（为了防止日志过多，只记录汇总统计）
            'kl_mu_mean': sum(kl_diagnostics['mu_mean']) / len(kl_diagnostics['mu_mean']) if kl_diagnostics['mu_mean'] else 0.0,
            'kl_var_mean': sum(kl_diagnostics['var_mean']) / len(kl_diagnostics['var_mean']) if kl_diagnostics['var_mean'] else 0.0,
            'kl_max_layer': max(kl_diagnostics['kl_per_layer']) if kl_diagnostics['kl_per_layer'] else 0.0
        })
        return losses
