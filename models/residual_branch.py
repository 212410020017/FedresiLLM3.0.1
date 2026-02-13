"""
FedResLLM 残差分支（FRRAP机制）组件 - 阶段2重构版
Global Residual Branch: Federated Residual Representation Alignment and Prompting

【阶段2重构】：
1. ✅ 移除 StructuredPrompt 组件（不再构建Soft Prompt）
2. ✅ VectorQuantizer 返回离散索引（indices）
3. ✅ ResidualBranch 直接输出 indices 而非连续向量
4. ✅ 新增 lookup() 方法用于推理时解码
5. ✅ 删除 word_embeddings 依赖

技术细节：
- 使用 EMA 更新策略，避免梯度坍缩
- 改进死码重置机制
- 优化码本初始化策略（K-means++）
- 瓶颈维度：64-dim（避免高维稀疏性）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F



    
class VectorQuantizer(nn.Module):
    """
    向量量化器 - 尺度匹配版本
    """
    
    def __init__(self, codebook_size, embedding_dim, logger=None,
                 commitment_cost=0.25,
                 use_ema=True,
                 ema_decay=0.85,  # ✅ 修复Step1: 强制降低到0.85，加速码字捕获数据
                 epsilon=1e-3,
                 reset_unused=True,
                 reset_interval=50,  # ✅ 修复Step1: 提高到50步，适中频率
                 min_usage_threshold=0.001):  # ✅ 修复Step1: 提高到1e-3，更严格筛选死码
        super().__init__()
        
        self.logger = logger
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.epsilon = epsilon
        self.reset_unused = reset_unused
        self.reset_interval = reset_interval
        self.min_usage_threshold = min_usage_threshold
        
        # 码本 Embedding
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        
        # ✅ 关键修复1: 不在这里初始化，等待自适应初始化
        # 临时用小值初始化（会被覆盖）
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.01)
        
        # 自适应初始化标志
        self.register_buffer('initialized', torch.tensor(False))
        
        # EMA 参数
        if use_ema:
            self.register_buffer('ema_cluster_size', torch.zeros(codebook_size))
            self.register_buffer('ema_w', torch.zeros(codebook_size, embedding_dim))
        
        # 码本使用追踪
        if reset_unused:
            self.register_buffer('codebook_usage', torch.zeros(codebook_size))
            self.register_buffer('steps_since_reset', torch.tensor(0))
            self.register_buffer('total_usage', torch.zeros(codebook_size))
        
        self._log(f"初始化 VQ : size={codebook_size}, dim={embedding_dim}, "
                 f"ema_decay={ema_decay}, reset_interval={reset_interval}, min_threshold={min_usage_threshold}")
    
    def _log(self, msg):
        if self.logger:
            self.logger.info(f"[VectorQuantizer] {msg}")
    
    def _adaptive_initialize(self, z_flat):
        """
        ✅ 关键修复：根据Token的实际尺度初始化码本
        """
        if self.initialized:
            return
        
        with torch.no_grad():
            n_samples = z_flat.size(0)
            
            # 计算Token的统计量
            token_mean = z_flat.mean(dim=0)
            token_std = z_flat.std(dim=0).mean()  # 平均标准差
            token_norm = z_flat.norm(dim=1).mean()  # 平均L2范数
            
            self._log(f"📊 Token统计: mean_norm={token_mean.norm():.4f}, "
                     f"std={token_std:.4f}, L2_norm={token_norm:.4f}")
            
            # ✅ K-means++ 初始化（覆盖Token的分布空间）
            if n_samples >= self.codebook_size:
                init_codes = []
                
                # 第一个中心：选择接近均值的点
                distances_to_mean = (z_flat - token_mean).norm(dim=1)
                first_idx = torch.argmin(distances_to_mean)
                init_codes.append(z_flat[first_idx:first_idx+1])
                
                # 后续中心：K-means++ 加权采样
                for i in range(min(self.codebook_size - 1, 100)):  # 最多迭代100次
                    centers = torch.cat(init_codes, dim=0)
                    distances = torch.cdist(z_flat, centers).min(dim=1)[0]
                    
                    # 距离加权采样
                    probs = distances / (distances.sum() + 1e-8)
                    next_idx = torch.multinomial(probs, 1)
                    init_codes.append(z_flat[next_idx])
                    
                    if len(init_codes) >= self.codebook_size:
                        break
                
                init_codes = torch.cat(init_codes, dim=0)
                
                # 如果还不够，随机采样补充
                if init_codes.size(0) < self.codebook_size:
                    remaining = self.codebook_size - init_codes.size(0)
                    indices = torch.randperm(n_samples, device=z_flat.device)[:remaining]
                    extra_codes = z_flat[indices]
                    init_codes = torch.cat([init_codes, extra_codes], dim=0)
            else:
                # 样本不足：复制并���加大噪声
                n_repeats = (self.codebook_size // n_samples) + 1
                init_codes = z_flat.repeat(n_repeats, 1)[:self.codebook_size]
                
                # ✅ 关键：噪声尺度匹配Token的标准差
                noise = torch.randn_like(init_codes) * token_std * 0.5
                init_codes = init_codes + noise
            
            # 直接使用，不额外归一化
            self.codebook.weight.data.copy_(init_codes)
            
            # 初始化 EMA 统计量
            if self.use_ema:
                self.ema_w.data.copy_(init_codes)
                # ✅ 关键：更大的初始簇大小，避免过早坍缩
                self.ema_cluster_size.fill_(100.0)
            
            self.initialized.fill_(True)
            
            # 验证初始化质量
            codebook_mean = init_codes.mean(dim=0)
            codebook_std = init_codes.std(dim=0).mean()
            codebook_norm = init_codes.norm(dim=1).mean()
            
            self._log(f"✓ K-means++ 初始化完成:")
            self._log(f"  Token分布: L2_norm={token_norm:.4f}, std={token_std:.4f}")
            self._log(f"  码本分布: L2_norm={codebook_norm:.4f}, std={codebook_std:.4f}")
            self._log(f"  尺度匹配度: {(codebook_norm / token_norm):.2f}x")
    
    def _update_ema(self, z_flat, indices):
        """
        EMA 更新（降低衰减率，避免快速坍缩）
        """
        if not self.use_ema:
            return
        
        with torch.no_grad():
            z_flat = z_flat.detach()
            indices = indices.detach()
            
            # One-hot 编码
            encodings = F.one_hot(indices, self.codebook_size).float()
            batch_cluster_size = encodings.sum(0)
            
            # ✅ 关键：降低衰减率，让码字更快移动
            self.ema_cluster_size.mul_(self.ema_decay).add_(
                batch_cluster_size, alpha=1 - self.ema_decay
            )
            
            # Laplace 平滑
            n = self.ema_cluster_size.sum()
            cluster_size_smoothed = (
                (self.ema_cluster_size + self.epsilon) /
                (n + self.codebook_size * self.epsilon) * n
            )
            
            # 更新码字向量
            dw = encodings.t() @ z_flat
            self.ema_w.mul_(self.ema_decay).add_(dw, alpha=1 - self.ema_decay)
            
            # 计算新码本
            self.codebook.weight.data.copy_(
                self.ema_w / cluster_size_smoothed.unsqueeze(1)
            )
    
    def _reset_dead_codes(self, z_flat, indices):
        """
        激进的死码重置
        """
        if not self.reset_unused:
            return
        
        self.steps_since_reset += 1
        
        with torch.no_grad():
            z_flat = z_flat.detach()
            indices = indices.detach()
            
            # 统计使用情况
            unique_indices, counts = torch.unique(indices, return_counts=True)
            self.codebook_usage.zero_()
            self.codebook_usage[unique_indices] = counts.float()
            self.total_usage[unique_indices] += counts.float()
            
            # ✅ 非常频繁的检查
            if self.steps_since_reset >= self.reset_interval:
                total_samples = indices.numel()
                usage_ratio = self.codebook_usage / (total_samples + 1e-8)
                
                # 识别死码
                dead_mask = usage_ratio < self.min_usage_threshold
                n_dead = dead_mask.sum().item()
                
                if n_dead > 0:
                    # ✅ 从当前批次采样，保证多样性
                    n_replace = min(n_dead, z_flat.size(0))

                    if z_flat.size(0) >= n_replace:
                        # 随机采样
                        perm = torch.randperm(z_flat.size(0), device=z_flat.device)[:n_replace]
                        new_codes = z_flat[perm].clone()
                    else:
                        new_codes = z_flat[:n_replace].clone()

                    # ✅ 修复Step1: 显著增大噪声（3倍标准差），确保跳出原聚类中心
                    token_std = z_flat.std()
                    noise_scale = token_std * 3.0  # ✅ 从1.5倍增加到3.0倍
                    noise = torch.randn_like(new_codes) * noise_scale
                    new_codes = new_codes + noise

                    # 更新死码
                    dead_indices = torch.where(dead_mask)[0][:n_replace]
                    # self.codebook.weight[dead_indices] = new_codes#
                    new_codes = new_codes.to(self.codebook.weight.dtype) # 显式转为 FP32
                    self.codebook.weight[dead_indices] = new_codes

                    # 更新 EMA
                    if self.use_ema:
                        self.ema_w[dead_indices] = new_codes
                        # ✅ 给新码字大的初始簇大小
                        self.ema_cluster_size[dead_indices] = 100.0
                    
                    self.total_usage[dead_indices] = 0
                    
                    self._log(f"⚠️  重置 {n_dead}/{self.codebook_size} 死码 "
                             f"(noise_scale={noise_scale:.4f})")
                
                # 重置计数
                self.steps_since_reset.zero_()
                self.codebook_usage.zero_()
    
    def forward(self, z):
        """
        向量量化前向传播

        返回:
            z_q: 量化后的向量（带Straight-Through梯度）
            indices: 离散索引 [batch*seq, ] (LongTensor)
            commit_loss: Commitment损失
            codebook_loss: Codebook损失
        """
        original_shape = z.shape
        z_flat = z.reshape(-1, z.shape[-1])

        # 自适应初始化
        if not self.initialized:
            self._adaptive_initialize(z_flat)

        # 计算距离
        distances = torch.cdist(z_flat, self.codebook.weight)
        indices = torch.argmin(distances, dim=1)

        # 量化
        z_q_flat = self.codebook(indices)
        z_q = z_q_flat.view(original_shape)

        # 计算利用率
        unique_codes = torch.unique(indices).numel()
        utilization = unique_codes / self.codebook_size * 100

        # 训练时更新
        if self.training:
            if self.use_ema:
                self._update_ema(z_flat, indices)
                self._reset_dead_codes(z_flat, indices)
                commit_loss = F.mse_loss(z, z_q.detach()) * self.commitment_cost
                codebook_loss = torch.tensor(0.0, device=z.device)
            else:
                commit_loss = F.mse_loss(z, z_q.detach()) * self.commitment_cost
                codebook_loss = F.mse_loss(z_q, z.detach())
        else:
            commit_loss = torch.tensor(0.0, device=z.device)
            codebook_loss = torch.tensor(0.0, device=z.device)

        # Straight-Through
        z_q = z + (z_q - z).detach()

        # 日志
        self._log(f"✓ VQ: 利用率={utilization:.1f}%, commit={commit_loss:.4f}, codebook={codebook_loss:.4f}")

        # 【关键修改】返回indices作为第二个返回值
        return z_q, indices, commit_loss, codebook_loss


class ResidualEncoder(nn.Module):
    """
    残差编码器 - CNN + 重叠切片版本

    ✅ 修复:
    1. 使用 CNN 替代 Linear，增强局部特征提取
    2. 实施 Overlapping Patching (50% 重叠)
    3. Tanh 激活约束输出范围，避免数值漂移
    """

    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        self.patch_len = args.patch_len
        self.d_model = args.d_model
        self.mask_rate = 0.0  # 禁用 masking

        # ✅ 修复: 使用 1D 卷积网络替代 Linear（增强版）
        # 输入: [batch, 1, patch_len] -> 输出: [batch, d_model, 1]
        hidden_dim = args.d_model // 2

        self.feature_embedding = nn.Sequential(
            # 第一层卷积：扩展通道 + 局部特征
            nn.Conv1d(in_channels=1, out_channels=hidden_dim,
                     kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),

            # 第二层卷积：进一步特征提取
            nn.Conv1d(in_channels=hidden_dim, out_channels=args.d_model,
                     kernel_size=3, padding=1),
            nn.BatchNorm1d(args.d_model),
            nn.ReLU(),  # ✅ 使用 ReLU 而非 Tanh，避免过度压缩

            # 第三层卷积：细化特征
            nn.Conv1d(in_channels=args.d_model, out_channels=args.d_model,
                     kernel_size=3, padding=1),
            nn.BatchNorm1d(args.d_model)
        )

        # 全局平均池化（将序列维度压缩）
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # ✅ 修复Step2: 大幅削弱位置编码（0.02→0.002），防止位置信息主导
        # 目的：迫使VQ关注波形形状而非时间位置
        max_patches = 200  # 最大支持200个patch
        self.position_embedding = nn.Parameter(
            torch.randn(1, max_patches, args.d_model) * 0.002  # ✅ 从0.02缩小10倍
        )

        # 降低 dropout
        self.ts_embed_dropout = nn.Dropout(0.05)

        self._log(f"初始化残差编码器 [CNN版]: patch_len={args.patch_len}, "
                 f"d_model={args.d_model}, 重叠切片=50%")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualEncoder] " + msg)
    
    def generate_patches(self, x_inp, seq_len, stride, mask):
        """
        将残差序列分割为patches（重叠切片版）

        ✅ 修复: 实施 50% 重叠切片，保持时序连续性
        """
        # ✅ 修复: 强制使用 50% 重叠
        if stride == self.patch_len:
            actual_stride = self.patch_len // 2
            self._log(f"⚠️  强制启用重叠切片: stride {stride}-> {actual_stride}")
        else:
            actual_stride = stride

        # 计算padding
        if seq_len <= self.patch_len:
            ts_pad_num = self.patch_len - seq_len
        else:
            if seq_len % actual_stride == 0:
                ts_pad_num = 0
            else:
                ts_pad_num = (seq_len // actual_stride) * actual_stride + self.patch_len - seq_len

        # Padding
        ts_padding = nn.ReplicationPad1d((0, ts_pad_num))
        x_inp = ts_padding(x_inp)
        mask = ts_padding(mask)

        # Unfold成patches（使用实际stride）
        x_inp = x_inp.unfold(dimension=-1, size=self.patch_len, step=actual_stride)
        mask = mask.unfold(dimension=-1, size=self.patch_len, step=actual_stride)

        b, f, p, h = x_inp.shape
        # x_inp: [batch, features, num_patches, patch_len]
        x_inp = x_inp.reshape(b * f, p, h)  # [batch*features, num_patches, patch_len]

        # ✅ 修复: CNN 特征提取
        # 调整形状以适配 Conv1d: [batch*features*num_patches, 1, patch_len]
        x_inp_cnn = x_inp.reshape(b * f * p, 1, h)

        # 通过 CNN: [batch*features*num_patches, d_model, patch_len]
        x_features = self.feature_embedding(x_inp_cnn)

        # 全局池化: [batch*features*num_patches, d_model, 1]
        x_pooled = self.global_pool(x_features).squeeze(-1)

        # 重塑回: [batch*features, num_patches, d_model]
        x_embed = x_pooled.reshape(b * f, p, self.d_model)

        # ✅ 修复: 添加位置编码
        if p <= self.position_embedding.size(1):
            pos_emb = self.position_embedding[:, :p, :]
            x_embed = x_embed + pos_emb
        else:
            # 如果超出最大长度，使用插值
            pos_emb = F.interpolate(
                self.position_embedding.transpose(1, 2),
                size=p,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
            x_embed = x_embed + pos_emb

        # ✅ 修复: 训练时添加噪声，打破对称性并增强多样性
        if self.training:
            # ✅ 关键修复：增加噪声强度
            noise_scale = 0.05  # 从 0.01 增加到 0.05
            noise = torch.randn_like(x_embed) * noise_scale
            x_embed = x_embed + noise

            # ✅ 新增：添加随机缩放，增加方差
            scale = 1.0 + torch.randn(x_embed.size(0), 1, 1, device=x_embed.device) * 0.1
            x_embed = x_embed * scale
        else:
            # ✅ 关键修复：推理时也添加小噪声，保持Token多样性
            noise_scale = 0.02  # 推理时使用更小的噪声
            noise = torch.randn_like(x_embed) * noise_scale
            x_embed = x_embed + noise

        self._log(f"✓ Patching [CNN+重叠]: input=[{b*f},{seq_len}] -> patches=[{b*f},{p},{self.d_model}], stride={actual_stride}")

        return self.ts_embed_dropout(x_embed), f
    
    def normalize_residual(self, residual_inp, mask):
        """
        残差归一化
        """
        means = torch.sum(residual_inp, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        residual_inp = residual_inp - means
        residual_inp = residual_inp.masked_fill(mask == 0, 0)

        stdev = torch.sqrt(torch.sum(residual_inp * residual_inp, dim=1) /
                          torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()

        # Clamp 防止除零
        stdev = torch.clamp(stdev, min=1e-3)
        residual_norm = residual_inp / stdev

        self._log("✓ 归一化: mean={:.4f}, std={:.4f}".format(
            means.mean().item(), stdev.mean().item()))

        return residual_norm, means, stdev


class ResidualBranch(nn.Module):
    """
    完整的残差分支管线（FRRAP机制）- 阶段2重构版

    【阶段2重构变更】：
    1. ✅ 删除 StructuredPrompt 组件（不再构建Soft Prompt）
    2. ✅ 删除 word_embeddings 参数依赖
    3. ✅ forward 方法直接返回 indices（离散索引）
    4. ✅ 新增 lookup() 方法用于推理时解码

    包含：
    1. 残差编码（Patching + CNN Embedding）
    2. 瓶颈向量量化对齐（Bottleneck VQ Alignment）
    3. 【删除】结构化提示构建（已移除）
    """

    def __init__(self, args, logger=None):
        """
        【阶段2重构】初始化残差分支

        参数:
            args: 配置参数
            logger: 日志记录器（可选）

        注意：已删除 word_embeddings 参数
        """
        super().__init__()
        self.args = args
        self.logger = logger

        # 瓶颈维度
        self.vq_dim = 64  # 低维瓶颈，避免高维空间稀疏性

        # 1组件初始化
        self.residual_encoder = ResidualEncoder(args, logger)

        # 2投影层 - 降维到瓶颈空间
        self.encoder_projector = nn.Sequential(
            nn.Linear(args.d_model, self.vq_dim * 4),
            nn.LayerNorm(self.vq_dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(self.vq_dim * 4, self.vq_dim * 2),
            nn.LayerNorm(self.vq_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(self.vq_dim * 2, self.vq_dim)
        )

        # 3VQ参数优化
        self.quantizer = VectorQuantizer(
            codebook_size=getattr(args, 'codebook_size', 128),
            embedding_dim=self.vq_dim,
            commitment_cost=0.25,
            use_ema=True,
            ema_decay=0.85,
            reset_interval=50,
            min_usage_threshold=0.001,
            logger=logger
        )

        # 4投影层 - 升维回原空间（保留用于可视化/调试）
        self.decoder_projector = nn.Sequential(
            nn.Linear(self.vq_dim, self.vq_dim * 2),
            nn.LayerNorm(self.vq_dim * 2),
            nn.GELU(),
            nn.Dropout(0.05),

            nn.Linear(self.vq_dim * 2, self.vq_dim * 4),
            nn.LayerNorm(self.vq_dim * 4),
            nn.GELU(),
            nn.Dropout(0.05),

            nn.Linear(self.vq_dim * 4, args.d_model)
        )

        self._log("✓ 残差分支初始化完成 [阶段2重构版: 输出离散Indices]")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualBranch] " + msg)

    def lookup(self, indices):
        """
        【新增方法】反查码本：将离散索引转换回向量

        输入:
            indices: [batch, seq_len] 离散索引 (LongTensor)

        输出:
            vectors: [batch, seq_len, vq_dim] 码本向量
        """
        return self.quantizer.codebook(indices)

    def forward(self, residual_inp, mask, seq_len, stride):
        """
        【重构版】残差分支前向传播：输出离散索引

        输入:
            residual_inp: [batch, seq_len, channels] 残差序列
            mask: [batch, seq_len, channels] 掩码
            seq_len: 序列长度
            stride: Patching步长

        输出:
            indices: [batch*channels, num_patches] 离散索引 (LongTensor)
            means: [batch, 1, channels] 均值
            stdev: [batch, 1, channels] 标准差
            n_vars: 变量数量
            vq_losses: (commit_loss, codebook_loss) VQ损失元组
        """
        self._log("开始前向传播: input={}".format(tuple(residual_inp.shape)))

        # Step 1: 归一化残差
        residual_norm, means, stdev = self.residual_encoder.normalize_residual(
            residual_inp, mask)

        # Step 2: Patching + Embedding
        residual_norm = residual_norm.transpose(1, 2)
        mask = mask.transpose(1, 2)

        residual_tokens, n_vars = self.residual_encoder.generate_patches(
            residual_norm, seq_len, stride, mask)

        # ============ 诊断3: Patch Embedding 分析 ============
        with torch.no_grad():
            tokens_flat = residual_tokens.reshape(-1, residual_tokens.shape[-1])
            
            # 计算token间的距离和相似度
            if tokens_flat.size(0) > 200:
                sample_idx = torch.randperm(tokens_flat.size(0))[:200]
                tokens_sample = tokens_flat[sample_idx]
            else:
                tokens_sample = tokens_flat
            
            # 欧氏距离
            distances = torch.cdist(tokens_sample, tokens_sample)
            off_diag_dist = distances[~torch.eye(distances.size(0), dtype=torch.bool, device=distances.device)]
            
            # 余弦相似度
            tokens_norm = F.normalize(tokens_sample, p=2, dim=1)
            similarity_tokens = tokens_norm @ tokens_norm.t()
            off_diag_sim = similarity_tokens[~torch.eye(similarity_tokens.size(0), dtype=torch.bool, device=similarity_tokens.device)]
            
            # Token的方差
            token_variance = tokens_flat.var(dim=0).mean()
            
            self._log("=" * 80)
            self._log("📊 诊断3: Patch Embedding 分析")
            self._log(f"  Token统计: mean={tokens_flat.mean():.6f}, std={tokens_flat.std():.6f}")
            self._log(f"  Token范围: min={tokens_flat.min():.6f}, max={tokens_flat.max():.6f}")
            self._log(f"  Token L2 norm: mean={tokens_flat.norm(dim=1).mean():.4f}, "
                     f"std={tokens_flat.norm(dim=1).std():.4f}")
            self._log(f"  维度方差: mean={token_variance:.6f}")
            self._log(f"  Token间欧氏距离: mean={off_diag_dist.mean():.4f}, std={off_diag_dist.std():.4f}")
            self._log(f"  Token间余弦相似度: mean={off_diag_sim.mean():.4f}, std={off_diag_sim.std():.4f}")
            
            if off_diag_sim.mean() > 0.95:
                self._log(f"  ⚠️⚠️⚠️ 严重: Patch Token ��度相似! 相似度={off_diag_sim.mean():.4f}")
            
            # 打印前5个token的前10维
            self._log(f"  前5个token示例 (前10维):")
            for i in range(min(5, tokens_flat.size(0))):
                self._log(f"    Token {i}: {tokens_flat[i, :10].tolist()}")

        # ✅ Step 3: 降维投影 (d_model -> vq_dim)
        residual_tokens_low = self.encoder_projector(residual_tokens)

        # ============ 诊断3.5: 瓶颈空间分析 ============
        with torch.no_grad():
            tokens_low_flat = residual_tokens_low.reshape(-1, residual_tokens_low.shape[-1])

            if tokens_low_flat.size(0) > 200:
                sample_idx = torch.randperm(tokens_low_flat.size(0))[:200]
                tokens_low_sample = tokens_low_flat[sample_idx]
            else:
                tokens_low_sample = tokens_low_flat

            # 低维空间的相似度
            tokens_low_norm = F.normalize(tokens_low_sample, p=2, dim=1)
            similarity_low = tokens_low_norm @ tokens_low_norm.t()
            off_diag_sim_low = similarity_low[~torch.eye(similarity_low.size(0), dtype=torch.bool, device=similarity_low.device)]

            self._log("=" * 80)
            self._log("📊 诊断3.5: 瓶颈空间分析 (低维: {}维)".format(self.vq_dim))
            self._log(f"  低维Token统计: mean={tokens_low_flat.mean():.6f}, std={tokens_low_flat.std():.6f}")
            self._log(f"  低维Token范围: min={tokens_low_flat.min():.6f}, max={tokens_low_flat.max():.6f}")
            self._log(f"  低维L2 norm: mean={tokens_low_flat.norm(dim=1).mean():.4f}")
            self._log(f"  低维余弦相似度: mean={off_diag_sim_low.mean():.4f}, std={off_diag_sim_low.std():.4f}")

        # ✅ Step 4: 在低维空间进行向量量化
        # 注意：quantizer 返回 (z_q, indices, commit_loss, codebook_loss)
        # 我们不需要 z_q，只需要 indices
        _, indices, commit_loss, codebook_loss = self.quantizer(residual_tokens_low)

        # 【阶段2关键变更】不再调用 prompt_builder，直接返回 indices
        # indices shape: [batch*channels*num_patches]
        # 需要reshape为 [batch*channels, num_patches]
        batch_channels = residual_tokens.shape[0]
        num_patches = residual_tokens.shape[1]
        indices = indices.view(batch_channels, num_patches)

        self._log(f"✓ 前向完成: indices shape={tuple(indices.shape)}, dtype={indices.dtype}")

        return indices, means, stdev, n_vars, (commit_loss, codebook_loss)

    def get_global_parameters(self):
        """返回全局参数（参与联邦聚合）"""
        return self.state_dict()