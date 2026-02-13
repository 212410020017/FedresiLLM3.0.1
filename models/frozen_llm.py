"""
FedResLLM 冻结LLM骨干网络组件 - 重构版
Frozen LLM Backbone: 支持离散Token生成 + LoRA微调

功能：
1. 加载预训练GPT2模型（使用标准GPT2LMHeadModel）
2. 扩展词表：添加时序VQ Token和特殊Token
3. 统计对齐初始化：用预训练词向量的分布初始化新Token
4. 注入LoRA：实现参数高效微调
5. 支持Token生成：返回logits而非hidden_states
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType
import transformers
transformers.logging.set_verbosity_error()


class FrozenLLMBackbone(nn.Module):
    """
    重构后的LLM骨干：离散Token生成 + LoRA微调

    设计原理：
    - 扩展词表：添加时序VQ Token（<VQ_0>, <VQ_1>, ...）
    - 统计对齐初始化：用预训练词向量的均值和协方差初始化新Token
    - LoRA微调：仅训练低秩适配器，避免灾难性遗忘
    - Token生成：输出logits用于CrossEntropyLoss训练
    """

    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger

        # 加载预训练模型和tokenizer
        self._log("🔧 加载预训练模型: {}".format(args.model_path))
        self.tokenizer = GPT2Tokenizer.from_pretrained(args.model_path)
        self.backbone = GPT2LMHeadModel.from_pretrained(args.model_path)

        # 设置pad_token（GPT2默认没有）
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 获取模型配置
        config = self.backbone.config
        self.d_model = config.n_embd
        self.nhead = config.n_head

        # 【关键步骤1】扩展词表：添加VQ Token和特殊Token
        self._extend_vocabulary()

        # 【关键步骤2】统计对齐初始化：用预训练词向量的分布初始化新Token
        self._initialize_new_tokens_with_statistics()

        # 【关键步骤3】注入LoRA（如果启用）
        if getattr(args, 'use_lora', True):
            self._inject_lora()

        # 验证参数状态
        self._verify_parameters()

        self._log("✓ 重构LLM初始化完成 [支持离散Token生成 + LoRA微调]")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[FrozenLLM] " + msg)
        else:
            print("[FrozenLLM] " + msg)

    def _extend_vocabulary(self):
        """
        扩展词表：添加VQ Token和特殊Token
        """
        codebook_size = getattr(self.args, 'codebook_size', 128)

        # 构建VQ Token列表：<VQ_0>, <VQ_1>, ..., <VQ_N-1>
        vq_tokens = [f"<VQ_{i}>" for i in range(codebook_size)]

        # 添加特殊Token
        special_tokens = ['<TS_START>', '<TS_END>']

        # 添加到tokenizer
        num_added_vq = self.tokenizer.add_tokens(vq_tokens)
        num_added_special = self.tokenizer.add_special_tokens(
            {'additional_special_tokens': special_tokens}
        )

        # 记录原始词表长度
        self.original_vocab_size = len(self.tokenizer) - num_added_vq - num_added_special

        # 扩展模型的embedding层
        self.backbone.resize_token_embeddings(len(self.tokenizer))

        self._log(f"✓ 词表扩展完成:")
        self._log(f"  原始词表: {self.original_vocab_size}")
        self._log(f"  添加VQ Token: {num_added_vq} (<VQ_0> ~ <VQ_{codebook_size-1}>)")
        self._log(f"  添加特殊Token: {num_added_special} (<TS_START>, <TS_END>)")
        self._log(f"  新词表大小: {len(self.tokenizer)}")

    def _initialize_new_tokens_with_statistics(self):
        """
        【核心迁移点】统计对齐初始化

        原理（参考 OthersVQ/models/qwen4ts.py Line 134-148）：
        - 不随机初始化新Token，而是用预训练词向量的统计分布
        - 计算原词向量的均值μ和协方差Σ
        - 从多元高斯分布 N(μ, Σ) 采样新Token的初始向量
        - 这能让LLM认为时序Token是"某种语言"，加速收敛
        """
        with torch.no_grad():
            # 获取embedding权重
            embedding_weight = self.backbone.get_input_embeddings().weight

            # 提取原始预训练词向量（不包括新添加的Token）
            original_embeddings = embedding_weight[:self.original_vocab_size]

            # 计算统计量
            mu = torch.mean(original_embeddings, dim=0)  # [d_model]
            n = original_embeddings.size(0)

            # 计算协方差矩阵：Σ = (X - μ)^T (X - μ) / n
            centered = original_embeddings - mu
            sigma = (centered.T @ centered) / n  # [d_model, d_model]

            # 添加小的正则化项，确保协方差矩阵可逆
            sigma = sigma + 1e-5 * torch.eye(sigma.size(0), device=sigma.device)

            self._log(f"📊 预训练词向量统计:")
            self._log(f"  均值范数: {mu.norm():.4f}")
            self._log(f"  协方差迹: {sigma.trace():.4f}")

            # 创建多元高斯分布
            try:
                dist = torch.distributions.multivariate_normal.MultivariateNormal(
                    mu, covariance_matrix=sigma
                )

                # 采样新Token的初始向量
                num_new_tokens = len(self.tokenizer) - self.original_vocab_size
                new_token_embeddings = torch.stack(
                    [dist.sample() for _ in range(num_new_tokens)], dim=0
                )

                # 赋值到embedding层
                embedding_weight[self.original_vocab_size:] = new_token_embeddings

                # 同步到lm_head（权重共享）
                self.backbone.lm_head.weight.data = embedding_weight.data

                self._log(f"✓ 统计对齐初始化完成:")
                self._log(f"  新Token数量: {num_new_tokens}")
                self._log(f"  新Token均值范数: {new_token_embeddings.mean(dim=0).norm():.4f}")
                self._log(f"  新Token标准差: {new_token_embeddings.std():.4f}")

            except Exception as e:
                self._log(f"⚠️ 多元高斯采样失败，使用简化初始化: {e}")
                # 降级方案：使用均值 + 小噪声
                num_new_tokens = len(self.tokenizer) - self.original_vocab_size
                noise = torch.randn(num_new_tokens, mu.size(0), device=mu.device) * original_embeddings.std()
                new_token_embeddings = mu.unsqueeze(0) + noise
                embedding_weight[self.original_vocab_size:] = new_token_embeddings
                self.backbone.lm_head.weight.data = embedding_weight.data

    def _inject_lora(self):
        """
        注入LoRA适配器

        配置：
        - r=8: 低秩矩阵的秩
        - lora_alpha=32: 缩放因子
        - lora_dropout=0.1: Dropout率
        - target_modules: 目标模块（GPT2的注意力层）
        """
        self._log("🔧 注入LoRA适配器...")

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=getattr(self.args, 'lora_r', 8),
            lora_alpha=getattr(self.args, 'lora_alpha', 32),
            lora_dropout=getattr(self.args, 'lora_dropout', 0.1),
            bias="none",
            target_modules=["c_attn", "c_proj"]  # GPT2的注意力模块
        )

        self.backbone = get_peft_model(self.backbone, lora_config)

        self._log("✓ LoRA注入完成")
        self.backbone.print_trainable_parameters()

    def _verify_parameters(self):
        """验证参数状态"""
        trainable = 0
        frozen = 0

        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable += param.numel()
            else:
                frozen += param.numel()

        total = trainable + frozen

        self._log("📊 参数统计:")
        self._log(f"  可训练参数: {trainable:,} ({trainable/total*100:.2f}%)")
        self._log(f"  冻结参数: {frozen:,} ({frozen/total*100:.2f}%)")

    def forward(self, input_ids, attention_mask=None):
        """
        前向传播（返回logits用于Token生成）

        输入:
            input_ids: [batch, seq_len] Token索引序列
            attention_mask: [batch, seq_len] 注意力掩码

        输出:
            outputs: ModelOutput对象，包含logits等
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        return outputs

    def generate(self, input_ids, attention_mask=None, **kwargs):
        """
        生成方法（用于推理阶段）

        输入:
            input_ids: [batch, seq_len] 输入Token序列
            attention_mask: [batch, seq_len] 注意力掩码
            **kwargs: 其他生成参数（max_length, temperature等）

        输出:
            generated_ids: [batch, generated_len] 生成的Token序列
        """
        return self.backbone.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )

    def get_word_embeddings(self):
        """获取词嵌入权重（用于初始化）"""
        return self.backbone.get_input_embeddings().weight.clone().detach()

    def get_vq_token_ids(self):
        """获取VQ Token的ID范围"""
        codebook_size = getattr(self.args, 'codebook_size', 128)
        vq_token_ids = [
            self.tokenizer.convert_tokens_to_ids(f"<VQ_{i}>")
            for i in range(codebook_size)
        ]
        return vq_token_ids

    def get_special_token_ids(self):
        """获取特殊Token的ID"""
        return {
            'ts_start': self.tokenizer.convert_tokens_to_ids('<TS_START>'),
            'ts_end': self.tokenizer.convert_tokens_to_ids('<TS_END>'),
            'pad': self.tokenizer.pad_token_id,
            'eos': self.tokenizer.eos_token_id
        }


class PredictionHead(nn.Module):
    """
    预测头组件（论文3.3.2节：Prediction Projection）
    
    功能：
    - 将LLM隐藏状态投影到时间序列预测
    - Denormalize恢复原始尺度
    """
    
    def __init__(self, d_model, token_num, max_backcast_len, max_forecast_len, 
                 dec_head_dropout=0.1, logger=None):
        super().__init__()
        self.logger = logger
        self.d_model = d_model
        self.token_num = token_num
        self.max_backcast_len = max_backcast_len
        self.max_forecast_len = max_forecast_len
        
        # Flatten + Linear投影
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(d_model * token_num, max_backcast_len + max_forecast_len)
        self.dropout = nn.Dropout(dec_head_dropout)
        
        self._log("初始化预测头: token_num={}, output_len={}".format(
            token_num, max_backcast_len + max_forecast_len))
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[PredictionHead] " + msg)
    
    def forward(self, x_enc, means, stdev, n_vars, rescale=True, add_mean=True):
        """
        预测头前向传播 + Denormalize
        
        输入:
            x_enc: [batch*channels, seq_len, d_model] LLM输出
            means: [batch, 1, channels] 均值
            stdev: [batch, 1, channels] 标准差
            n_vars: 变量数量
            rescale: 是否恢复尺度
            add_mean: 是否加回均值
        
        输出:
            predictions: [batch, pred_len, channels] 最终预测
        """
        bs = x_enc.shape[0] // n_vars
        
        # Reshape: [batch*channels, seq_len, d_model] -> [batch, channels, d_model, seq_len]
        x_dec = torch.reshape(x_enc, (bs, n_vars, x_enc.shape[-2], x_enc.shape[-1]))
        x_dec = x_dec.permute(0, 1, 3, 2)  # [batch, channels, d_model, seq_len]
        
        # Flatten + Linear
        x_dec = self.flatten(x_dec)  # [batch, channels, d_model*seq_len]
        x_out = self.linear(x_dec)   # [batch, channels, total_len]
        x_out = self.dropout(x_out)
        x_out = x_out.transpose(2, 1)  # [batch, total_len, channels]
        
        # Denormalize
        if rescale:
            x_out = x_out * stdev.repeat(1, x_out.shape[1], 1)
            if add_mean:
                x_out = x_out + means.repeat(1, x_out.shape[1], 1)
        
        self._log("✓ 预测投影: enc={} -> pred={}, rescale={}, add_mean={}".format(
            tuple(x_enc.shape), tuple(x_out.shape), rescale, add_mean))
        
        return x_out

