"""
FedResLLM 主模型（重构版 - 阶段3）
整合非残差分支和残差分支，实现双分支独立架构

【阶段3重构】：
1. ✅ 训练范式：从回归切换为自回归生成（CrossEntropyLoss）
2. ✅ 推理范式：使用 LLM.generate() 生成离散Token序列
3. ✅ 解码器：PatchDecoder 替代 PredictionHead
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_residual_branch import NonResidualBranch
from models.residual_branch import ResidualBranch
from models.frozen_llm import FrozenLLMBackbone


class FedResLLM(nn.Module):
    """
    FedResLLM 完整模型（阶段3重构版）

    组件：
    1. NonResidualBranch: 本地趋势建模（不聚合）
    2. ResidualBranch: 全局残差对齐（聚合）- 输出离散索引
    3. FrozenLLM: 冻结骨干（支持LoRA微调）
    4. PatchDecoder: 轻量级解码器（将VQ向量还原为残差Patch）
    """

    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger

        # 初始化冻结LLM骨干
        self._log("="*60)
        self._log("初始化 FedResLLM 模型 [阶段3: 自回归生成范式]")
        self._log("="*60)

        self.frozen_llm = FrozenLLMBackbone(args, logger)

        # 更新d_model
        args.d_model = self.frozen_llm.d_model

        # 初始化非残差分支（本地参数）
        self.non_residual_branch = NonResidualBranch(args, logger)

        # 【阶段2修正】初始化残差分支（全局参数）- 不再需要 word_embeddings
        self.residual_branch = ResidualBranch(args, logger)

        # 【阶段3变更】PatchDecoder 替代 PredictionHead
        # 将 VQ 向量（vq_dim=64）投影回 patch_len
        self.patch_decoder = nn.Sequential(
            nn.Linear(self.residual_branch.vq_dim, args.d_model),
            nn.LayerNorm(args.d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(args.d_model, args.patch_len)
        )

        self._log(f"✓ PatchDecoder 初始化: vq_dim={self.residual_branch.vq_dim} -> patch_len={args.patch_len}")

        # 标记本地参数前缀
        self._local_prefixes = ('non_residual_branch.',)

        self._log("="*60)
        self._log("✓ FedResLLM 初始化完成")
        self._print_architecture()
        self._log("="*60)
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[FedResLLM] " + msg)
    
    def _print_architecture(self):
        """打印模型架构信息"""
        try:
            def count_params(module):
                count = 0
                for p in module.parameters():
                    try:
                        if p.numel() > 0:
                            count += p.numel()
                    except:
                        pass
                return count

            total_params = count_params(self)
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad and p.numel() > 0)
            frozen_params = total_params - trainable_params

            self._log("模型架构:")
            self._log("  - 非残差分支: {:,} 参数 [本地，不聚合]".format(
                count_params(self.non_residual_branch)))
            self._log("  - 残差分支: {:,} 参数 [全局，聚合]".format(
                count_params(self.residual_branch)))
            self._log("  - 冻结LLM: {:,} 参数 [冻结，不训练]".format(
                count_params(self.frozen_llm)))

            if total_params > 0:
                self._log("  - 总参数: {:,}".format(total_params))
                self._log("  - 可训练: {:,} ({:.2f}%)".format(
                    trainable_params, trainable_params/total_params*100))
                self._log("  - 冻结: {:,} ({:.2f}%)".format(
                    frozen_params, frozen_params/total_params*100))
        except Exception as e:
            self._log(f"  - 参数统计: 将在首次前向传播后完成")
    
    def decompose_input(self, batch_x, batch_y=None):
        """
        ✅ 修复：统一分解逻辑，推理时扩展序列避免边界效应
        
        输入:
            batch_x: [batch, seq_len, channels] 输入序列
            batch_y: [batch, pred_len, channels] 未来序列（可选）
        
        输出:
            trend_series, trend_future, residual_series, residual_future
        """
        self._log("开始序列分解: input={}, future={}".format(
            tuple(batch_x.shape), tuple(batch_y.shape) if batch_y is not None else None))
        
        if batch_y is not None:
            # ✅ 训练/验证模式：拼接完整序列分解
            full_series = torch.cat([batch_x, batch_y], dim=1)
            trend_full, residual_full = self.non_residual_branch.extract_trend(full_series)
            
            trend_series = trend_full[:, :batch_x.shape[1], :]
            trend_future = trend_full[:, batch_x.shape[1]:, :]
            residual_series = residual_full[:, :batch_x.shape[1], :]
            residual_future = residual_full[:, batch_x.shape[1]:, :]
            
            self._log("✓ 训练模式分解: trend_series={}, trend_future={}, "
                     "residual_series={}, residual_future={}".format(
                tuple(trend_series.shape), tuple(trend_future.shape),
                tuple(residual_series.shape), tuple(residual_future.shape)))
            
            return trend_series, trend_future, residual_series, residual_future
        else:
            # ✅ 推理模式：扩展序列后分解（避免边界效应）
            pred_len = self.args.pred_len
            last_vals = batch_x[:, -1:, :].repeat(1, pred_len, 1)
            extended_series = torch.cat([batch_x, last_vals], dim=1)
            
            # 分解扩展后的序列
            trend_full, residual_full = self.non_residual_branch.extract_trend(extended_series)
            
            # 只使用历史部分
            trend_series = trend_full[:, :batch_x.shape[1], :]
            residual_series = residual_full[:, :batch_x.shape[1], :]
            
            self._log("✓ 推理模式分解（扩展）: trend_series={}, residual_series={}".format(
                tuple(trend_series.shape), tuple(residual_series.shape)))
            
            return trend_series, None, residual_series, None
    
    def forward_non_residual_branch(self, batch_x, trend_series):
        """非残差分支前向"""
        self._log("→ 非残差分支前向...")
        trend_pred, _ = self.non_residual_branch(batch_x, trend_series)
        return trend_pred

    def forward(self, batch_x, batch_y=None, mask=None, mode='train'):
        """
        【阶段3重构】完整前向传播：自回归生成范式

        训练模式 (mode='train'):
            1. 分解输入 -> 趋势 + 残差
            2. ResidualBranch -> VQ离散索引
            3. 构建输入序列: [<TS_START>] + VQ_Token_IDs
            4. LLM前向 -> 计算CrossEntropyLoss
            5. 合并损失: trend_loss + lm_loss + vq_losses

        推理模式 (mode='predict'):
            1. 分解输入 -> 趋势 + 残差
            2. 构建Prompt: [<TS_START>]
            3. LLM.generate() -> 生成Token序列
            4. 解码: Token IDs -> VQ indices -> VQ vectors -> Patches -> 残差序列
            5. 反归一化 + 合并: Trend + Residual
        """
        self._log("")
        self._log("="*60)
        self._log("前向传播开始 [mode={}]".format(mode))
        self._log("="*60)

        if mode == 'train':
            return self._forward_train(batch_x, batch_y, mask)
        else:
            return self._forward_predict(batch_x, mask)

    def _forward_train(self, batch_x, batch_y, mask):
        """
        【阶段3】训练模式：自回归生成 + CrossEntropyLoss
        """
        # Step 1: 统一分解
        # batch_y 在训练时必须是真实的未来数据 (Ground Truth)
        if batch_y is None:
            # 防御性编程：如果未提供 batch_y，则无法进行自回归训练
            raise ValueError("Training mode requires batch_y (future ground truth).")

        trend_series, trend_future, residual_series, residual_future = \
            self.decompose_input(batch_x, batch_y)

        # Step 2: 处理掩码
        # 确保 mask 覆盖整个序列 (历史 + 未来)
        if mask is None:
            b, t, n = batch_x.shape
            mask_series = torch.ones((b, t, n)).to(self.args.device)
        else:
            mask_series = mask

        # 为未来数据创建全 1 的 mask (假设未来数据都是有效的 Ground Truth)
        b, pred_len, n = residual_future.shape
        mask_future = torch.ones((b, pred_len, n)).to(self.args.device)
        
        # 拼接 Mask: [batch, seq_len + pred_len, channels]
        mask_total = torch.cat([mask_series, mask_future], dim=1)

        # Step 3: 非残差分支（趋势）- 仅基于历史预测未来
        # 注意：这里只用 batch_x 和 trend_series，因为趋势模型不能看到未来
        # with torch.no_grad():
        #     trend_pred_detached, _ = self.non_residual_branch(batch_x, trend_series)
        trend_pred_grad, _ = self.non_residual_branch(batch_x, trend_series)
        # 2. 立即计算 Trend Loss
        trend_loss = self.non_residual_branch.compute_loss(
            trend_pred_grad, trend_future)
        
        # 3. 生成 Detached 副本 (用于返回 predictions，不携带计算图，节省显存)
        trend_pred_detached = trend_pred_grad.detach()

        # Step 4: 【关键修改】拼接历史和未来残差，送入 Residual Branch
        # 我们需要将整个序列转化为 VQ Token，以便作为 LLM 的 Input 和 Label
        self._log("→ 残差分支前向（获取完整VQ索引：历史+未来）...")
        
        # 拼接残差: [batch, seq_len + pred_len, channels]
        residual_total = torch.cat([residual_series, residual_future], dim=1)
        residual_inp_masked = residual_total.masked_fill(mask_total == 0, 0)
        
        # 计算总长度
        total_len = self.args.seq_len + self.args.pred_len
        
        # 获取完整的 VQ 索引序列
        # vq_indices shape: [batch*channels, num_total_patches]
        vq_indices, means, stdev, n_vars, vq_losses = self.residual_branch(
            residual_inp_masked, mask_total, total_len, self.args.stride)
        
        # 检查VQ构建的Decoder输出是否合理（仅用于Debug）
        print(f"Debug Info: vq_indices: {vq_indices}, vq_losses: {vq_losses}")

        self._log(f"  VQ索引 shape: {tuple(vq_indices.shape)} (包含历史和未来)")

        # Step 5: 将VQ索引映射到LLM词表空间
        vq_token_ids = torch.tensor(
            self.frozen_llm.get_vq_token_ids(),
            device=vq_indices.device
        )
        
        # 映射: [batch*channels, num_total_patches]
        # 注意：这里需要确保 vq_indices 是 Long 类型
        input_ids = vq_token_ids[vq_indices.long()]
        
        # Step 6: 构建输入序列：[<TS_START>] + VQ_Token_IDs
        special_tokens = self.frozen_llm.get_special_token_ids()
        ts_start_id = special_tokens['ts_start']
        
        batch_size = input_ids.shape[0] # batch * channels
        ts_start_tokens = torch.full(
            (batch_size, 1),
            ts_start_id,
            dtype=torch.long,
            device=input_ids.device
        )
        
        # 最终输入: [<TS_START>, H1, H2, ..., F1, F2, ...]
        input_ids_with_start = torch.cat([ts_start_tokens, input_ids], dim=1)
        print(f"input_ids_with_start: {input_ids_with_start}")

        self._log(f"  输入序列 shape: {tuple(input_ids_with_start.shape)}")

        # Step 7: 构建 labels
        # 自回归训练中，labels 通常就是 input_ids
        # HuggingFace 模型内部会自动处理 shift (input[0:-1] vs label[1:])
        labels = input_ids_with_start.clone()

        # Step 8: LLM前向传播
        self._log("→ LLM前向传播（自回归生成训练）...")
        outputs = self.frozen_llm(
            input_ids=input_ids_with_start,
            attention_mask=None, # GPT2 是 Causal 的，不需要 Padding mask (除非有 pad token)
        )

        print(f"outputs: {outputs}")
        # 手动计算 CrossEntropyLoss
        # 目的：确保只计算针对 VQ Token 的预测损失
        logits = outputs.logits  # [batch, seq_len+1, vocab_size]

        # Shift: 用 t 预测 t+1
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # 计算交叉熵损失
        lm_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100
        )

        self._log(f"  LM Loss: {lm_loss.item():.6f}")

        # Step 9: 趋势损失 (保持原有逻辑)
        # 趋势分支只训练预测未来的能力
        # trend_pred_grad, _ = self.non_residual_branch(batch_x, trend_series)
        # trend_loss = self.non_residual_branch.compute_loss(
        #     trend_pred_grad, trend_future)

        # Step 10: 【可选】监控解码质量 (仅用于Debug，不参与反向传播)
        # 这里我们只解码未来部分的 VQ 索引来看看
        # 计算历史部分的 patch 数量
        # num_hist_patches = (self.args.seq_len + self.args.patch_len - 1) // self.args.patch_len
        # # 取出未来部分的 indices
        # future_indices = vq_indices[:, num_hist_patches:]
        
        # 注意：解码时使用的 means/stdev 应该是针对未来部分反归一化还是整体？
        # ResidualBranch 的归一化是基于输入整体的。
        # 这里为了简单展示，我们跳过这步详细解码，或者您可以选择仅解码未来部分。
        # 这里的 predictions 主要是为了可视化和指标计算
        
        predictions = {
            # 'combined': combined_pred, # 训练阶段通常不需要计算完整的 combined 预测值
            'trend': trend_pred_detached, # 用于外部分析
            # 'residual': ... 
        }

        # Step 11: 损失聚合
        losses = {
            'trend_loss': trend_loss,
            'lm_loss': lm_loss,
            'vq_commit': vq_losses[0],
            'vq_codebook': vq_losses[1]
        }

        self._log("✓ 损失: trend={:.6f}, lm={:.6f}, vq_commit={:.6f}, vq_codebook={:.6f}".format(
            trend_loss.item(), lm_loss.item(),
            vq_losses[0].item(), vq_losses[1].item()))

        self._log("="*60)
        self._log("训练前向传播完成")
        self._log("="*60)
        self._log("")

        return predictions, losses
    

    def _forward_predict(self, batch_x, mask):
        """
        【阶段3】推理模式：自回归生成 + 解码
        """
        # Step 1: 分解输入
        trend_series, _, residual_series, _ = self.decompose_input(batch_x, None)

        # Step 2: 生成掩码
        if mask is None:
            b, t, n = batch_x.shape
            mask = torch.ones((b, t, n)).to(self.args.device)

        # Step 3: 非残差分支（趋势预测）
        trend_pred, _ = self.non_residual_branch(batch_x, trend_series)

        # Step 4: 残差分支 -> 获取统计信息 和 历史VQ索引
        self._log("→ 残差分支前向（获取统计信息）...")
        residual_inp_masked = residual_series.masked_fill(mask == 0, 0)
        
        # vq_indices: [batch*channels, history_patches] -> 这是历史数据的VQ索引
        vq_indices, means, stdev, n_vars, vq_losses = self.residual_branch(
            residual_inp_masked, mask, self.args.seq_len, self.args.stride)

        # Step 5: 【关键】自回归生成
        self._log("→ 自回归生成Token序列...")

        # 准备特殊Token ID
        special_tokens = self.frozen_llm.get_special_token_ids()
        ts_start_id = special_tokens['ts_start']

        # 1. 获取 VQ Token ID 映射表 (例如: 0->50257, 1->50258...)
        vq_token_ids_map = torch.tensor(
            self.frozen_llm.get_vq_token_ids(),
            device=self.args.device
        )

        # 2. 将历史数据的 VQ 索引映射为 LLM 的 Token ID
        # vq_indices shape: [batch*channels, history_patches]
        history_token_ids = vq_token_ids_map[vq_indices.long()]

        # 3. 构建包含历史信息的 Prompt: [<TS_START>] + [History Tokens]
        batch_size = vq_indices.shape[0]  # batch*channels
        start_tokens = torch.full(
            (batch_size, 1),
            ts_start_id,
            dtype=torch.long,
            device=self.args.device
        )
        
        # 拼接: 让LLM看到历史，它才能预测未来
        prompt_ids = torch.cat([start_tokens, history_token_ids], dim=1)

        self._log(f"  Prompt shape: {tuple(prompt_ids.shape)} (含历史上下文)")

        # 计算需要生成的Token数量
        num_patches_needed = (self.args.pred_len + self.args.patch_len - 1) // self.args.patch_len

        self._log(f"  生成参数: pred_len={self.args.pred_len}, patch_len={self.args.patch_len}, "
                 f"num_patches={num_patches_needed}")

        # 调用LLM.generate()
        # generated_full_sequence 包含: [Prompt部分 + 新生成部分]
        generated_full_sequence = self.frozen_llm.generate(
            input_ids=prompt_ids,
            max_new_tokens=num_patches_needed,
            do_sample=True,          # ✅ 开启采样，增加多样性
            top_k=50,                # ✅ 限制采样范围，防止离谱结果
            top_p=0.95,              # Nucleus Sampling
            temperature=1.0,         
            repetition_penalty=1.0,  # 如果仍有重复，可尝试设为 1.1
            pad_token_id=special_tokens['pad']
        )

        self._log(f"  生成完整序列 shape: {tuple(generated_full_sequence.shape)}")

        # Step 6: 截取新生成的Token（去掉 Prompt 部分）
        input_length = prompt_ids.shape[1]
        generated_new_ids = generated_full_sequence[:, input_length:]
        
        # print(f"DEBUG: First generated token IDs: {generated_new_ids[0]}")

        # Step 7: 【关键】解码：Token IDs -> 残差序列
        # 需要将 Token ID (50xxx) 还原为 VQ 索引 (0-127)
        vq_start_id = vq_token_ids_map[0]
        generated_vq_indices = generated_new_ids - vq_start_id
        
        # 钳位以防万一（处理可能的越界）
        generated_vq_indices = torch.clamp(generated_vq_indices, 0, len(vq_token_ids_map) - 1)
        print(f"预测出来的残差VQ索引generated_vq_indices: {generated_vq_indices}")
        
        residual_pred_slice = self._decode_vq_to_residual(
            generated_vq_indices, means, stdev, n_vars)
        print(f"预测出来的残差切片residual_pred_slice: {residual_pred_slice}")
        
        # Step 8: 合并预测
        f_dim = -1 if self.args.features == 'MS' else 0
        trend_pred_slice = trend_pred[:, :self.args.pred_len, f_dim:]
        combined_pred = trend_pred_slice + residual_pred_slice

        self._log("✓ 预测合并: trend={} + residual={} = combined={}".format(
            tuple(trend_pred_slice.shape), tuple(residual_pred_slice.shape),
            tuple(combined_pred.shape)))

        predictions = {
            'combined': combined_pred,
            'trend': trend_pred_slice,
            'residual': residual_pred_slice
        }

        self._log("="*60)
        self._log("推理前向传播完成")
        self._log("="*60)
        self._log("")

        return predictions, None

    def _decode_vq_to_residual(self, vq_token_ids, means, stdev, n_vars):
        """
        【阶段3新增】解码：VQ Token IDs -> 残差序列

        流程:
            1. Token IDs -> VQ indices (减去offset)
            2. VQ indices -> VQ vectors (lookup codebook)
            3. VQ vectors -> Patches (PatchDecoder)
            4. Patches -> 残差序列 (reshape + 反归一化)

        输入:
            vq_token_ids: [batch*channels, num_patches] Token IDs
            means: [batch, 1, channels] 均值
            stdev: [batch, 1, channels] 标准差
            n_vars: 变量数量

        输出:
            residual_pred: [batch, pred_len, channels] 残差预测
        """
        self._log("→ 解码VQ Token序列...")

        # Step 1: Token IDs -> VQ indices
        vq_token_ids_list = self.frozen_llm.get_vq_token_ids()
        vq_token_start_id = vq_token_ids_list[0]
        print(f"Debug Info: vq_token_ids_list: {vq_token_ids_list}, vq_token_start_id: {vq_token_start_id}")
        # 将Token IDs映射回VQ索引 [0, codebook_size-1]

        print(f"vq_token_ids大模型输出的tokenID: {vq_token_ids}")
        
        # vq_indices = vq_token_ids - vq_token_start_id
        vq_indices = vq_token_ids
        # print(f"vq_indices: {vq_indices}")  
        # 裁剪到有效范围（防止生成无效Token）
        # vq_indices = torch.clamp(vq_indices, 0, len(vq_token_ids_list) - 1)
        print(f"vq_indices: {vq_indices}")  
        self._log(f"  VQ索引 shape: {tuple(vq_indices.shape)}, range: [{vq_indices.min()}, {vq_indices.max()}]")

        # Step 2: VQ indices -> VQ vectors (lookup codebook)
        vq_vectors = self.residual_branch.lookup(vq_indices)  # [batch*channels, num_patches, vq_dim]

        self._log(f"  VQ向量 shape: {tuple(vq_vectors.shape)}")

        # Step 3: VQ vectors -> Patches (PatchDecoder)
        patches = self.patch_decoder(vq_vectors)  # [batch*channels, num_patches, patch_len]

        self._log(f"  Patches shape: {tuple(patches.shape)}")

        # Step 4: Patches -> 残差序列
        # Reshape: [batch*channels, num_patches, patch_len] -> [batch, channels, num_patches*patch_len]
        batch_size = means.shape[0]
        channels = means.shape[2]

        patches_reshaped = patches.view(batch_size, channels, -1)  # [batch, channels, seq_len]

        # 转置: [batch, channels, seq_len] -> [batch, seq_len, channels]
        residual_norm = patches_reshaped.transpose(1, 2)

        # 截取到pred_len
        residual_norm = residual_norm[:, :self.args.pred_len, :]

        # Step 5: 反归一化
        residual_pred = residual_norm * stdev + means
        print(residual_pred)
        self._log(f"  残差预测 shape: {tuple(residual_pred.shape)}")

        # Step 6: 提取目标维度
        f_dim = -1 if self.args.features == 'MS' else 0
        residual_pred_slice = residual_pred[..., f_dim:]

        print(f"residual_pred_slice: {residual_pred_slice}")  
        return residual_pred_slice

    def get_global_state(self):
        """获取全局参数"""
        state = self.state_dict()
        return {k: v for k, v in state.items() if not k.startswith(self._local_prefixes)}

    def get_local_state(self):
        """获取本地参数"""
        state = self.state_dict()
        return {k: v for k, v in state.items() if k.startswith(self._local_prefixes)}

    def load_global_state(self, global_state):
        """加载全局参数"""
        if global_state is None:
            return
        current = self.state_dict()
        for k, v in global_state.items():
            if k in current and not k.startswith(self._local_prefixes):
                current[k] = v
        self.load_state_dict(current)

    def load_local_state(self, local_state):
        """加载本地参数"""
        if local_state is None:
            return
        current = self.state_dict()
        for k, v in local_state.items():
            if k in current and k.startswith(self._local_prefixes):
                current[k] = v
        self.load_state_dict(current)