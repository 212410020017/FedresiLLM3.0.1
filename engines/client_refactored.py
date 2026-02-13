"""
FedResLLM 客户端训练引擎（完全修复版）

修复内容：
1. ✅ 删除重复分解（train_one_batch中）
2. ✅ 使用模型内部计算的损失
3. ✅ 统一训练逻辑
"""

import torch
import torch.nn as nn
import warnings
import numpy as np
from copy import deepcopy

from models.fedres_llm import FedResLLM
from utils.metrics import metric
from utils.memory_utils import MemoryOptimizer

warnings.filterwarnings('ignore')


class FedResLLMClient:
    """
    FedResLLM 客户端训练引擎
    
    功能：
    1. 本地训练（双分支独立优化）
    2. 验证和测试
    3. 显存管理
    4. 与服务器通信（上传/下载参数）
    """
    
    def __init__(self, args):
        self.args = args
        self.data_id = args.data_id + '_' + str(args.seq_len) + '_'
        self.logger = args.logger
        
        # 显存优化器
        self.memory_optimizer = MemoryOptimizer(args.device, self.logger)
        self.memory_optimizer.setup_memory_efficient_mode()
        
        self._log("="*60)
        self._log("初始化客户端: {}".format(self.data_id))
        self._log("="*60)
        
        # 初始化模型
        self.memory_optimizer.monitor.print_memory_summary("模型初始化前 ")
        
        self.model = FedResLLM(args, self.logger).to(args.device)
        
        self.memory_optimizer.monitor.print_memory_summary("模型初始化后 ")
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 优化器（分别为两个分支）
        self._setup_optimizers()
        
        # 数据加载器（延迟设置）
        self.train_loader = None
        self.valid_loader = None
        self.test_loaders = []
        
        self.train_batches = 0
        self.train_iter = None
        self.seen_batches = 0
        
        # 本地状态（趋势适配器）
        self.local_state = None
        
        self._log("✓ 客户端初始化完成")
        self._log("="*60)
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[Client-{}] {}".format(self.data_id, msg))
    
    def _setup_optimizers(self):
        """设置独立优化器"""
        # 非残差分支优化器（仅本地参数）
        self.optimizer_non_residual = torch.optim.AdamW(
            self.model.non_residual_branch.get_parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        self.scheduler_non_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_non_residual, T_max=20, eta_min=1e-6)
        
        # 残差分支优化器（全局参数）
        residual_params = list(self.model.residual_branch.parameters())
        if self.model.prediction_head is not None:
            residual_params += list(self.model.prediction_head.parameters())
        
        self.optimizer_residual = torch.optim.AdamW(
            residual_params,
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        self.scheduler_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_residual, T_max=20, eta_min=1e-6)
        
        self._log("✓ 优化器设置:")
        self._log("  - 非残差分支: AdamW(lr={})".format(self.args.learning_rate))
        self._log("  - 残差分支: AdamW(lr={})".format(self.args.learning_rate))
        
    def train_one_batch(self, global_state=None):
        """
        ✅ 训练一个batch（修复版）
        
        修复内容：
        1. 删除外部分解
        2. 使用模型内部计算的损失
        
        输入:
            global_state: 服务器下发的全局参数
        
        输出:
            total_loss: 总损失
            global_state: 更新后的全局参数
        """
        # 获取数据
        if self.seen_batches % self.train_batches == 0:
            self.train_iter = iter(self.train_loader)
        
        batch = next(self.train_iter)
        batch_x, batch_y = batch
        batch_x = batch_x.float().to(self.args.device)
        batch_y = batch_y.float().to(self.args.device)
        
        self._log("")
        self._log("-"*60)
        self._log("训练 Batch {}/{}: input={}, target={}".format(
            self.seen_batches + 1, self.train_batches,
            tuple(batch_x.shape), tuple(batch_y.shape)))
        
        # 显存检查
        self.memory_optimizer.monitor.print_memory_summary("训练前 ")
        
        # 加载全局参数
        if global_state is not None:
            self.model.load_global_state(global_state)
        
        # 设置训练模式
        self.model.train()
        self.model.frozen_llm.eval()  # LLM始终eval
        
        # ✅ 前向传播（模型��部会分解）
        try:
            predictions, losses = self.model(batch_x, batch_y, mode='train')
        except RuntimeError as e:
            if "out of memory" in str(e):
                self.memory_optimizer.diagnose_oom(str(e))
                self.memory_optimizer.clear_cache()
                raise
            else:
                raise
        
        # ✅ 使用模型返回的损失
        trend_loss = losses['trend_loss']
        residual_loss = losses['residual_loss']  # ✅ 直接使用
        vq_commit_loss = losses['vq_commit']
        vq_codebook_loss = losses['vq_codebook']
        
        self._log("损失详情:")
        self._log("  - 趋势损失: {:.6f}".format(trend_loss.item()))
        self._log("  - 残差损失: {:.6f}".format(residual_loss.item()))
        self._log("  - VQ承诺损失: {:.6f}".format(vq_commit_loss.item()))
        self._log("  - VQ码本损失: {:.6f}".format(vq_codebook_loss.item()))
        
        # VQ总损失
        vq_alpha = getattr(self.args, 'vq_alpha', 1.0)
        vq_beta = getattr(self.args, 'vq_beta', 1.0)
        vq_lambda = getattr(self.args, 'vq_lambda', 0.1)
        vq_loss_total = vq_lambda * (vq_alpha * vq_codebook_loss + vq_beta * vq_commit_loss)
        
        # ========== 双分支独立优化 ==========
        
        # Step 1: 优化残差分支
        self.optimizer_residual.zero_grad()
        residual_total_loss = residual_loss + vq_loss_total
        residual_total_loss.backward(retain_graph=True)  # 保留图用于趋势分支
        
        if self.args.clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.residual_branch.parameters(), self.args.clip)
            if self.model.prediction_head is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.prediction_head.parameters(), self.args.clip)
        
        self.optimizer_residual.step()
        
        # Step 2: 优化非残差分支
        self.optimizer_non_residual.zero_grad()
        trend_loss.backward()
        
        if self.args.clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.non_residual_branch.parameters(), self.args.clip)
        
        self.optimizer_non_residual.step()
        
        # 总损失（用于监控）
        total_loss = trend_loss.item() + residual_total_loss.item()
        
        self._log("✓ 优化完成: total_loss={:.6f}".format(total_loss))
        
        # 显存检查
        self.memory_optimizer.monitor.print_memory_summary("训练后 ")
        self.memory_optimizer.clear_cache()
        
        # 更新计数
        self.seen_batches += 1
        
        # 返回全局参数
        global_state = self.model.get_global_state()
        
        return total_loss, global_state
    
    def set_data_loaders(self, train_loader, valid_loader, test_loaders):
        """设置数据加载器"""
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loaders = test_loaders
        self.train_batches = len(train_loader)
        self.seen_batches = 0
        
        self._log("✓ 数据加载器设置完成:")
        self._log("  - 训练batches: {}".format(self.train_batches))
        self._log("  - 验证batches: {}".format(len(valid_loader)))
        self._log("  - 测试数据集数量: {}".format(len(test_loaders)))
    
    def validate(self):
        """
        ✅ 验证（修复版）
        
        修复：直接使用模型预测，不需要外部分解
        """
        if self.valid_loader is None:
            self._log("警告: 验证数据加载器未设置")
            return None
        
        self.model.eval()
        val_preds, val_trues = [], []
        
        with torch.no_grad():
            for batch_x, batch_y in self.valid_loader:
                batch_x = batch_x.float().to(self.args.device)
                batch_y = batch_y.float().to(self.args.device)
                
                # ✅ 直接调用模型
                predictions, _ = self.model(batch_x, batch_y, mode='inference')
                
                # 使用combined预测
                val_preds.append(predictions['combined'].cpu())
                val_trues.append(batch_y.cpu())
        
        val_preds = torch.cat(val_preds, 0).numpy()
        val_trues = torch.cat(val_trues, 0).numpy()
        
        mae, mse, rmse, mape, mspe = metric(val_preds, val_trues)
        
        self._log("验证结果: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(mae, mse, rmse))
        
        return {'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe}
    
    def test(self):
        """
        ✅ 测试（修复版）
        
        返回所有测试数据集的结果
        """
        if not self.test_loaders:
            self._log("警告: 测试数据加载器未设置")
            return []
        
        self.model.eval()
        all_results = []
        
        for idx, test_loader in enumerate(self.test_loaders):
            test_preds, test_trues = [], []
            
            with torch.no_grad():
                for batch_x, batch_y in test_loader:
                    batch_x = batch_x.float().to(self.args.device)
                    batch_y = batch_y.float().to(self.args.device)
                    
                    # ✅ 直接调用模型
                    predictions, _ = self.model(batch_x, batch_y, mode='inference')
                    
                    test_preds.append(predictions['combined'].cpu())
                    test_trues.append(batch_y.cpu())
            
            test_preds = torch.cat(test_preds, 0).numpy()
            test_trues = torch.cat(test_trues, 0).numpy()
            
            mae, mse, rmse, mape, mspe = metric(test_preds, test_trues)
            
            result = {
                'dataset_idx': idx,
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'mspe': mspe
            }
            
            all_results.append(result)
            
            self._log("测试集{}: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(
                idx, mae, mse, rmse))
        
        return all_results
    
    def step_schedulers(self):
        """更新学习率调度器"""
        self.scheduler_non_residual.step()
        self.scheduler_residual.step()
        
        lr_non_residual = self.scheduler_non_residual.get_last_lr()[0]
        lr_residual = self.scheduler_residual.get_last_lr()[0]
        
        self._log("学习率更新: 非残差={:.6f}, 残差={:.6f}".format(
            lr_non_residual, lr_residual))
    
    def get_model_state(self):
        """获取完整模型状态（用于保存检查点）"""
        return {
            'model_state_dict': self.model.state_dict(),
            'optimizer_non_residual': self.optimizer_non_residual.state_dict(),
            'optimizer_residual': self.optimizer_residual.state_dict(),
            'scheduler_non_residual': self.scheduler_non_residual.state_dict(),
            'scheduler_residual': self.scheduler_residual.state_dict(),
        }
    
    def load_model_state(self, state):
        """加载模型状态"""
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer_non_residual.load_state_dict(state['optimizer_non_residual'])
        self.optimizer_residual.load_state_dict(state['optimizer_residual'])
        self.scheduler_non_residual.load_state_dict(state['scheduler_non_residual'])
        self.scheduler_residual.load_state_dict(state['scheduler_residual'])
        
        self._log("✓ 模型状态加载完成")
    
    def get_global_params(self):
        """获取全局参数（用于联邦聚合）"""
        return self.model.get_global_state()
    
    def get_local_params(self):
        """获取本地参数（不聚合）"""
        return self.model.get_local_state()
    
    def load_global_params(self, global_state):
        """加载全局参数"""
        self.model.load_global_state(global_state)
        self._log("✓ 全局参数加载完成")
    
    def load_local_params(self, local_state):
        """加载本地参数"""
        self.model.load_local_state(local_state)
        self._log("✓ 本地参数加载完成")