"""
残差分支单独训练 - ETTh1数据集 (阶段3重构版)

【阶段3适配】：
1. ✅ 新增 LoRA 参数配置
2. ✅ 新增 LM Loss 权重配置
3. ✅ 适配新的损失返回格式（lm_loss 替代 residual_loss）
4. ✅ 优化器只更新 requires_grad=True 的参数
5. ✅ 添加梯度裁剪和监控指标
"""

import os
import sys
import random
import torch
import torch.nn as nn
import numpy as np
import argparse
import configparser
from tqdm import tqdm
import logging

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.fedres_llm import FedResLLM
from data_provider.data_factory import data_provider
from utils.logger import get_logger
from utils.metrics import metric


def create_quiet_logger(log_dir, name, log_filename):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)
    return logger


def print_residual_branch_debug_info(model, batch_x, batch_y, args, step=0):
    """
    【调试工具】打印残差分支的详细信息

    用于诊断：
    1. VQ码本利用率
    2. 残差预测质量
    3. Token生成分布
    4. 梯度流动情况
    """
    print("\n" + "="*80)
    print(f"【残差分支调试信息】Step {step}".center(80))
    print("="*80)

    model.eval()
    with torch.no_grad():
        # 获取残差分支输出
        trend_series, trend_future, residual_series, residual_future = \
            model.decompose_input(batch_x, batch_y)

        # 生成掩码
        b, t, n = batch_x.shape
        mask = torch.ones((b, t, n)).to(args.device)

        # 残差分支前向
        residual_inp_masked = residual_series.masked_fill(mask == 0, 0)
        vq_indices, means, stdev, n_vars, vq_losses = model.residual_branch(
            residual_inp_masked, mask, args.seq_len, args.stride)

        # 1. VQ码本利用率分析
        print("\n【1. VQ码本利用率】")
        print("-" * 80)
        unique_indices = torch.unique(vq_indices)
        utilization = len(unique_indices) / args.codebook_size * 100
        print(f"  使用的码字数: {len(unique_indices)}/{args.codebook_size} ({utilization:.2f}%)")

        # 统计每个码字的使用频率
        indices_flat = vq_indices.flatten().cpu().numpy()
        unique, counts = np.unique(indices_flat, return_counts=True)
        top_5_idx = np.argsort(counts)[-5:][::-1]
        print(f"  最常用的5个码字:")
        for i, idx in enumerate(top_5_idx):
            code_id = unique[idx]
            count = counts[idx]
            freq = count / len(indices_flat) * 100
            print(f"    #{i+1}: 码字{code_id} 使用{count}次 ({freq:.2f}%)")

        # 2. 残差统计
        print("\n【2. 残差统计】")
        print("-" * 80)
        print(f"  残差范围: [{residual_series.min():.4f}, {residual_series.max():.4f}]")
        print(f"  残差均值: {residual_series.mean():.4f}")
        print(f"  残差标准差: {residual_series.std():.4f}")
        print(f"  归一化均值: {means.mean():.4f}")
        print(f"  归一化标准差: {stdev.mean():.4f}")

        # 3. VQ损失分析
        print("\n【3. VQ损失】")
        print("-" * 80)
        print(f"  Commit Loss: {vq_losses[0].item():.6f}")
        print(f"  Codebook Loss: {vq_losses[1].item():.6f}")

        # 4. Token生成分布
        print("\n【4. Token生成分布】")
        print("-" * 80)
        vq_token_ids = torch.tensor(
            model.frozen_llm.get_vq_token_ids(),
            device=vq_indices.device
        )
        input_ids = vq_token_ids[vq_indices]
        print(f"  Token ID范围: [{input_ids.min()}, {input_ids.max()}]")
        print(f"  Token序列长度: {input_ids.shape}")

        # 5. 预测质量（如果有ground truth）
        if batch_y is not None:
            print("\n【5. 预测质量】")
            print("-" * 80)

            # 解码残差预测
            residual_pred = model._decode_vq_to_residual(
                vq_indices, means, stdev, n_vars)

            # 计算残差MSE
            f_dim = -1 if args.features == 'MS' else 0
            residual_true = residual_future[:, :args.pred_len, f_dim:]
            residual_mse = torch.mean((residual_pred - residual_true) ** 2).item()
            residual_mae = torch.mean(torch.abs(residual_pred - residual_true)).item()

            print(f"  残差预测 MSE: {residual_mse:.6f}")
            print(f"  残差预测 MAE: {residual_mae:.6f}")
            print(f"  残差预测范围: [{residual_pred.min():.4f}, {residual_pred.max():.4f}]")
            print(f"  残差真值范围: [{residual_true.min():.4f}, {residual_true.max():.4f}]")

    print("\n" + "="*80)
    model.train()


def print_gradient_info(model, args):
    """
    【调试工具】打印梯度信息
    """
    print("\n【梯度信息】")
    print("-" * 80)

    # 统计各模块的梯度
    grad_stats = {}

    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.norm().item()

            # 按模块分类
            if 'residual_branch' in name:
                module = 'ResidualBranch'
            elif 'patch_decoder' in name:
                module = 'PatchDecoder'
            elif 'lora' in name.lower():
                module = 'LoRA'
            else:
                module = 'Other'

            if module not in grad_stats:
                grad_stats[module] = []
            grad_stats[module].append(grad_norm)

    # 打印统计
    for module, norms in grad_stats.items():
        avg_norm = np.mean(norms)
        max_norm = np.max(norms)
        print(f"  {module:20s}: avg={avg_norm:.6f}, max={max_norm:.6f}, count={len(norms)}")

    print("-" * 80)


def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2036)
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/residual_only_phase3')
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2')
    parser.add_argument('--lm_layer_num', type=int, default=6)
    parser.add_argument('--lm_ft_type', type=str, default='freeze')
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--mask_rate', type=float, default=0.25)
    parser.add_argument('--max_backcast_len', type=int, default=0)
    parser.add_argument('--max_forecast_len', type=int, default=96)
    parser.add_argument('--ts_embed_dropout', type=float, default=0.05)
    parser.add_argument('--dec_head_dropout', type=float, default=0.1)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dynamic_prompt', type=int, default=0)
    parser.add_argument('--num_tokens', type=int, default=100)
    parser.add_argument('--topk', type=int, default=12)
    parser.add_argument('--local_batches', type=str, default='set')
    parser.add_argument('--trend_kernel', type=int, default=25)

    # 【阶段3新增】VQ 参数
    parser.add_argument('--codebook_size', type=int, default=128,
                        help='VQ codebook size (must match tokenizer extension)')
    parser.add_argument('--vq_alpha', type=float, default=1.0,
                        help='VQ codebook loss weight')
    parser.add_argument('--vq_beta', type=float, default=0.25,
                        help='VQ commit loss weight')
    parser.add_argument('--vq_lambda', type=float, default=1.0,
                        help='Overall VQ loss weight')

    # 【阶段3新增】LoRA 参数
    parser.add_argument('--lora_r', type=int, default=8,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=32,
                        help='LoRA alpha (scaling factor)')
    parser.add_argument('--lora_dropout', type=float, default=0.1,
                        help='LoRA dropout rate')

    # 【阶段3新增】损失权重
    parser.add_argument('--trend_loss_weight', type=float, default=1.0,
                        help='Trend loss weight')
    parser.add_argument('--lm_loss_weight', type=float, default=1.0,
                        help='Language model loss weight (for autoregressive generation)')

    # 训练参数
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=1.0,
                        help='Gradient clipping max norm')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)

    # 【调试参数】
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode with detailed residual branch monitoring')
    parser.add_argument('--debug_interval', type=int, default=100,
                        help='Print debug info every N steps')
    parser.add_argument('--print_grad', action='store_true',
                        help='Print gradient information')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--percent', type=int, default=100)

    args = parser.parse_args()

    # 读取配置
    config = configparser.ConfigParser()
    if os.path.exists('data_configs/ETTh1.conf'):
        config.read('data_configs/ETTh1.conf')
        data_config = config['config']
        args.data_path = data_config['data_path']
        args.data_reader = data_config['data_reader']
        args.data_id = data_config['data_id']
        args.features = data_config['features']
        args.seq_len = int(data_config['seq_len'])
        args.stride = int(data_config['stride'])
        args.batch_size = int(data_config.get('batch_size', args.batch_size))
    else:
        args.data_path = 'dataset/ETT-small/ETTh1.csv'
        args.data_reader = 'ETTh'
        args.data_id = 'ETTh1'
        args.features = 'M'
        args.seq_len = 96
        args.stride = 16

    args.data = 'ETTh1'
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    args.model_path = 'gpt2_local' if os.path.exists('gpt2_local') else 'gpt2'
    args.d_model = 768

    # 【阶段3】打印关键配置
    print("\n" + "="*80)
    print("阶段3配置 - 自回归生成范式".center(80))
    print("="*80)
    print(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"VQ: codebook_size={args.codebook_size}, alpha={args.vq_alpha}, beta={args.vq_beta}")
    print(f"Loss Weights: trend={args.trend_loss_weight}, lm={args.lm_loss_weight}, vq={args.vq_lambda}")
    print(f"Training: lr={args.learning_rate}, clip={args.clip}, batch_size={args.batch_size}")
    print("="*80 + "\n")

    return args


def evaluate_residual_only(model, data_loader, args):
    """
    【阶段3】评估残差分支（自回归生成模式）

    使用 mode='predict' 调用模型，获取自回归生成的残差预测
    """
    model.eval()
    all_preds, all_trues = [], []

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)

            # 【阶段3】使用 predict 模式（自回归生成）
            # 返回格式：predictions (dict), None
            predictions, _ = model(batch_x, batch_y, mode='predict')

            # 【阶段3】从字典中提取残差预测
            # predictions = {'combined', 'trend', 'residual'}
            residual_pred = predictions['residual']
            all_preds.append(residual_pred.cpu())

            # 获取真值残差（保持一致性）
            full_series = torch.cat([batch_x, batch_y], dim=1)
            _, residual_full = model.non_residual_branch.extract_trend(
                full_series,
                kernel_size=args.trend_kernel
            )
            # 提取未来部分的残差作为真值
            residual_y = residual_full[:, args.seq_len:, :]
            all_trues.append(residual_y.cpu())

    all_preds = torch.cat(all_preds, 0).numpy()
    all_trues = torch.cat(all_trues, 0).numpy()

    return metric(all_preds, all_trues)


def main():
    print("\n" + "="*80)
    print("【阶段3】残差分支训练 - 自回归生成范式".center(80))
    print("="*80 + "\n")

    args = create_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint, exist_ok=True)
    args.logger = create_quiet_logger(args.checkpoint, 'residual_only_phase3', f'train_s{args.seed}.log')

    args.logger.info("="*80)
    args.logger.info("【阶段3】残差分支训练配置 - 自回归生成范式")
    args.logger.info("-"*80)
    args.logger.info(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    args.logger.info(f"VQ: codebook={args.codebook_size}, alpha={args.vq_alpha}, beta={args.vq_beta}, lambda={args.vq_lambda}")
    args.logger.info(f"Loss Weights: trend={args.trend_loss_weight}, lm={args.lm_loss_weight}")
    args.logger.info(f"Training: lr={args.learning_rate}, clip={args.clip}, batch_size={args.batch_size}")
    args.logger.info(f"Data: seq_len={args.seq_len}, pred_len={args.pred_len}, patch_len={args.patch_len}")
    args.logger.info("="*80)
    
    # 初始化模型
    print("初始化模型...")
    model = FedResLLM(args, args.logger).to(args.device)

    # 【阶段3】只优化 requires_grad=True 的参数
    # 包括：ResidualBranch, PatchDecoder, LoRA参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_epochs, eta_min=1e-6
    )

    # 冻结趋势分支（确保不被优化）
    for param in model.non_residual_branch.parameters():
        param.requires_grad = False

# ==========================================
    # 初始化模型参数 (修复版)
    # ==========================================
    # 1. 获取正确的序列长度和预测长度
    dummy_seq_len = args.seq_len
    dummy_pred_len = args.pred_len
    dummy_channels = 7 # 这里的通道数(features)应与您的数据集一致，ETTh1通常是7
    # 注意：如果之前报错的代码用的是16，可能是因为你的模型d_model或其他配置不一样
    # 为了保险，您可以先用一个简单的变量：
    # dummy_channels = 16 # 如果您之前的代码写的是16，请保持16
    
    # 2. 构建 dummy_x (历史) 和 dummy_y (未来)
    # 形状: [Batch, Length, Channels]
    dummy_x = torch.randn(1, dummy_seq_len, dummy_channels).to(args.device)
    dummy_y = torch.randn(1, dummy_pred_len, dummy_channels).to(args.device)
    
    print(f"初始化参数 dummy forward: x={dummy_x.shape}, y={dummy_y.shape}")
    
    # 3. 传入 dummy_y 以满足训练模式的要求
    model(dummy_x, dummy_y)  # ✅ 修复：传入了 batch_y
    # ==========================================

    # 计算模型参数总数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in trainable_params)
    frozen_params_count = total_params - trainable_params_count

    print(f"✓ 优化器设置完成")
    print(f"  - 可训练参数: {trainable_params_count:,} ({trainable_params_count/total_params*100:.2f}%)")
    print(f"  - 冻结参数: {frozen_params_count:,} ({frozen_params_count/total_params*100:.2f}%)")
    print(f"  - 优化器: AdamW (lr={args.learning_rate}, wd={args.weight_decay})")
    print(f"  - 调度器: CosineAnnealing (T_max={args.train_epochs})\n")
    
    # 加载数据
    print("加载数据...")
    _, train_loader = data_provider(args, 'train')
    _, valid_loader = data_provider(args, 'val')
    _, test_loader = data_provider(args, 'test')
    print(f"✅ 数据: train={len(train_loader)}, val={len(valid_loader)}, test={len(test_loader)}\n")
    
    # 训练
    print("="*80)
    print("开始训练".center(80))
    print("="*80 + "\n")
    
    best_val_mse = float('inf')
    patience_counter = 0
    global_step = 0  # 【调试】全局步数计数

    for epoch in range(args.train_epochs):
        # ========== 训练 ==========
        model.train()
        model.frozen_llm.eval()
        model.non_residual_branch.eval()

        epoch_losses = []
        trend_losses = []
        lm_losses = []
        vq_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train_epochs}")

        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)

            # 【调试】在第一个epoch的前几个batch打印详细信息
            if args.debug and (global_step % args.debug_interval == 0 or (epoch == 0 and batch_idx < 3)):
                print_residual_branch_debug_info(model, batch_x, batch_y, args, step=global_step)

            # 【阶段3】调用模型（返回新的损失格式）
            optimizer.zero_grad()
            _, losses = model(batch_x, batch_y, mode='train')

            # 【阶段3】适配新的损失格式
            # losses = {'trend_loss', 'lm_loss', 'vq_commit', 'vq_codebook'}
            trend_loss = losses['trend_loss']
            lm_loss = losses['lm_loss']  # 【新增】语言模型损失
            vq_loss_total = args.vq_lambda * (
                args.vq_alpha * losses['vq_codebook'] +
                args.vq_beta * losses['vq_commit']
            )

            # 【阶段3】损失聚合
            total_loss = (
                args.trend_loss_weight * trend_loss +
                args.lm_loss_weight * lm_loss +
                vq_loss_total
            )

            total_loss.backward()

            # 【调试】打印梯度信息
            if args.print_grad and global_step % args.debug_interval == 0:
                print_gradient_info(model, args)

            # 【阶段3】梯度裁剪（重要！防止LLM梯度爆炸）
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.clip)

            optimizer.step()

            # 记录损失
            epoch_losses.append(total_loss.item())
            trend_losses.append(trend_loss.item())
            lm_losses.append(lm_loss.item())
            vq_losses.append(vq_loss_total.item())

            # 【阶段3】更新进度条（显示所有损失）
            pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'trend': f'{trend_loss.item():.4f}',
                'lm': f'{lm_loss.item():.4f}',
                'vq': f'{vq_loss_total.item():.4f}'
            })

            global_step += 1

        scheduler.step()
        train_loss = np.mean(epoch_losses)
        avg_trend = np.mean(trend_losses)
        avg_lm = np.mean(lm_losses)
        avg_vq = np.mean(vq_losses)

        # ========== 验证 ==========
        mae, mse, rmse, _, _ = evaluate_residual_only(model, valid_loader, args)

        # 【阶段3】打印详细的损失信息
        print(f"\nEpoch {epoch+1}/{args.train_epochs}")
        print(f"  Train: total={train_loss:.4f}, trend={avg_trend:.4f}, lm={avg_lm:.4f}, vq={avg_vq:.4f}")
        print(f"  Valid: MSE={mse:.4f}, MAE={mae:.4f}")

        args.logger.info(
            f"Epoch {epoch+1}: train_total={train_loss:.6f}, "
            f"trend={avg_trend:.6f}, lm={avg_lm:.6f}, vq={avg_vq:.6f}, "
            f"val_mse={mse:.6f}, val_mae={mae:.6f}"
        )
        
        # 保存最佳
        if mse < best_val_mse:
            best_val_mse = mse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': {'mae': mae, 'mse': mse, 'rmse': rmse},
                'train_metrics': {
                    'total': train_loss,
                    'trend': avg_trend,
                    'lm': avg_lm,
                    'vq': avg_vq
                }
            }, os.path.join(args.checkpoint, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (MSE={mse:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  无改善 ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n早停于epoch {epoch+1}")
                break
    
    # ========== 测试 ==========
    print("\n" + "="*80)
    print("测试阶段".center(80))
    print("="*80 + "\n")
    
    checkpoint = torch.load(os.path.join(args.checkpoint, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ 加载最佳模型 (Epoch {checkpoint['epoch']+1})")
    print(f"   验证集: MSE={checkpoint['val_metrics']['mse']:.6f}\n")
    
    results = {}

    # ✅ 修复: 只测试残差分支（删除僵尸逻辑 evaluate_combined）
    print("="*80)
    print("测试: 残差分支".center(80))
    print("="*80)
    mae_res, mse_res, rmse_res, _, _ = evaluate_residual_only(model, test_loader, args)
    print(f"\n📊 残差分支:")
    print(f"  MAE:  {mae_res:.6f}")
    print(f"  MSE:  {mse_res:.6f}")
    print(f"  RMSE: {rmse_res:.6f}")
    results['residual'] = {'mae': mae_res, 'mse': mse_res, 'rmse': rmse_res}
    
    # 记录
    args.logger.info("="*80)
    args.logger.info("最终测试结果")
    args.logger.info("-"*80)
    for mode, res in results.items():
        args.logger.info(f"{mode}: MAE={res['mae']:.6f}, MSE={res['mse']:.6f}, RMSE={res['rmse']:.6f}")
    args.logger.info("="*80)
    
    # 保存
    with open(os.path.join(args.checkpoint, 'results.txt'), 'w') as f:
        f.write("测试结果\n")
        f.write("="*60 + "\n\n")
        for mode, res in results.items():
            f.write(f"{mode.upper()}:\n")
            f.write(f"  MAE:  {res['mae']:.6f}\n")
            f.write(f"  MSE:  {res['mse']:.6f}\n")
            f.write(f"  RMSE: {res['rmse']:.6f}\n\n")
        f.write("配置:\n")
        f.write(f"  Codebook: {args.codebook_size}\n")
        f.write(f"  VQ Lambda: {args.vq_lambda}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
    
    print(f"\n✅ 完成! 结果: {args.checkpoint}/results.txt")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()