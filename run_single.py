"""
完整模型联合训练 - ETTh1数据集 (阶段3重构版 - AMP优化版)

【修复日志】：
1. ✅ [显存优化] 启用 AMP (Automatic Mixed Precision) 混合精度训练
2. ✅ [显存优化] 强制覆盖配置文件的 Batch Size (默认降为 16)
3. ✅ [Bug修复] 修复 print_debug_info 以适配优化后的模型输出 (避免 KeyError)
4. ✅ [初始化] 保留 Lazy Linear 层初始化逻辑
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
# 【新增】引入混合精度训练模块
from torch.cuda.amp import autocast, GradScaler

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


def print_debug_info(model, batch_x, batch_y, args, step=0):
    """
    【调试工具】打印调试信息
    修正：使用 mode='predict'，因为 mode='train' 优化后不再返回 combined 结果
    """
    print("\n" + "="*80)
    print(f"【模型调试信息】Step {step}".center(80))
    print("="*80)

    model.eval()
    with torch.no_grad():
        # 【修改】使用 predict 模式获取完整预测结果
        # 注意：这会触发自回归生成，速度较慢，但包含完整 combined 结果
        predictions, _ = model(batch_x, batch_y, mode='predict')
        
        combined_pred = predictions['combined']
        trend_pred = predictions['trend']
        residual_pred = predictions['residual']
        
        # 提取真值
        f_dim = -1 if args.features == 'MS' else 0
        true_y = batch_y[:, -args.pred_len:, f_dim:]

        # 1. 预测幅值统计
        print("\n【1. 幅值统计 (Mean/Std)】")
        print("-" * 80)
        print(f"  Ground Truth: {true_y.mean():.4f} / {true_y.std():.4f}")
        print(f"  Combined Pred: {combined_pred.mean():.4f} / {combined_pred.std():.4f}")
        print(f"  -- Trend Part: {trend_pred.mean():.4f} / {trend_pred.std():.4f}")
        print(f"  -- Resid Part: {residual_pred.mean():.4f} / {residual_pred.std():.4f}")

        # 2. 误差贡献分析
        print("\n【2. 误差分析 (MSE)】")
        print("-" * 80)
        total_mse = torch.mean((combined_pred - true_y) ** 2).item()
        print(f"  Total MSE: {total_mse:.6f}")
        
    print("\n" + "="*80)
    model.train()


def print_gradient_info(model, args):
    """【调试工具】打印梯度信息"""
    print("\n【梯度信息】")
    print("-" * 80)

    grad_stats = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.norm().item()
            if 'non_residual_branch' in name:
                module = 'Non-Residual(Trend)'
            elif 'residual_branch' in name:
                module = 'Residual(VQ)'
            elif 'patch_decoder' in name:
                module = 'PatchDecoder'
            elif 'lora' in name.lower():
                module = 'LoRA'
            else:
                module = 'Other'

            if module not in grad_stats:
                grad_stats[module] = []
            grad_stats[module].append(grad_norm)

    for module, norms in grad_stats.items():
        avg_norm = np.mean(norms)
        max_norm = np.max(norms)
        print(f"  {module:20s}: avg={avg_norm:.6f}, max={max_norm:.6f}, count={len(norms)}")
    print("-" * 80)


def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/full_training_phase3')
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

    # VQ 参数
    parser.add_argument('--codebook_size', type=int, default=128)
    parser.add_argument('--vq_alpha', type=float, default=1.0)
    parser.add_argument('--vq_beta', type=float, default=0.25)
    parser.add_argument('--vq_lambda', type=float, default=1.0)

    # LoRA 参数
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.1)

    # 损失权重
    parser.add_argument('--trend_loss_weight', type=float, default=1.0)
    parser.add_argument('--lm_loss_weight', type=float, default=1.0)

    # 训练参数
    # 【修改】默认 batch_size 设为 16 以防止 OOM
    parser.add_argument('--train_epochs', type=int, default=20)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)

    # 调试参数
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--debug_interval', type=int, default=100)
    parser.add_argument('--print_grad', action='store_true')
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
        
        # 【关键修改】不要盲目使用配置文件中的 128 batch size
        # 如果命令行没有指定(即默认值16)，且配置文件很大，则保持16
        conf_bs = int(data_config.get('batch_size', 128))
        if conf_bs > 32:
            print(f"⚠️  配置文件的 batch_size={conf_bs} 过大，强制限制为 {args.batch_size} 以防 OOM")
            # 保持 args.batch_size 不变 (即使用 argparse 的默认值 16)
        else:
            args.batch_size = conf_bs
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

    print("\n" + "="*80)
    print("阶段3配置 - 完整联合训练 (AMP Enabled)".center(80))
    print("="*80)
    print(f"Model: NonResidual(Trend) + Residual(LLM+VQ)")
    print(f"Training: Batch Size={args.batch_size}, Mixed Precision=True")
    print(f"Weights: trend_loss={args.trend_loss_weight}, lm_loss={args.lm_loss_weight}")
    print("="*80 + "\n")

    return args


def evaluate_combined(model, data_loader, args):
    model.eval()
    all_preds, all_trues = [], []

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)

            # 预测模式
            predictions, _ = model(batch_x, batch_y, mode='predict')

            combined_pred = predictions['combined']
            all_preds.append(combined_pred.cpu())

            f_dim = -1 if args.features == 'MS' else 0
            true_future = batch_y[:, -args.pred_len:, f_dim:]
            all_trues.append(true_future.cpu())

    all_preds = torch.cat(all_preds, 0).numpy()
    all_trues = torch.cat(all_trues, 0).numpy()

    return metric(all_preds, all_trues)


def main():
    print("\n" + "="*80)
    print("【阶段3】完整模型联合训练 (Trend + Residual)".center(80))
    print("="*80 + "\n")

    args = create_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.checkpoint, exist_ok=True)
    args.logger = create_quiet_logger(args.checkpoint, 'full_training_phase3', f'train_s{args.seed}.log')
    
    # 初始化模型
    print("初始化模型...")
    model = FedResLLM(args, args.logger).to(args.device)

    # ================= 强制初始化 Lazy 层 =================
    print("正在执行一次虚拟前向传播以初始化 Lazy 层参数...")
    enc_in = 7
    if hasattr(args, 'enc_in'):
        enc_in = args.enc_in
    elif args.features == 'M':
        enc_in = 7
    else:
        enc_in = 1
        
    dummy_input = torch.randn(1, args.seq_len, enc_in).to(args.device)
    model.eval()
    with torch.no_grad():
        dummy_y = torch.randn(1, args.pred_len, enc_in).to(args.device)
        model(dummy_input, dummy_y, mode='train')
    
    model.train() 
    print("Lazy 层初始化完成。")
    # ===================================================

    # 收集可训练参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # 【新增】初始化 GradScaler 用于混合精度训练
    scaler = GradScaler()
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_epochs, eta_min=1e-6
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in trainable_params)
    
    print(f"✓ 优化器设置完成")
    print(f"  - 可训练参数: {trainable_params_count:,} ({trainable_params_count/total_params*100:.2f}%)")
    print(f"  - 混合精度: Enabled (AMP)")
    print(f"  - Batch Size: {args.batch_size}")

    # 加载数据
    print("加载数据...")
    _, train_loader = data_provider(args, 'train')
    _, valid_loader = data_provider(args, 'val')
    _, test_loader = data_provider(args, 'test')
    print(f"✅ 数据: train={len(train_loader)}, val={len(valid_loader)}, test={len(test_loader)}\n")
    
    # 训练
    print("="*80)
    print("开始联合训练".center(80))
    print("="*80 + "\n")
    
    best_val_mse = float('inf')
    patience_counter = 0
    global_step = 0

    for epoch in range(args.train_epochs):
        model.train()
        model.frozen_llm.eval()
        
        epoch_losses = []
        trend_losses = []
        lm_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train_epochs}")

        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)

            if args.debug and (global_step % args.debug_interval == 0):
                print_debug_info(model, batch_x, batch_y, args, step=global_step)

            optimizer.zero_grad()
            
            # 【修改】使用 autocast 开启混合精度上下文
            with autocast():
                # 前向传播
                _, losses = model(batch_x, batch_y, mode='train')

                trend_loss = losses['trend_loss']
                lm_loss = losses['lm_loss']
                vq_loss_total = args.vq_lambda * (
                    args.vq_alpha * losses['vq_codebook'] +
                    args.vq_beta * losses['vq_commit']
                )

                total_loss = (
                    args.trend_loss_weight * trend_loss +
                    args.lm_loss_weight * lm_loss +
                    vq_loss_total
                )

            # 【修改】使用 scaler 进行反向传播
            scaler.scale(total_loss).backward()

            if args.print_grad and global_step % args.debug_interval == 0:
                print_gradient_info(model, args)

            # 【修改】梯度裁剪和步进 (需使用 scaler)
            if args.clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.clip)

            scaler.step(optimizer)
            scaler.update()

            # 记录
            epoch_losses.append(total_loss.item())
            trend_losses.append(trend_loss.item())
            lm_losses.append(lm_loss.item())

            pbar.set_postfix({
                'Loss': f'{total_loss.item():.4f}',
                'Trend': f'{trend_loss.item():.4f}',
                'LM': f'{lm_loss.item():.4f}'
            })

            global_step += 1

        scheduler.step()
        train_loss = np.mean(epoch_losses)
        avg_trend = np.mean(trend_losses)
        avg_lm = np.mean(lm_losses)

        # 验证
        mae, mse, rmse, _, _ = evaluate_combined(model, valid_loader, args)

        print(f"\nEpoch {epoch+1}/{args.train_epochs}")
        print(f"  Train: Total={train_loss:.4f}, Trend={avg_trend:.4f}, LM={avg_lm:.4f}")
        print(f"  Valid (Combined): MSE={mse:.4f}, MAE={mae:.4f}")

        args.logger.info(
            f"Epoch {epoch+1}: train_total={train_loss:.6f}, "
            f"trend={avg_trend:.6f}, lm={avg_lm:.6f}, "
            f"val_mse={mse:.6f}, val_mae={mae:.6f}"
        )
        
        if mse < best_val_mse:
            best_val_mse = mse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': {'mae': mae, 'mse': mse, 'rmse': rmse},
            }, os.path.join(args.checkpoint, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (MSE={mse:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  无改善 ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n早停于epoch {epoch+1}")
                break
    
    # 测试
    print("\n" + "="*80)
    print("测试阶段".center(80))
    print("="*80 + "\n")
    
    checkpoint = torch.load(os.path.join(args.checkpoint, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    mae, mse, rmse, _, _ = evaluate_combined(model, test_loader, args)
    
    print(f"\n📊 最终测试结果 (Combined):")
    print(f"  MAE:  {mae:.6f}")
    print(f"  MSE:  {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    
    args.logger.info("="*80)
    args.logger.info(f"TEST RESULT: MAE={mae:.6f}, MSE={mse:.6f}, RMSE={rmse:.6f}")
    args.logger.info("="*80)
    
    with open(os.path.join(args.checkpoint, 'results.txt'), 'w') as f:
        f.write("Full Training Test Results\n")
        f.write("="*60 + "\n")
        f.write(f"MSE:  {mse:.6f}\n")
        f.write(f"MAE:  {mae:.6f}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
    
    print(f"\n✅ 完成! 结果保存在: {args.checkpoint}/results.txt")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()