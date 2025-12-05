#!/usr/bin/env python3
"""
训练语言模型的脚本。

支持配置各种超参数，使用内存映射加载大型数据集，保存检查点，以及记录训练和验证性能。
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch


from basics.templates import TransformerLM, LSTMLM
from basics.templates import get_batch, AdamW, gradient_clipping, lr_cosine_schedule, softmax, cross_entropy, save_checkpoint, load_checkpoint




def load_dataset_memmap(
    data_path: str | os.PathLike,
    dtype: np.dtype = np.int32,
) -> np.ndarray:

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    # 尝试使用 mmap_mode='r' 加载
    try:
        dataset = np.load(data_path, mmap_mode='r', allow_pickle=False)
    except (ValueError, TypeError):
        # 如果失败，尝试使用 np.memmap
        dataset = np.memmap(data_path, mode='r', dtype=dtype)

    # 验证数据
    if len(dataset.shape) != 1:
        raise ValueError(f"期望1D数组，但得到形状: {dataset.shape}")

    return dataset


def validate_dataset(dataset: np.ndarray, vocab_size: int) -> None:


    if not np.issubdtype(dataset.dtype, np.integer):
        raise ValueError(f"数据集应为整数类型，但得到: {dataset.dtype}")

    if len(dataset) > 0:
        min_val = int(np.min(dataset))
        max_val = int(np.max(dataset))
        if min_val < 0:
            raise ValueError(f"数据集包含负值: {min_val}")
        if max_val >= vocab_size:
            raise ValueError(
                f"数据集包含超出词汇表大小的值: {max_val} >= {vocab_size}"
            )
        print(f"数据集验证通过: 长度={len(dataset)}, 值范围=[{min_val}, {max_val}]")
    else:
        print(f"数据集验证通过: 长度={len(dataset)} (空数据集)")


def compute_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, float]:

    logits = model(input_ids)  # (batch_size, context_length, vocab_size)
    
    # 展平以计算交叉熵
    logits_flat = logits.view(-1, logits.size(-1))  # (batch_size * context_length, vocab_size)
    targets_flat = targets.view(-1)  # (batch_size * context_length)
    
    loss = cross_entropy(logits_flat, targets_flat)
    perplexity = torch.exp(loss).item()
    
    return loss, perplexity


def evaluate(
    model: torch.nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    num_eval_batches: int = 100,
) -> tuple[float, float]:

    model.eval()
    total_loss = 0.0
    total_perplexity = 0.0

    with torch.no_grad():
        for _ in range(num_eval_batches):
            input_ids, targets = get_batch(
                dataset=dataset,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
            )
            loss, perplexity = compute_loss(model, input_ids, targets)
            total_loss += loss.item()
            total_perplexity += perplexity

    avg_loss = total_loss / num_eval_batches
    avg_perplexity = total_perplexity / num_eval_batches
    model.train()
    return avg_loss, avg_perplexity


def train(
    # 数据参数
    train_data_path: str,
    val_data_path: str,
    # 模型参数
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    model_type: str = "transformer",
    num_heads: int = 8,
    d_ff: int = 2048,
    use_rope: bool = False,
    rope_theta: Optional[float] = None,
    # 训练参数
    batch_size: int = 32,
    max_iters: int = 10000,
    # 优化器参数
    max_lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup_iters: int = 1000,
    cosine_cycle_iters: int = 10000,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    # 梯度裁剪
    max_grad_norm: float = 1.0,
    # 检查点和日志
    checkpoint_dir: Optional[str] = None,
    checkpoint_interval: int = 1000,
    eval_interval: int = 500,
    log_interval: int = 100,
    # 设备
    device: str = "cpu",
    # 恢复训练
    resume_from: Optional[str] = None,
    # 数据集验证
    validate_data: bool = True,
) -> None:

    # 设置设备
    device = torch.device(device)
    print(f"使用设备: {device}")

    # 加载数据集
    print(f"加载训练数据: {train_data_path}")
    train_dataset = load_dataset_memmap(train_data_path, dtype=np.int32)
    print(f"训练数据集大小: {len(train_dataset)}")

    print(f"加载验证数据: {val_data_path}")
    val_dataset = load_dataset_memmap(val_data_path, dtype=np.int32)
    print(f"验证数据集大小: {len(val_dataset)}")

    # 验证数据集
    if validate_data:
        print("验证训练数据集...")
        validate_dataset(train_dataset, vocab_size)
        print("验证验证数据集...")
        validate_dataset(val_dataset, vocab_size)

    # 创建模型
    print(f"初始化模型 (类型: {model_type})...")
    if model_type == "transformer":
        model = TransformerLM(
            vocab_size=vocab_size,
            context_length=context_length,
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            device=device,
            dtype=torch.float32,
            use_rope=use_rope,
            theta=rope_theta,
        )
    elif model_type == "lstm":
        model = LSTMLM(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            device=device,
            dtype=torch.float32,
        )
    else:
        raise ValueError(f"未知的模型类型: {model_type}，支持的类型: transformer, lstm")
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建优化器
    optimizer = AdamW(
        model.parameters(),
        lr=max_lr,  # 初始学习率，将在训练循环中更新
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
    )

    # 恢复训练
    start_iter = 0
    if resume_from is not None:
        print(f"从检查点恢复: {resume_from}")
        start_iter = load_checkpoint(resume_from, model, optimizer)
        print(f"从迭代 {start_iter} 恢复训练")

    # 创建检查点目录
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f"检查点将保存到: {checkpoint_dir}")

    # 训练循环
    print("开始训练...")
    model.train()

    for iter_num in range(start_iter, max_iters):
        # 获取批次
        input_ids, targets = get_batch(
            dataset=train_dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=str(device),
        )

        # 前向传播
        loss, perplexity = compute_loss(model, input_ids, targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        if max_grad_norm > 0:
            gradient_clipping(model.parameters(), max_grad_norm)

        # 更新学习率
        lr = lr_cosine_schedule(
            it=iter_num,
            max_learning_rate=max_lr,
            min_learning_rate=min_lr,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=cosine_cycle_iters,
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 优化器步骤
        optimizer.step()

        # 记录日志
        if iter_num % log_interval == 0:
            print(
                f"迭代 {iter_num}/{max_iters} | "
                f"损失: {loss.item():.4f} | "
                f"困惑度: {perplexity:.2f} | "
                f"学习率: {lr:.2e}"
            )

        # 评估
        if iter_num % eval_interval == 0 and iter_num > 0:
            val_loss, val_perplexity = evaluate(
                model=model,
                dataset=val_dataset,
                batch_size=batch_size,
                context_length=context_length,
                device=str(device),
            )
            print(
                f"验证 | 迭代 {iter_num} | "
                f"损失: {val_loss:.4f} | "
                f"困惑度: {val_perplexity:.2f}"
            )

        # 保存检查点
        if (
            checkpoint_dir is not None
            and iter_num % checkpoint_interval == 0
            and iter_num > 0
        ):
            checkpoint_path = os.path.join(
                checkpoint_dir, f"checkpoint_iter_{iter_num}.pt"
            )
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                iteration=iter_num,
                out=checkpoint_path,
            )
            print(f"保存检查点: {checkpoint_path}")

    # 保存最终检查点
    if checkpoint_dir is not None:
        final_checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_final.pt")
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            iteration=max_iters,
            out=final_checkpoint_path,
        )
        print(f"保存最终检查点: {final_checkpoint_path}")

    print("训练完成！")


def main():
    parser = argparse.ArgumentParser(
        description="训练语言模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据参数
    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        help="训练数据路径 (.npy 文件)",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        required=True,
        help="验证数据路径 (.npy 文件)",
    )

    # 模型参数
    parser.add_argument(
        "--model-type",
        type=str,
        default="transformer",
        choices=["transformer", "lstm"],
        help="模型类型: transformer 或 lstm"
    )
    parser.add_argument("--vocab-size", type=int, required=True, help="词汇表大小")
    parser.add_argument(
        "--context-length", type=int, default=256, help="上下文长度"
    )
    parser.add_argument("--num-layers", type=int, default=6, help="层数 (Transformer 或 LSTM)")
    parser.add_argument("--d-model", type=int, default=512, help="模型维度")
    parser.add_argument("--num-heads", type=int, default=8, help="注意力头数 (仅 Transformer)")
    parser.add_argument(
        "--d-ff", type=int, default=2048, help="前馈网络维度 (仅 Transformer)"
    )
    parser.add_argument(
        "--use-rope",
        action="store_true",
        help="使用 RoPE 位置编码",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=10000.0,
        help="RoPE 的 theta 参数",
    )

    # 训练参数
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    parser.add_argument(
        "--max-iters", type=int, default=10000, help="最大迭代次数"
    )

    # 优化器参数
    parser.add_argument("--max-lr", type=float, default=1e-3, help="最大学习率")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="最小学习率")
    parser.add_argument(
        "--warmup-iters", type=int, default=1000, help="预热迭代次数"
    )
    parser.add_argument(
        "--cosine-cycle-iters",
        type=int,
        default=10000,
        help="余弦退火周期迭代次数",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.01, help="权重衰减"
    )
    parser.add_argument(
        "--beta1", type=float, default=0.9, help="AdamW beta1 参数"
    )
    parser.add_argument(
        "--beta2", type=float, default=0.999, help="AdamW beta2 参数"
    )
    parser.add_argument(
        "--eps", type=float, default=1e-8, help="AdamW epsilon 参数"
    )

    # 梯度裁剪
    parser.add_argument(
        "--max-grad-norm", type=float, default=1.0, help="最大梯度范数"
    )

    # 检查点和日志
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="检查点保存目录",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1000,
        help="检查点保存间隔（迭代次数）",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=500,
        help="评估间隔（迭代次数）",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="日志记录间隔（迭代次数）",
    )

    # 设备
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="设备 ('cpu' 或 'cuda:0' 等)",
    )

    # 恢复训练
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="从检查点恢复训练的路径",
    )

    # 其他
    parser.add_argument(
        "--no-validate-data",
        action="store_true",
        help="跳过数据集验证",
    )

    args = parser.parse_args()

    # 运行训练
    train(
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        model_type=args.model_type,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        use_rope=args.use_rope,
        rope_theta=args.rope_theta,
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_iters=args.warmup_iters,
        cosine_cycle_iters=args.cosine_cycle_iters,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        max_grad_norm=args.max_grad_norm,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        device=args.device,
        resume_from=args.resume_from,
        validate_data=not args.no_validate_data,
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        train(
            train_data_path="data/train_tokenized.npy",
            val_data_path="data/valid_tokenized.npy",
            model_type="lstm",
            vocab_size=10000,
            context_length=256,
            num_layers=6,
            d_model=384,
            num_heads=8,
            d_ff=1536,
            use_rope=True,
            rope_theta=10000.0,
            batch_size=32,
            max_iters=1500,
            max_lr=3e-4,
            min_lr=3e-5,
            warmup_iters=150,
            cosine_cycle_iters=1500,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8,
            max_grad_norm=1.0,
            checkpoint_dir="checkpoints/quick_train_lstm",
            checkpoint_interval=500,
            eval_interval=200,
            log_interval=50,
            device="cuda:0",
            resume_from=None,
            validate_data=True,
        )

        # 'vocab_size': 10000,
        # 'context_length': 256,
        # 'num_layers': 6,
        # 'd_model': 384,
        # 'num_heads': 8,
        # 'd_ff': 1536,  # 4 * d_model
        # 'batch_size': 32,
        # 'max_iters': 200,  