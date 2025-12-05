"""
文本生成脚本：测试 TransformerLM 的解码功能
使用训练好的模型生成文本，测试不同的温度和 top-p 设置
"""
import torch
import json
import os
import argparse
from basics.templates import TransformerLM, LSTMLM, AdamW, load_checkpoint
from basics.bpe import BPETokenizer

def load_tokenizer(vocab_path: str, merges_path: str):
    """加载 BPE 分词器"""
    return BPETokenizer.from_files(vocab_path, merges_path, special_tokens=["<|endoftext|>"])

def load_model_from_checkpoint(
    checkpoint_path: str,
    model_type: str,
    vocab_size: int,
    context_length: int,
    num_layers: int,
    d_model: int,
    num_heads: int = 8,
    d_ff: int = 2048,
    use_rope: bool = False,
    rope_theta: float = None,
    device: str = "cpu"
):
    """从检查点加载训练好的模型"""
    device = torch.device(device)
    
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
        raise ValueError(f"未知的模型类型: {model_type}")
    
    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    
    print(f"从检查点加载模型: {checkpoint_path}")
    iteration = load_checkpoint(checkpoint_path, model, optimizer)
    print(f"模型加载成功，训练迭代次数: {iteration}")
    
    model.eval()
    return model

def generate_story(
    model,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_p: float = 1.0,
):
    """生成故事"""
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
    
    device = next(model.parameters()).device
    prompt_tensor = prompt_tensor.to(device)
    
    generated_ids = model.generate(
        prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=256
    )
    
    generated_ids_list = generated_ids[0].cpu().tolist()
    generated_text = tokenizer.decode(generated_ids_list)
    
    return generated_text

def main():
    parser = argparse.ArgumentParser(description="文本生成")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/quick_train_transformer/checkpoint_final.pt",
        help="模型检查点路径"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="transformer",
        choices=["transformer", "lstm"],
        help="模型类型: transformer 或 lstm"
    )
    parser.add_argument(
        "--vocab-path",
        type=str,
        default="tinystories_train_vocab.json",
        help="词汇表文件路径"
    )
    parser.add_argument(
        "--merges-path",
        type=str,
        default="tinystories_train_merges.txt",
        help="合并规则文件路径"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="设备 (cpu 或 cuda:0)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="最大生成token数"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print(f"文本生成测试 - 使用训练好的 {args.model_type.upper()} 模型")
    print("=" * 80)
    print()
    
    if not os.path.exists(args.vocab_path) or not os.path.exists(args.merges_path):
        print(f"错误: 找不到分词器文件")
        print(f"请确保 {args.vocab_path} 和 {args.merges_path} 存在")
        return
    
    print("加载分词器...")
    tokenizer = load_tokenizer(args.vocab_path, args.merges_path)
    vocab_size = len(tokenizer.vocab)
    print(f"分词器加载成功，词汇表大小: {vocab_size}")
    print()
    if not os.path.exists(args.checkpoint):
        print(f"错误: 找不到检查点文件: {args.checkpoint}")
        return
    
    if args.model_type == "transformer":
        model = load_model_from_checkpoint(
            checkpoint_path=args.checkpoint,
            model_type=args.model_type,
            vocab_size=vocab_size,
            context_length=256,
            num_layers=6,
            d_model=384,
            num_heads=8,
            d_ff=1536,
            use_rope=True,
            rope_theta=10000.0,
            device=args.device
        )
    elif args.model_type == "lstm":
        model = load_model_from_checkpoint(
            checkpoint_path=args.checkpoint,
            model_type=args.model_type,
            vocab_size=vocab_size,
            context_length=256,
            num_layers=6,
            d_model=384,
            device=args.device
        )
    else:
        raise ValueError(f"未知的模型类型: {args.model_type}")
    print()
    
    prompts = [
        "Once upon a time",
        "The little girl",
        "In a far away land",
        "There was a brave knight",
        "Long ago, in a magical forest"
    ]
    
    test_configs = [
        {"temperature": 1.0, "top_p": 1.0,},
        {"temperature": 0.8, "top_p": 0.9, },
        {"temperature": 1.2, "top_p": 0.95, },
        {"temperature": 0.5, "top_p": 0.8, },
        {"temperature": 0.3, "top_p": 0.5, },
    ]

    for prompt_idx, prompt in enumerate(prompts, 1):
        print(f"故事 {prompt_idx}: 提示 = \"{prompt}\"")
        
        for config in test_configs[:3]:
            print(f"温度: {config['temperature']}, Top-p: {config['top_p']}")
            
            try:
                generated = generate_story(
                    model,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=config['temperature'],
                    top_p=config['top_p'],
                )
                
                print(f"完整文本:\n{generated}")
                print()
                
            except Exception as e:
                print(f"生成失败: {e}")
                import traceback
                traceback.print_exc()
                print()
        
    print("测试完成")


if __name__ == "__main__":
    main()
