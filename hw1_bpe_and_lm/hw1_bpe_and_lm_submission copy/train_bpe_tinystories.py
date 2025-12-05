"""
在 TinyStories 数据集上训练 BPE 分词器
在整个训练集上训练
"""
import os
import time
import tracemalloc
from basics.bpe import train_bpe, save_bpe_tokenizer

def format_time(seconds):
    """将秒数格式化为小时、分钟、秒"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours}小时 {minutes}分钟 {secs:.2f}秒"
    elif minutes > 0:
        return f"{minutes}分钟 {secs:.2f}秒"
    else:
        return f"{secs:.2f}秒"

def format_memory(bytes_size):
    """将字节数格式化为 GB、MB、KB"""
    if bytes_size >= 1024**3:
        return f"{bytes_size / (1024**3):.2f} GB"
    elif bytes_size >= 1024**2:
        return f"{bytes_size / (1024**2):.2f} MB"
    elif bytes_size >= 1024:
        return f"{bytes_size / 1024:.2f} KB"
    else:
        return f"{bytes_size} B"

def main():
    # 使用整个训练集进行训练
    input_path = "data/TinyStoriesV2-GPT4-train.txt"
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]
    
    # 输出文件路径
    vocab_path = "tinystories_train_vocab.json"
    merges_path = "tinystories_train_merges.txt"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 输入文件不存在: {input_path}")
        return
    
    # 开始内存追踪
    tracemalloc.start()
    start_time = time.time()
    
    # 训练 BPE 分词器
    print("开始训练 BPE 分词器...")
    
    vocab, merges = train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        verbose=True,
        debug=False,
    )
    
    # 获取内存使用情况
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    end_time = time.time()
    training_time = end_time - start_time
    

    print("训练完成!")
    print(f"训练时间: {format_time(training_time)}")
    print(f"词汇表大小: {len(vocab)}")
    print(f"合并数量: {len(merges)}")

    
    # 找出最长的标记
    longest_token_id = None
    longest_token_length = 0
    longest_token_bytes = None
    
    for token_id, token_bytes in vocab.items():
        token_length = len(token_bytes)
        if token_length > longest_token_length:
            longest_token_length = token_length
            longest_token_id = token_id
            longest_token_bytes = token_bytes
    
    print(f"最长的标记:")
    print(f"  - Token ID: {longest_token_id}")
    print(f"  - 长度: {longest_token_length} 字节")
    print(f"  - 内容 (bytes): {longest_token_bytes}")
    print(f"  - 内容 (repr): {repr(longest_token_bytes)}")
    
    # 尝试解码为字符串（可能包含不可打印字符）
    try:
        token_str = longest_token_bytes.decode('utf-8', errors='replace')
        print(f"  - 内容 (UTF-8): {repr(token_str)}")
    except:
        print(f"  - 内容 (UTF-8): 无法解码为 UTF-8")
    print()
    
    # 保存分词器
    print("保存分词器.")
    save_bpe_tokenizer(vocab, merges, vocab_path, merges_path)
    
    # 显示文件大小
    vocab_size_bytes = os.path.getsize(vocab_path)
    merges_size_bytes = os.path.getsize(merges_path)
    print(f"词汇表文件大小: {format_memory(vocab_size_bytes)}")
    print(f"合并列表文件大小: {format_memory(merges_size_bytes)}")
    print()
    


if __name__ == "__main__":
    main()

