#!/usr/bin/env python3
"""
Problem 2.6 实验脚本
- (a) 采样 10 个文档，计算压缩比
- (b) 测试 tokenizer 吞吐量
- (c) 编码训练集和验证集为 uint16 numpy 数组
"""
import os
import random
import time
import numpy as np
from basics.bpe import BPETokenizer
from pathlib import Path


def sample_documents(text_file: str, num_samples: int = 10, seed: int = 42):
    print(f"从 {text_file} 中采样 {num_samples} 个文档...")
    
    documents = []
    current_doc = []
    
    with open(text_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line == "<|endoftext|>":
                if current_doc:
                    documents.append("\n".join(current_doc))
                    current_doc = []
            elif line:
                current_doc.append(line)
        
        # 处理最后一个文档（如果没有以 <|endoftext|> 结尾）
        if current_doc:
            documents.append("\n".join(current_doc))
    
    print(f"总共找到 {len(documents)} 个文档")
    
    # 随机采样
    random.seed(seed)
    sampled = random.sample(documents, min(num_samples, len(documents)))
    
    return sampled


def experiment_a_compression_ratio(
    tokenizer: BPETokenizer,
    documents: list[str],
):
    print("\n" + "=" * 60)
    print("实验 (a): 计算压缩比")
    print("=" * 60)
    
    total_bytes = 0
    total_tokens = 0
    
    print(f"\n处理 {len(documents)} 个文档:")
    print("-" * 60)
    
    for i, doc in enumerate(documents, 1):
        # 计算原始字节数（包括换行符）
        doc_bytes = len(doc.encode('utf-8'))
        
        # 编码为 token IDs
        token_ids = tokenizer.encode(doc)
        num_tokens = len(token_ids)
        
        # 计算压缩比
        if num_tokens > 0:
            ratio = doc_bytes / num_tokens
        else:
            ratio = float('inf')
        
        total_bytes += doc_bytes
        total_tokens += num_tokens
        
        print(f"文档 {i}:")
        print(f"  原始字节数: {doc_bytes:,}")
        print(f"  Token 数: {num_tokens:,}")
        print(f"  压缩比: {ratio:.4f} bytes/token")
        print(f"  文档预览: {doc[:100]}..." if len(doc) > 100 else f"  文档: {doc}")
        print()
    
    # 总体压缩比
    if total_tokens > 0:
        overall_ratio = total_bytes / total_tokens
    else:
        overall_ratio = float('inf')
    
    print("-" * 60)
    print(f"总计:")
    print(f"  总原始字节数: {total_bytes:,}")
    print(f"  总 Token 数: {total_tokens:,}")
    print(f"  平均压缩比: {overall_ratio:.4f} bytes/token")
    print("=" * 60)
    
    return overall_ratio


def experiment_b_throughput(
    tokenizer: BPETokenizer,
    text_file: str,
    sample_size_mb: float = 2.0,
):
    """
    实验 (b): 测试 tokenizer 吞吐量
    
    Args:
        tokenizer: BPE 分词器
        text_file: 测试文本文件路径
        sample_size_mb: 采样大小（MB）
    """
    print("\n" + "=" * 60)
    print("实验 (b): 测试 Tokenizer 吞吐量")
    print("=" * 60)
    
    # 读取样本数据
    sample_size_bytes = int(sample_size_mb * 1024 * 1024)
    print(f"\n从 {text_file} 读取 {sample_size_mb} MB 的样本数据...")
    
    total_bytes = 0
    sample_texts = []
    
    with open(text_file, 'r', encoding='utf-8') as f:
        for line in f:
            line_bytes = len(line.encode('utf-8'))
            if total_bytes + line_bytes > sample_size_bytes:
                break
            sample_texts.append(line)
            total_bytes += line_bytes
    
    sample_text = "".join(sample_texts)
    actual_bytes = len(sample_text.encode('utf-8'))
    
    print(f"实际读取: {actual_bytes / (1024**2):.2f} MB")
    
    # 预热
    print("\n预热 tokenizer...")
    for _ in range(3):
        _ = tokenizer.encode(sample_text[:1000])
    
    # 测试编码速度
    print("开始性能测试...")
    num_runs = 1
    times = []
    
    for run in range(num_runs):
        print(f"  运行 {run + 1}/{num_runs}:")
        start_time = time.time()
        # _ = tokenizer.encode(sample_text, verbose=True)
        _ = tokenizer.encode(sample_text, verbose=True,  use_parallel= True)
        elapsed = time.time() - start_time
        times.append(elapsed)
        print(f"  运行 {run + 1}/{num_runs}: {elapsed:.3f} 秒")
    
    # 计算平均吞吐量
    avg_time = np.mean(times)
    throughput_bytes_per_sec = actual_bytes / avg_time
    throughput_mb_per_sec = throughput_bytes_per_sec / (1024**2)
    
    print(f"\n性能结果:")
    print(f"  平均编码时间: {avg_time:.3f} 秒")
    print(f"  吞吐量: {throughput_bytes_per_sec:,.0f} bytes/second")
    print(f"  吞吐量: {throughput_mb_per_sec:.2f} MB/s")
    
    # 估算对 Pile 数据集（825 GB）的时间
    pile_size_gb = 825
    pile_size_bytes = pile_size_gb * 1024**3
    estimated_time_sec = pile_size_bytes / throughput_bytes_per_sec
    estimated_time_hours = estimated_time_sec / 3600
    estimated_time_minutes = (estimated_time_sec % 3600) / 60
    
    print(f"\n对 Pile 数据集（{pile_size_gb} GB）的估算时间:")
    print(f"  总时间: {estimated_time_sec:,.0f} 秒")
    print(f"  约 {int(estimated_time_hours)} 小时 {int(estimated_time_minutes)} 分钟")
    print("=" * 60)
    
    return throughput_bytes_per_sec, throughput_mb_per_sec


def verify_chunk_files_end(
    chunk_files: list[str],
    special_token: str = "<|endoftext|>",
    verbose: bool = True,
) -> bool:
    """
    验证分块文件的末尾是否正确（是否以特殊标记结尾）。
    
    Args:
        chunk_files: 分块文件路径列表
        special_token: 用于分割的特殊标记
        verbose: 是否显示详细信息
        
    Returns:
        如果所有文件验证通过返回 True，否则返回 False
    """
    special_token_bytes = special_token.encode('utf-8')
    token_len = len(special_token_bytes)
    
    if verbose:
        print(f"\n验证分块文件末尾...")
    
    all_valid = True
    for idx, chunk_file in enumerate(chunk_files):
        chunk_path = Path(chunk_file)
        is_last_chunk = (idx == len(chunk_files) - 1)
        
        with open(chunk_path, 'rb') as f:
            # 读取文件末尾（读取足够多的字节以确保包含特殊标记）
            f.seek(0, 2)  # 移动到文件末尾
            file_size = f.tell()
            read_size = min(file_size, token_len + 100)  # 读取最后 token_len+100 字节
            f.seek(max(0, file_size - read_size))
            tail_bytes = f.read()
        
        # 检查文件末尾是否以特殊标记结尾
        if tail_bytes.endswith(special_token_bytes):
            if verbose:
                print(f"  ✓ {chunk_path.name}: 末尾正确（以 {special_token} 结尾）")
        else:
            # 最后一个文件可能不以特殊标记结尾（如果原文件本身就不以它结尾）
            if is_last_chunk:
                # 检查最后一个文件是否包含特殊标记
                if special_token_bytes in tail_bytes:
                    if verbose:
                        print(f"  ⚠ {chunk_path.name}: 最后一个文件，不以 {special_token} 结尾（可能是原文件本身就不以它结尾）")
                else:
                    # 最后一个文件也没有特殊标记，可能是正常的
                    if verbose:
                        print(f"  ⚠ {chunk_path.name}: 最后一个文件，没有找到 {special_token}（可能是原文件本身就不以它结尾）")
            else:
                # 中间的分块文件必须都以特殊标记结尾
                all_valid = False
                # 尝试查找特殊标记的位置
                last_pos = tail_bytes.rfind(special_token_bytes)
                if last_pos != -1:
                    # 找到了特殊标记，但不在末尾
                    after_token = tail_bytes[last_pos + token_len:]
                    print(f"  ✗ {chunk_path.name}: 末尾不正确！")
                    print(f"    特殊标记 {special_token} 不在文件末尾")
                    print(f"    特殊标记后还有 {len(after_token)} 字节的内容")
                    if len(after_token) <= 100:
                        print(f"    额外内容: {repr(after_token)}")
                else:
                    # 没有找到特殊标记
                    print(f"  ✗ {chunk_path.name}: 末尾不正确！")
                    print(f"    文件末尾没有找到特殊标记 {special_token}")
                    if len(tail_bytes) <= 200:
                        print(f"    文件末尾内容: {repr(tail_bytes)}")
                    else:
                        print(f"    文件末尾内容（最后200字节）: {repr(tail_bytes[-200:])}")
    
    if all_valid:
        if verbose:
            print(f"  ✓ 所有分块文件验证通过！")
    else:
        print(f"\n警告: 部分分块文件末尾验证失败！")
        print(f"  这可能导致文档被切断，请检查分割逻辑。")
    
    return all_valid


def split_file_by_size(
    input_file: str,
    output_dir: str,
    chunk_size_mb: float = 200.0,
    special_token: str = "<|endoftext|>",
    verbose: bool = True,
) -> list[str]:
    """
    将大文件分割成多个约指定大小的小文件，在特殊标记处分割以保证文档完整性。
    
    Args:
        input_file: 输入文件路径
        output_dir: 输出目录路径
        chunk_size_mb: 每个分块的目标大小（MB）
        special_token: 用于分割的特殊标记
        verbose: 是否显示详细信息
        
    Returns:
        分割后的文件路径列表
    """
    chunk_size_bytes = int(chunk_size_mb * 1024 * 1024)
    special_token_bytes = special_token.encode('utf-8')
    token_len = len(special_token_bytes)
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取输入文件名（不含扩展名）
    input_path = Path(input_file)
    base_name = input_path.stem
    
    if verbose:
        print(f"\n分割文件: {input_file}")
        print(f"  目标分块大小: {chunk_size_mb} MB")
        print(f"  输出目录: {output_dir}")
    
    chunk_files = []
    chunk_idx = 0
    current_chunk_data = bytearray()
    
    file_size = os.path.getsize(input_file)
    processed_bytes = 0
    
    if verbose:
        print(f"  文件总大小: {file_size / (1024**2):.2f} MB")
        print(f"  开始分割...")
    
    with open(input_file, 'rb') as f:
        # 读取缓冲区大小（至少是特殊标记长度的2倍，以确保能跨缓冲区匹配）
        buffer_size = max(1024 * 1024, token_len * 2)  # 至少1MB
        
        # 用于处理跨缓冲区的匹配
        overlap_buffer = bytearray()
        
        while True:
            # 读取一块数据
            chunk_data = f.read(buffer_size)
            if not chunk_data:
                # 文件读取完毕，保存最后一个分块
                if current_chunk_data:
                    chunk_file = output_path / f"{base_name}_chunk_{chunk_idx:04d}.txt"
                    with open(chunk_file, 'wb') as out_f:
                        out_f.write(current_chunk_data)
                    chunk_files.append(str(chunk_file))
                    if verbose:
                        chunk_size_mb_actual = len(current_chunk_data) / (1024**2)
                        print(f"  分块 {chunk_idx}: {chunk_file.name} ({chunk_size_mb_actual:.2f} MB)")
                break
            
            # 将重叠缓冲区和新区块合并
            search_data = overlap_buffer + chunk_data
            processed_bytes += len(chunk_data)
            
            # 查找所有特殊标记的位置
            search_pos = 0
            while True:
                pos = search_data.find(special_token_bytes, search_pos)
                if pos == -1:
                    # 没有找到更多特殊标记
                    # 保留最后 token_len-1 个字节作为重叠缓冲区（以防特殊标记跨缓冲区）
                    if len(search_data) >= token_len - 1:
                        overlap_buffer = bytearray(search_data[-(token_len - 1):])
                        # 将剩余数据添加到当前分块（除了重叠部分）
                        current_chunk_data.extend(search_data[:-(token_len - 1)])
                    else:
                        # 数据太少，全部添加到当前分块
                        current_chunk_data.extend(search_data)
                        overlap_buffer = bytearray()
                    break
                
                # 找到特殊标记，将标记及其之前的内容添加到当前分块
                end_pos = pos + token_len
                current_chunk_data.extend(search_data[:end_pos])
                
                # 检查当前分块是否达到目标大小
                if len(current_chunk_data) >= chunk_size_bytes:
                    # 保存当前分块
                    chunk_file = output_path / f"{base_name}_chunk_{chunk_idx:04d}.txt"
                    with open(chunk_file, 'wb') as out_f:
                        out_f.write(current_chunk_data)
                    chunk_files.append(str(chunk_file))
                    
                    if verbose:
                        chunk_size_mb_actual = len(current_chunk_data) / (1024**2)
                        progress = (processed_bytes / file_size) * 100
                        print(f"  分块 {chunk_idx}: {chunk_file.name} ({chunk_size_mb_actual:.2f} MB) [进度: {progress:.1f}%]")
                    
                    # 开始新分块
                    chunk_idx += 1
                    current_chunk_data = bytearray()
                
                # 继续在剩余数据中查找
                search_data = search_data[end_pos:]
                search_pos = 0
    
    if verbose:
        print(f"  分割完成: 共 {len(chunk_files)} 个分块")
    
    # 验证每个分块文件的末尾是否正确
    verify_chunk_files_end(chunk_files, special_token, verbose)
    
    return chunk_files


def encode_file_with_checkpoint(
    tokenizer: BPETokenizer,
    input_file: str,
    output_file: str,
    dataset_name: str,
    use_parallel: bool = True,
    verbose: bool = True,
) -> tuple[int, int]:
    """
    编码单个文件，支持检查点机制。
    
    Args:
        tokenizer: BPE 分词器
        input_file: 输入文件路径
        output_file: 输出文件路径（.npy）
        dataset_name: 数据集名称（用于显示）
        use_parallel: 是否使用并行处理
        verbose: 是否显示详细信息
        
    Returns:
        (token数量, 数组字节大小)
    """
    # 检查输出文件是否已存在
    if os.path.exists(output_file):
        if verbose:
            print(f"  检查点文件已存在: {output_file}")
            print(f"  跳过编码，直接加载...")
        
        token_array = np.load(output_file)
        token_count = len(token_array)
        array_size = token_array.nbytes
        
        if verbose:
            print(f"  ✓ 加载完成: {token_count:,} tokens, {array_size / (1024**2):.2f} MB")
        
        return token_count, array_size
    
    # 文件不存在，需要编码
    if verbose:
        print(f"  编码 {dataset_name}...")
        print(f"  输入文件: {input_file}")
        print(f"  输出文件: {output_file}")
    
    # 获取文件大小
    file_size = os.path.getsize(input_file)
    if verbose:
        print(f"  文件大小: {file_size / (1024**2):.2f} MB")
    
    # 读取文件内容
    if verbose:
        print(f"  读取文件内容...")
    start_time = time.time()
    with open(input_file, 'r', encoding='utf-8') as f:
        whole_text = f.read()
    read_time = time.time() - start_time
    if verbose:
        print(f"  读取时间: {read_time:.2f} 秒")
    
    # 编码
    if verbose:
        print(f"  开始编码（使用{'并行' if use_parallel else '串行'}处理）...")
    encode_start_time = time.time()
    all_token_ids = tokenizer.encode(whole_text, use_parallel=use_parallel, verbose=verbose)
    encode_time = time.time() - encode_start_time
    if verbose:
        print(f"  编码时间: {encode_time:.2f} 秒")
    
    # 转换为 numpy 数组
    if verbose:
        print(f"  转换为 uint16 numpy 数组...")
    token_array = np.array(all_token_ids, dtype=np.uint16)
    
    token_count = len(token_array)
    array_size = token_array.nbytes
    
    if verbose:
        print(f"  总 token 数: {token_count:,}")
        print(f"  数组大小: {array_size / (1024**2):.2f} MB")
    
    # 验证数据范围
    min_val = int(np.min(token_array))
    max_val = int(np.max(token_array))
    vocab_size = len(tokenizer.vocab)
    
    if verbose:
        print(f"  Token ID 范围: [{min_val}, {max_val}]")
        print(f"  词汇表大小: {vocab_size}")
    
    if max_val >= 2**16:
        print(f"  警告: 发现超出 uint16 范围的 token ID!")
    elif max_val >= vocab_size:
        print(f"  警告: 发现超出词汇表大小的 token ID!")
    else:
        if verbose:
            print(f"  ✓ Token ID 范围在 uint16 和词汇表范围内")
    
    # 保存
    if verbose:
        print(f"  保存到: {output_file}")
    
    # 确保输出目录存在
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.save(output_file, token_array)
    
    saved_size = os.path.getsize(output_file)
    if verbose:
        print(f"  保存的文件大小: {saved_size / (1024**2):.2f} MB")
        print(f"  ✓ {dataset_name} 编码完成!")
    
    return token_count, array_size


def experiment_c_encode_datasets(
    tokenizer: BPETokenizer,
    train_file: str,
    valid_file: str,
    train_output: str,
    valid_output: str,
    split_train: bool = True,
    chunk_size_mb: float = 200.0,
):
    
    special_token = "<|endoftext|>"
    eot_bytes = special_token.encode('utf-8')
    eot_id = tokenizer.bytes_to_id.get(eot_bytes)
    
    if eot_id is None:
        print(f"警告: 特殊标记 {special_token} 不在词汇表中")
    
    # 处理训练集
    print("处理训练集")

    
    train_file_size = os.path.getsize(train_file) if os.path.exists(train_file) else 0
    train_file_size_mb = train_file_size / (1024**2)
    
    if split_train and train_file_size_mb > chunk_size_mb * 1.5:
        # 需要分割训练集
        print(f"训练集文件较大 ({train_file_size_mb:.2f} MB)，将进行分割处理")
        
        # 创建分块目录
        train_chunks_dir = Path(train_output).parent / "train_chunks"
        train_chunks_output_dir = Path(train_output).parent / "train_chunks_encoded"
        train_chunks_dir.mkdir(parents=True, exist_ok=True)
        train_chunks_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查是否已经分割过
        existing_chunks = sorted(train_chunks_dir.glob("*_chunk_*.txt"))
        
        if existing_chunks:
            print(f"  发现已存在的分块文件: {len(existing_chunks)} 个")
            chunk_files = [str(f) for f in existing_chunks]
            # 验证已存在的分块文件
            verify_chunk_files_end(chunk_files, special_token, verbose=True)
        else:
            # 分割文件
            chunk_files = split_file_by_size(
                train_file,
                str(train_chunks_dir),
                chunk_size_mb=chunk_size_mb,
                special_token=special_token,
                verbose=True,
            )
        
        # 编码每个分块（带检查点）
        print(f"\n编码 {len(chunk_files)} 个训练集分块...")
        train_chunk_outputs = []
        total_train_tokens = 0
        total_train_size = 0
        
        for chunk_idx, chunk_file in enumerate(chunk_files):
            chunk_path = Path(chunk_file)
            chunk_output_file = train_chunks_output_dir / f"{chunk_path.stem}.npy"
            train_chunk_outputs.append(str(chunk_output_file))
            
            print(f"\n处理分块 {chunk_idx + 1}/{len(chunk_files)}: {chunk_path.name}")
            chunk_tokens, chunk_size = encode_file_with_checkpoint(
                tokenizer,
                chunk_file,
                str(chunk_output_file),
                f"训练集分块 {chunk_idx + 1}",
                use_parallel=True,
                verbose=True,
            )
            
            total_train_tokens += chunk_tokens
            total_train_size += chunk_size
        
        # 合并所有分块的编码结果
        print(f"\n合并 {len(train_chunk_outputs)} 个训练集分块的编码结果...")
        print(f"  目标文件: {train_output}")
        
        all_train_arrays = []
        for chunk_output in train_chunk_outputs:
            chunk_array = np.load(chunk_output)
            all_train_arrays.append(chunk_array)
        
        # 合并数组
        combined_train_array = np.concatenate(all_train_arrays)
        
        # 保存合并后的结果
        output_path = Path(train_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(train_output, combined_train_array)
        
        train_tokens = len(combined_train_array)
        train_size = combined_train_array.nbytes
        
        print(f"  合并完成: {train_tokens:,} tokens, {train_size / (1024**2):.2f} MB")
        
    else:
        # 不需要分割，直接编码
        train_tokens, train_size = encode_file_with_checkpoint(
            tokenizer,
            train_file,
            train_output,
            "训练集",
            use_parallel=True,
            verbose=True,
        )
    
    valid_tokens, valid_size = encode_file_with_checkpoint(
        tokenizer,
        valid_file,
        valid_output,
        "验证集",
        use_parallel=True,
        verbose=True,
    )
    
    print(f"  训练集: {train_tokens:,} tokens, {train_size / (1024**2):.2f} MB")
    print(f"  验证集: {valid_tokens:,} tokens, {valid_size / (1024**2):.2f} MB")


def main( 
         lab: list[int],
         ):
    # 配置路径
    vocab_path = "tinystories_train_vocab.json"
    merges_path = "tinystories_train_merges.txt"
    valid_file = "data/TinyStoriesV2-GPT4-valid.txt"
    train_file = "data/TinyStoriesV2-GPT4-train.txt"
    
    # 输出路径
    train_output = "data/train_tokenized.npy"
    valid_output = "data/valid_tokenized.npy"
    
    # 检查文件是否存在
    if not os.path.exists(vocab_path):
        print(f"错误: 词汇表文件不存在: {vocab_path}")
        return
    
    if not os.path.exists(merges_path):
        print(f"错误: 合并列表文件不存在: {merges_path}")
        return
    
    if not os.path.exists(valid_file):
        print(f"错误: 验证集文件不存在: {valid_file}")
        return
    
    # 加载 tokenizer
    print("加载 BPE 分词器...")
    print(f"  词汇表: {vocab_path}")
    print(f"  合并列表: {merges_path}")
    tokenizer = BPETokenizer.from_files(
        vocab_path, 
        merges_path, 
        special_tokens=["<|endoftext|>"]
    )
    print(f"  词汇表大小: {len(tokenizer.vocab)}")
    
    # 实验 (a): 压缩比
    if 1 in lab:
        documents = sample_documents(valid_file, num_samples=10, seed=42)
        compression_ratio = experiment_a_compression_ratio(tokenizer, documents)
    
    # 实验 (b): 吞吐量
    if 2 in lab:
        throughput_bytes, throughput_mb = experiment_b_throughput(
            tokenizer, 
            valid_file, 
            sample_size_mb=100
        )

    if 3 in lab:
        # 实验 (c): 编码数据集 
        if not os.path.exists(train_file):
            print(f"警告: 训练集文件不存在: {train_file}")
            pass
        else:
            experiment_c_encode_datasets(
                tokenizer,
                train_file,
                valid_file,
                train_output,
                valid_output,
            )
    
    if 1 in lab:
        print(f"  (a) 压缩比: {compression_ratio:.4f} bytes/token")
    if 2 in lab:
        print(f"  (b) 吞吐量: {throughput_mb:.2f} MB/s ({throughput_bytes:,.0f} bytes/s)")
    if 3 in lab:
        print(f"  (c) 数据集编码: 完成")

if __name__ == "__main__":
    main(lab=[3])

