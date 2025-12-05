import os
import re
import regex
import time
import json
from collections import Counter
from typing import BinaryIO, Iterable, Iterator
import multiprocessing as mp
from tqdm import tqdm

# GPT2 风格的预分词正则表达式模式
PRETOKENIZATION_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    # 初始化词汇表 256 个字节值和特殊标记
    vocab = {}
    token_id = 0
    
    for byte_val in range(256):
        vocab[token_id] = bytes([byte_val])
        token_id += 1
    
    for special_token in special_tokens:
        vocab[token_id] = special_token.encode('utf-8')
        token_id += 1
    
    return vocab


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    # 在特殊标记处对齐分块边界
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)

            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def pre_tokenize_text(
    text: str, 
    special_tokens: list[str], 
    debug: bool = False,
    progress_callback=None,
    chunk_id: int = None,
    stream: bool = False
):
    if not text:
        return [] if not stream else iter([])
    
    if debug:
        print(f"\n[预分词] 开始处理文本 (长度: {len(text)} 字符)")
        print(f"[预分词] 特殊标记: {special_tokens}")
    
    # 在特殊标记处分割文本
    escaped_tokens = [re.escape(token) for token in special_tokens]
    if escaped_tokens:
        pattern = "|".join(escaped_tokens)
        segments = re.split(f"({pattern})", text)
        if debug:
            print(f"[预分词] 在特殊标记处分割: 得到 {len(segments)} 个片段")
            for i, seg in enumerate(segments[:5]):  # 只显示前 5 个
                if seg in special_tokens:
                    print(f"  片段 {i}: <特殊标记: {repr(seg)}>")
                else:
                    print(f"  片段 {i}: {repr(seg[:50])}{'...' if len(seg) > 50 else ''}")
            if len(segments) > 5:
                print(f"  ... (还有 {len(segments) - 5} 个片段)")
    else:
        segments = [text]
        if debug:
            print(f"[预分词] 没有特殊标记，整个文本作为一个片段")
    
    total_segments = len([s for s in segments if s and s not in special_tokens])
    
    estimated_total_tokens = len(text) // 4
    if estimated_total_tokens > 1000000:
        report_interval = 50000
    elif estimated_total_tokens > 100000:
        report_interval = 20000
    else:
        report_interval = 10000
    
    def _generate_tokens():
        pre_tokens_count = 0
        segment_idx = 0
        
        for i, segment in enumerate(segments):
            if not segment:
                segments[i] = None
                continue
            
            # 特殊标记不参与 BPE 训练
            if segment in special_tokens:
                if debug:
                    pass
                segments[i] = None
                continue
            
            if debug and segment_idx < 3:
                print(f"\n[预分词] 处理片段 {segment_idx}: {repr(segment[:100])}{'...' if len(segment) > 100 else ''}")
            
            # 使用正则表达式预分词，转换为字节元组
            segment_pre_tokens = []
            for match in regex.finditer(PRETOKENIZATION_PATTERN, segment):
                pre_token_str = match.group(0)
                pre_token_bytes = pre_token_str.encode('utf-8')
                # 每个字节是一个 bytes 对象
                pre_token_tuple = tuple(bytes([b]) for b in pre_token_bytes)
                segment_pre_tokens.append(pre_token_tuple)
                pre_tokens_count += 1
                
                if progress_callback and pre_tokens_count % report_interval == 0:
                    progress_callback(pre_tokens_count, total_segments, segment_idx, chunk_id)
                
                yield pre_token_tuple
            
            segments[i] = None
            del segment
            
            if debug and segment_idx < 3:
                print(f"  [预分词] 片段 {segment_idx} 得到 {len(segment_pre_tokens)} 个预标记")
                for j, pt in enumerate(segment_pre_tokens[:5]):
                    pt_str = b''.join(pt).decode('utf-8', errors='replace')
                    print(f"    预标记 {j}: {repr(pt_str)} → {pt}")
                if len(segment_pre_tokens) > 5:
                    print(f"    ... (还有 {len(segment_pre_tokens) - 5} 个预标记)")
                del segment_pre_tokens
            
            segment_idx += 1
        
        if progress_callback:
            progress_callback(pre_tokens_count, total_segments, segment_idx, chunk_id)
        
        if debug:
            print(f"\n[预分词] 完成: 总共得到 {pre_tokens_count} 个预标记")
    
    if stream:
        return _generate_tokens()
    else:
        result_list = list(_generate_tokens())
        del segments
        return result_list


def count_pre_tokens(pre_tokens) -> Counter:
    result = Counter()
    for token in pre_tokens:
        result[token] += 1
    return result


def process_chunk(args: tuple) -> Counter:
    if len(args) >= 7:
        input_path, start, end, special_tokens, debug, chunk_id, verbose = args[:7]
        progress_queue = args[7] if len(args) > 7 else None
    else:
        input_path, start, end, special_tokens, debug = args
        chunk_id = None
        verbose = False
        progress_queue = None
    
    if debug:
        print(f"\n[分块处理] 处理分块: 字节位置 {start} 到 {end} (大小: {end-start} 字节)")
    
    with open(input_path, 'rb') as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
        chunk_text = chunk_bytes.decode('utf-8', errors='ignore')
    
    chunk_size_mb = (end - start) / (1024**2)
    estimated_total_tokens = len(chunk_text) // 4
    
    if progress_queue and chunk_id is not None:
        progress_queue.put(('start', chunk_id, chunk_size_mb, estimated_total_tokens))
    
    if debug:
        print(f"  [分块处理] 解码后文本长度: {len(chunk_text)} 字符")
        print(f"  [分块处理] 文本预览: {repr(chunk_text[:100])}{'...' if len(chunk_text) > 100 else ''}")
    
    def progress_callback(processed_tokens, total_segments, current_segment, chunk_id):
        if progress_queue and chunk_id is not None:
            if total_segments > 0:
                segment_progress = (current_segment / total_segments) * 100
            else:
                segment_progress = 0
            progress_queue.put(('progress', chunk_id, processed_tokens, segment_progress, total_segments))
    
    # 使用生成器模式流式处理，节省内存
    pre_tokens_gen = pre_tokenize_text(
        chunk_text, 
        special_tokens, 
        debug=debug,
        progress_callback=progress_callback if (verbose or progress_queue) else None,
        chunk_id=chunk_id,
        stream=True
    )
    
    del chunk_text
    del chunk_bytes
    
    result = count_pre_tokens(pre_tokens_gen)
    del pre_tokens_gen
    
    total_tokens = sum(result.values())
    
    if progress_queue and chunk_id is not None:
        unique_count = len(result)
        total_count = total_tokens
        progress_queue.put(('complete', chunk_id, unique_count, total_count, total_tokens))
    
    if debug:
        print(f"  [分块处理] 完成: 得到 {len(result)} 个唯一预标记，总计数 {sum(result.values())}")
    
    return result


def parallel_pre_tokenize(
    input_path: str,
    special_tokens: list[str],
    num_processes: int | None = None,
    verbose: bool = False,
    debug: bool = False,
) -> Counter:
    if debug:
        print("\n" + "="*80)
        print("并行预分词开始")
        print("="*80)
        print(f"输入文件: {input_path}")
        print(f"特殊标记: {special_tokens}")
    
    sub_step_start = time.time()
    
    if num_processes is None:
        num_processes = mp.cpu_count()
    
    if debug:
        print(f"\n[分块] 使用 {num_processes} 个进程")
    
    # 使用第一个特殊标记作为分块分隔符
    if special_tokens:
        split_token_bytes = special_tokens[0].encode('utf-8')
        if debug:
            print(f"[分块] 使用特殊标记作为分块分隔符: {repr(special_tokens[0])} → {split_token_bytes}")
    else:
        split_token_bytes = b'\n'
        if debug:
            print(f"[分块] 没有特殊标记，使用换行符作为分隔符")
    
    if verbose:
        print("  正在查找分块边界...")
    
    with open(input_path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        f.seek(0)
        
        if verbose:
            print(f"  文件大小: {file_size / (1024**2):.2f} MB")
            print(f"  使用 {num_processes} 个进程并行处理")
        
        boundaries = find_chunk_boundaries(f, num_processes, split_token_bytes)
    
    sub_step_time = time.time() - sub_step_start
    
    num_chunks = len(boundaries) - 1
    if verbose:
        print(f"  找到 {num_chunks} 个分块")
        chunk_sizes_list = [end - start for start, end in zip(boundaries[:-1], boundaries[1:])]
        avg_chunk_size = sum(chunk_sizes_list) / len(chunk_sizes_list) if chunk_sizes_list else 0
        min_chunk_size = min(chunk_sizes_list) if chunk_sizes_list else 0
        max_chunk_size = max(chunk_sizes_list) if chunk_sizes_list else 0
        print(f"  分块大小: 平均 {avg_chunk_size / (1024**2):.2f} MB, 最小 {min_chunk_size / (1024**2):.2f} MB, 最大 {max_chunk_size / (1024**2):.2f} MB")
        print(f"  查找边界耗时: {sub_step_time:.2f}秒")
        print()
    
    chunk_args = [
        (input_path, start, end, special_tokens, debug and i < 2, i + 1, verbose)
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
    ]
    
    sub_step_start = time.time()
    if len(chunk_args) == 1:
        if verbose:
            print("  只有一个分块，直接处理（不使用多进程）")
        result = process_chunk(chunk_args[0])
    else:
        if verbose:
            print(f"  开始并行处理 {len(chunk_args)} 个分块...")
            print()
        
        manager = mp.Manager()
        progress_queue = manager.Queue()
        chunk_pbars = {}
        chunk_info = {}
        
        chunk_args_with_queue = [
            (*args, progress_queue) for args in chunk_args
        ]
        
        with mp.Pool(processes=num_processes) as pool:
            async_results = []
            for idx, chunk_arg in enumerate(chunk_args_with_queue):
                async_result = pool.apply_async(process_chunk, (chunk_arg,))
                async_results.append((idx, async_result))
            
            import threading
            completed_chunk_ids = set()
            
            def update_progress_bars():
                while len(completed_chunk_ids) < len(chunk_args):
                    try:
                        update = progress_queue.get(timeout=0.1)
                        update_type = update[0]
                        chunk_id = update[1]
                        
                        if update_type == 'start':
                            chunk_size_mb, estimated_total = update[2], update[3]
                            chunk_info[chunk_id] = {
                                'size_mb': chunk_size_mb,
                                'estimated_total': estimated_total,
                                'processed': 0,
                                'segment_progress': 0
                            }
                            pbar = tqdm(
                                total=100,
                                desc=f"分块 {chunk_id:2d}",
                                unit="%",
                                position=chunk_id - 1,
                                leave=False,
                                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}% [{elapsed}] {postfix}',
                                ncols=80
                            )
                            pbar.set_postfix({
                                '大小': f'{chunk_size_mb:.1f}MB',
                                '状态': '处理中'
                            })
                            chunk_pbars[chunk_id] = pbar
                            
                        elif update_type == 'progress':
                            processed_tokens, segment_progress, total_segments = update[2], update[3], update[4]
                            if chunk_id in chunk_pbars:
                                chunk_info[chunk_id]['processed'] = processed_tokens
                                chunk_info[chunk_id]['segment_progress'] = segment_progress
                                chunk_pbars[chunk_id].n = int(segment_progress)
                                chunk_pbars[chunk_id].set_postfix({
                                    '大小': f'{chunk_info[chunk_id]["size_mb"]:.1f}MB',
                                    '已处理': f'{processed_tokens:,}',
                                    '片段': f'{segment_progress:.1f}%'
                                })
                                chunk_pbars[chunk_id].refresh()
                                
                        elif update_type == 'complete':
                            unique_count, total_count, total_tokens = update[2], update[3], update[4]
                            completed_chunk_ids.add(chunk_id)
                            if chunk_id in chunk_pbars:
                                chunk_pbars[chunk_id].n = 100
                                chunk_pbars[chunk_id].set_postfix({
                                    '大小': f'{chunk_info[chunk_id]["size_mb"]:.1f}MB',
                                    '状态': '完成',
                                    '唯一': f'{unique_count:,}'
                                })
                                chunk_pbars[chunk_id].refresh()
                    except:
                        pass
            
            progress_thread = threading.Thread(target=update_progress_bars, daemon=True)
            progress_thread.start()
            
            chunk_results = [None] * len(chunk_args)
            for idx, async_result in async_results:
                try:
                    result = async_result.get()
                    chunk_results[idx] = result
                except Exception as e:
                    print(f"错误: 分块 {idx + 1} 处理失败: {e}")
            
            max_wait = 5.0
            wait_time = 0.0
            while len(completed_chunk_ids) < len(chunk_args) and wait_time < max_wait:
                time.sleep(0.1)
                wait_time += 0.1
            
            for pbar in chunk_pbars.values():
                pbar.close()
            
            if verbose:
                print()
        
        if verbose:
            print("  正在合并分块结果...")
        result = Counter()
        valid_chunk_results = [c for c in chunk_results if c is not None]
        if len(valid_chunk_results) < len(chunk_results):
            failed_count = len(chunk_results) - len(valid_chunk_results)
            print(f"  警告: {failed_count} 个分块处理失败，将跳过")
        
        merge_iter = valid_chunk_results
        if verbose:
            total_unique_before = sum(len(c) for c in valid_chunk_results)
            merge_iter = tqdm(valid_chunk_results, desc="  合并结果", unit="分块", leave=False, 
                            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        for chunk_counter in merge_iter:
            result.update(chunk_counter)
        
        if verbose:
            total_unique_after = len(result)
            total_count_after = sum(result.values())
            print(f"  合并完成: {total_unique_after:,} 个唯一预标记, 总计数 {total_count_after:,}")
    
    sub_step_time = time.time() - sub_step_start
    if verbose:
        print(f"  处理分块总耗时: {sub_step_time:.2f}秒")
    
    if debug:
        print("="*80)
        print("并行预分词完成")
        print("="*80 + "\n")
    
    return result


def get_byte_pairs(pre_token: tuple[bytes, ...]) -> list[tuple[bytes, bytes]]:
    if len(pre_token) < 2:
        return []
    return [(pre_token[i], pre_token[i + 1]) for i in range(len(pre_token) - 1)]


def compute_pair_counts(pre_token_counts: Counter, verbose: bool = False) -> Counter:
    pair_counts = Counter()
    items = pre_token_counts.items()
    if verbose:
        items = tqdm(items, desc="计算字节对频率", unit="预标记", leave=False)
    for pre_token, count in items:
        pairs = get_byte_pairs(pre_token)
        for pair in pairs:
            pair_counts[pair] += count
    return pair_counts


def merge_pre_token(
    pre_token: tuple[bytes, ...],
    pair: tuple[bytes, bytes],
) -> tuple[bytes, ...]:
    if len(pre_token) < 2:
        return pre_token
    
    result = []
    i = 0
    while i < len(pre_token):
        if i < len(pre_token) - 1 and pre_token[i] == pair[0] and pre_token[i + 1] == pair[1]:
            # 合并匹配的字节对
            merged = pair[0] + pair[1]
            result.append(merged)
            i += 2
        else:
            result.append(pre_token[i])
            i += 1
    
    return tuple(result)


def train_bpe_merges(
    pre_token_counts: Counter,
    vocab: dict[int, bytes],
    max_merges: int,
    verbose: bool = False,
    debug: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # BPE 训练：迭代合并频率最高的字节对
    merges = []
    current_vocab = vocab.copy()
    next_token_id = max(current_vocab.keys()) + 1 if current_vocab else 0
    
    if debug:
        print("\n" + "="*80)
        print("BPE 训练开始")
        print("="*80)
        print(f"初始词汇表大小: {len(current_vocab)}")
        print(f"唯一预标记数: {len(pre_token_counts)}")
        print(f"总预标记数: {sum(pre_token_counts.values())}")
        print(f"最大合并次数: {max_merges}")
        print("="*80 + "\n")
    
    current_pre_token_counts = pre_token_counts.copy()
    
    # 初始化：计算所有字节对的频率
    init_start = time.time()
    pair_counts = compute_pair_counts(current_pre_token_counts, verbose=verbose)
    init_time = time.time() - init_start
    
    if debug:
        print(f"[初始化] 计算初始字节对频率: {len(pair_counts)} 个不同的对")
        print(f"[初始化] 耗时: {init_time:.4f}秒")
        top_pairs = sorted(pair_counts.items(), key=lambda x: (-x[1], x[0]))[:10]
        print(f"[初始化] 前 10 个最常见的字节对:")
        for (a, b), count in top_pairs:
            print(f"  {repr(a)} + {repr(b)}: {count} 次")
        print()
    
    find_max_time = 0
    update_time = 0
    
    merge_range = range(max_merges)
    if verbose:
        merge_range = tqdm(merge_range, desc="BPE 合并训练", unit="合并", total=max_merges)
    for merge_iter in merge_range:
        if not pair_counts:
            if debug:
                print(f"[合并 {merge_iter+1}] 没有更多字节对可以合并，提前结束")
            break
        
        if debug and merge_iter < 3:
            print(f"\n{'='*80}")
            print(f"合并迭代 {merge_iter + 1}/{max_merges}")
            print(f"{'='*80}")
        
        # 找到频率最高的字节对，相同频率时选择字典序最大的
        sub_step_start = time.time()
        max_count = max(pair_counts.values())
        candidates = [pair for pair, count in pair_counts.items() if count == max_count]
        best_pair = max(candidates)
        find_max_time += time.time() - sub_step_start
        
        if debug and merge_iter < 3:
            print(f"[步骤 2a] 找到最佳合并对:")
            print(f"  候选对（频率={max_count}）: {len(candidates)} 个")
            print(f"  选择的对: {repr(best_pair[0])} + {repr(best_pair[1])} = {repr(best_pair[0] + best_pair[1])}")
            print(f"  频率: {max_count}")
        
        merged_token = best_pair[0] + best_pair[1]
        current_vocab[next_token_id] = merged_token
        merges.append(best_pair)
        
        if debug and merge_iter < 3:
            print(f"[步骤 2b] 添加到词汇表:")
            print(f"  Token ID {next_token_id}: {repr(merged_token)}")
            print(f"  当前词汇表大小: {len(current_vocab)}")
        
        next_token_id += 1
        
        # 增量更新：只处理包含 best_pair 的预标记
        sub_step_start = time.time()
        
        affected_count = 0
        total_affected_instances = 0
        
        new_pre_token_counts = Counter()
        updated_pairs_to_remove = Counter()
        updated_pairs_to_add = Counter()
        
        for pre_token, count in current_pre_token_counts.items():
            pairs = get_byte_pairs(pre_token)
            if best_pair in pairs:
                affected_count += 1
                total_affected_instances += count
                
                if debug and merge_iter < 3 and affected_count <= 3:
                    print(f"\n[步骤 2c] 处理受影响的预标记 #{affected_count}:")
                    print(f"  原始预标记: {pre_token} (出现 {count} 次)")
                    print(f"  原始字节对: {pairs}")
                
                new_pre_token = merge_pre_token(pre_token, best_pair)
                new_pre_token_counts[new_pre_token] += count
                
                if debug and merge_iter < 3 and affected_count <= 3:
                    new_pairs = get_byte_pairs(new_pre_token)
                    print(f"  合并后: {new_pre_token} (出现 {count} 次)")
                    print(f"  新字节对: {new_pairs}")
                
                # 记录需要移除的旧对和添加的新对
                for old_pair in pairs:
                    updated_pairs_to_remove[old_pair] += count
                
                new_pairs = get_byte_pairs(new_pre_token)
                for new_pair in new_pairs:
                    updated_pairs_to_add[new_pair] += count
            else:
                new_pre_token_counts[pre_token] += count
        
        if debug and merge_iter < 3:
            print(f"\n[步骤 2c] 更新统计:")
            print(f"  受影响的唯一预标记数: {affected_count}")
            print(f"  受影响的预标记实例总数: {total_affected_instances}")
            print(f"  需要移除的字节对类型数: {len(updated_pairs_to_remove)}")
            print(f"  需要添加的字节对类型数: {len(updated_pairs_to_add)}")
        
        # 增量更新字节对计数
        pairs_before = len(pair_counts)
        
        for pair, count in updated_pairs_to_remove.items():
            pair_counts[pair] -= count
            if pair_counts[pair] <= 0:
                del pair_counts[pair]
        
        for pair, count in updated_pairs_to_add.items():
            pair_counts[pair] = pair_counts.get(pair, 0) + count
        
        pairs_after = len(pair_counts)
        
        if debug and merge_iter < 3:
            print(f"\n[步骤 2d] 更新字节对计数:")
            print(f"  更新前字节对类型数: {pairs_before}")
            print(f"  更新后字节对类型数: {pairs_after}")
            print(f"  变化: {pairs_after - pairs_before:+d}")
        
        current_pre_token_counts = new_pre_token_counts
        update_time += time.time() - sub_step_start
        
        if debug and merge_iter < 3:
            print(f"\n[合并 {merge_iter+1} 完成] 耗时: {time.time() - sub_step_start:.4f}秒")
        
        if verbose and hasattr(merge_range, 'set_postfix'):
            merge_range.set_postfix({
                '词汇表大小': len(current_vocab),
                '字节对数': len(pair_counts)
            })
    
    if debug:
        print(f"\n{'='*80}")
        print("BPE 训练完成")
        print(f"{'='*80}")
        print(f"最终词汇表大小: {len(current_vocab)}")
        print(f"执行合并次数: {len(merges)}")
        print(f"最终唯一预标记数: {len(current_pre_token_counts)}")
        print(f"{'='*80}\n")
    
    if verbose:
        print(f"  [性能] 初始化对计数: {init_time:.3f}秒")
        print(f"  [性能] 查找最大对: {find_max_time:.3f}秒")
        print(f"  [性能] 增量更新: {update_time:.3f}秒")
        print(f"  [性能] 平均每次合并: {(find_max_time + update_time) / len(merges) * 1000:.2f}毫秒" if merges else "")
    
    return current_vocab, merges


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    verbose: bool = False,
    debug: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    total_start = time.time()
    
    if verbose:
        print("步骤 1/3: 初始化词汇表...")
    step_start = time.time()
    vocab = initialize_vocab(special_tokens)
    initial_vocab_size = len(vocab)
    step_time = time.time() - step_start
    if verbose:
        print(f"  完成 (耗时: {step_time:.3f}秒, 词汇表大小: {initial_vocab_size})")
        print()
    
    max_merges = vocab_size - initial_vocab_size
    
    if max_merges <= 0:
        if verbose:
            print(f"[性能] 总时间: {time.time() - total_start:.3f}秒")
        return vocab, []
    
    if verbose:
        print("步骤 2/3: 并行预分词...")
        print("  正在对文本进行预分词和分块处理...")
    step_start = time.time()
    pre_token_counts = parallel_pre_tokenize(input_path, special_tokens, verbose=verbose, debug=debug)
    step_time = time.time() - step_start
    num_pre_tokens = len(pre_token_counts)
    total_pre_token_count = sum(pre_token_counts.values())
    if verbose:
        print(f"  完成 (耗时: {step_time:.3f}秒)")
        print(f"    唯一预标记数: {num_pre_tokens:,}, 总预标记数: {total_pre_token_count:,}")
        print()
    
    if verbose:
        print("步骤 3/3: BPE 合并训练...")
        print(f"  正在执行 {max_merges} 次合并操作...")
    step_start = time.time()
    final_vocab, merges = train_bpe_merges(pre_token_counts, vocab, max_merges, verbose=verbose, debug=debug)
    step_time = time.time() - step_start
    if verbose:
        print(f"  完成 (耗时: {step_time:.3f}秒, 执行了 {len(merges)} 次合并)")
        print()
    
    total_time = time.time() - total_start
    if verbose:
        print(f"[性能] 总时间: {total_time:.3f}秒")
    
    return final_vocab, merges


def bytes_to_unicode() -> dict[int, str]:
    # GPT2 风格的字节到 Unicode 映射 用于序列化
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    # 其余字节映射到 chr 256 n
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    return dict(zip(bs, characters))


def bytes_to_unicode_string(token_bytes: bytes, byte_to_unicode: dict[int, str] | None = None) -> str:
    if byte_to_unicode is None:
        byte_to_unicode = bytes_to_unicode()
    return "".join(byte_to_unicode[b] for b in token_bytes)


def unicode_string_to_bytes(unicode_str: str, byte_to_unicode: dict[int, str] | None = None) -> bytes:
    if byte_to_unicode is None:
        byte_to_unicode = bytes_to_unicode()
    unicode_to_byte = {v: k for k, v in byte_to_unicode.items()}
    return bytes([unicode_to_byte[c] for c in unicode_str])


def save_bpe_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike,
) -> None:
    byte_to_unicode_map = bytes_to_unicode()
    
    vocab_reversed = {}
    for token_id, token_bytes in vocab.items():
        token_str = bytes_to_unicode_string(token_bytes, byte_to_unicode_map)
        vocab_reversed[token_str] = token_id
    
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab_reversed, f, ensure_ascii=False, indent=2)
    
    with open(merges_path, 'w', encoding='utf-8') as f:
        for token1_bytes, token2_bytes in merges:
            token1_str = bytes_to_unicode_string(token1_bytes, byte_to_unicode_map)
            token2_str = bytes_to_unicode_string(token2_bytes, byte_to_unicode_map)
            f.write(f"{token1_str} {token2_str}\n")


def load_bpe_tokenizer(
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    byte_to_unicode_map = bytes_to_unicode()
    
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab_reversed = json.load(f)
    
    vocab = {}
    for token_str, token_id in vocab_reversed.items():
        token_bytes = unicode_string_to_bytes(token_str, byte_to_unicode_map)
        vocab[token_id] = token_bytes
    
    merges = []
    with open(merges_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 2:
                token1_str, token2_str = parts
                token1_bytes = unicode_string_to_bytes(token1_str, byte_to_unicode_map)
                token2_bytes = unicode_string_to_bytes(token2_str, byte_to_unicode_map)
                merges.append((token1_bytes, token2_bytes))
    
    return vocab, merges


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab.copy()
        self.merges = merges.copy()
        
        self.bytes_to_id = {token_bytes: token_id for token_id, token_bytes in self.vocab.items()}
        
        self.special_tokens = special_tokens or []
        self.special_token_bytes = {}
        for special_token in self.special_tokens:
            special_bytes = special_token.encode('utf-8')
            if special_bytes not in self.bytes_to_id:
                new_id = max(self.vocab.keys()) + 1 if self.vocab else 0
                self.vocab[new_id] = special_bytes
                self.bytes_to_id[special_bytes] = new_id
            self.special_token_bytes[special_token] = special_bytes
    
    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ):
        vocab, merges = load_bpe_tokenizer(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)
    
    def _apply_merges(self, pre_token_bytes: list[bytes]) -> list[bytes]:
        # 按顺序应用 BPE 合并规则
        tokens = [bytes([b]) for b in pre_token_bytes]
        
        for merge_pair in self.merges:
            token1, token2 = merge_pair
            
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == token1 and tokens[i + 1] == token2:
                    merged = token1 + token2
                    tokens[i] = merged
                    tokens.pop(i + 1)
                    # 不增加 i，可能还有更多合并
                else:
                    i += 1
        
        return tokens
    
    def _encode_pre_token(self, pre_token: str) -> list[int]:
        if pre_token in self.special_token_bytes:
            special_bytes = self.special_token_bytes[pre_token]
            return [self.bytes_to_id[special_bytes]]
        
        pre_token_bytes = list(pre_token.encode('utf-8'))
        merged_tokens = self._apply_merges(pre_token_bytes)
        
        token_ids = []
        for token_bytes in merged_tokens:
            if token_bytes in self.bytes_to_id:
                token_ids.append(self.bytes_to_id[token_bytes])
            else:
                # 回退到单个字节
                for b in token_bytes:
                    single_byte = bytes([b])
                    if single_byte in self.bytes_to_id:
                        token_ids.append(self.bytes_to_id[single_byte])
        
        return token_ids
    
    def _encode_segment(self, segment: str, is_special: bool) -> list[int]:
        if not segment:
            return []
        
        if is_special:
            special_bytes = self.special_token_bytes[segment]
            return [self.bytes_to_id[special_bytes]]
        else:
            pre_tokens = pre_tokenize_text(segment, [])
            
            token_ids = []
            for pre_token_tuple in pre_tokens:
                # 将字节元组转换为字节值列表
                pre_token_bytes_list = []
                for single_byte_bytes in pre_token_tuple:
                    if len(single_byte_bytes) == 1:
                        pre_token_bytes_list.append(single_byte_bytes[0])
                    else:
                        pre_token_bytes_list.extend(single_byte_bytes)
                
                merged_tokens = self._apply_merges(pre_token_bytes_list)
                
                for token_bytes in merged_tokens:
                    if token_bytes in self.bytes_to_id:
                        token_ids.append(self.bytes_to_id[token_bytes])
                    else:
                        # 回退到单个字节
                        for b in token_bytes:
                            single_byte = bytes([b])
                            if single_byte in self.bytes_to_id:
                                token_ids.append(self.bytes_to_id[single_byte])
            
            return token_ids
    
    def encode(
        self, 
        text: str, 
        verbose: bool = False,
        num_processes: int | None = None,
        use_parallel: bool = False,
    ) -> list[int]:
        if not self.special_tokens:
            segments = [text]
            segment_is_special = [False]
        else:
            if len(self.special_tokens) == 1:
                special_token = self.special_tokens[0]
                parts = text.split(special_token)
                segments = []
                segment_is_special = []
                for i, part in enumerate(parts):
                    segments.append(part)
                    segment_is_special.append(False)
                    if i < len(parts) - 1:
                        segments.append(special_token)
                        segment_is_special.append(True)
            else:
                # 按长度从长到短排序，优先匹配长标记
                sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
                
                patterns = []
                for idx, token in enumerate(sorted_special_tokens):
                    escaped = re.escape(token)
                    patterns.append(f"(?P<special{idx}>{escaped})")
                
                pattern = "|".join(patterns)
                regex_pattern = re.compile(pattern)
                
                matches = []
                for match in regex_pattern.finditer(text):
                    matched_token = None
                    for idx, token in enumerate(sorted_special_tokens):
                        if match.group(f"special{idx}"):
                            matched_token = token
                            break
                    if matched_token:
                        matches.append((match.start(), match.end(), matched_token))
                
                matches.sort(key=lambda x: x[0])
                
                segments = []
                segment_is_special = []
                last_pos = 0
                
                for start, end, matched_token in matches:
                    if start > last_pos:
                        segments.append(text[last_pos:start])
                        segment_is_special.append(False)
                    
                    segments.append(matched_token)
                    segment_is_special.append(True)
                    last_pos = end
                
                if last_pos < len(text):
                    segments.append(text[last_pos:])
                    segment_is_special.append(False)
        
        if verbose:
            print(f"  编码文本: {text[:100]}...")
            print(f"  分割为 {len(segments)} 个片段")
        
        
        if num_processes is None:
            num_processes = mp.cpu_count()
        
        if len(segments) <= 1 or not use_parallel or num_processes == 1:
            token_ids = []
            iter_segments = zip(segments, segment_is_special)
            if verbose:
                iter_segments = tqdm(iter_segments, desc="编码文本", leave=False, total=len(segments))
            for segment, is_special in iter_segments:
                token_ids.extend(self._encode_segment(segment, is_special))
            return token_ids
        
        # 将片段均匀分配给各个进程
        total_segments = len(segments)
        base_segments_per_process = total_segments // num_processes
        remainder = total_segments % num_processes
        
        segment_groups = []
        segment_idx = 0
        
        for group_idx in range(num_processes):
            if group_idx < remainder:
                group_size = base_segments_per_process + 1
            else:
                group_size = base_segments_per_process
            
            group_segments = segments[segment_idx:segment_idx + group_size]
            group_is_special = segment_is_special[segment_idx:segment_idx + group_size]
            segment_groups.append((group_idx, group_segments, group_is_special))
            segment_idx += group_size
        
        if verbose:
            print(f"  使用 {num_processes} 个进程并行处理 {len(segment_groups)} 个片段组")
            print()
        
        chunk_args = [
            (group_idx, group_segments, group_is_special, self.vocab, self.merges, self.special_tokens)
            for group_idx, group_segments, group_is_special in segment_groups
        ]
        
        if len(chunk_args) == 1:
            _, token_ids = encode_segment_group(chunk_args[0])
            return token_ids
        
        if verbose:
            manager = mp.Manager()
            progress_queue = manager.Queue()
            group_pbars = {}
            group_info = {}
            
            chunk_args_with_queue = [
                (*args, progress_queue) for args in chunk_args
            ]
            
            with mp.Pool(processes=num_processes) as pool:
                async_results = []
                for idx, chunk_arg in enumerate(chunk_args_with_queue):
                    async_result = pool.apply_async(encode_segment_group, (chunk_arg,))
                    async_results.append((idx, async_result))
                
                import threading
                completed_group_ids = set()
                
                def update_progress_bars():
                    while len(completed_group_ids) < len(chunk_args):
                        try:
                            update = progress_queue.get(timeout=0.1)
                            update_type = update[0]
                            group_id = update[1]
                            
                            if update_type == 'start':
                                total_segments, total_chars = update[2], update[3]
                                group_info[group_id] = {
                                    'total_segments': total_segments,
                                    'total_chars': total_chars,
                                    'processed_segments': 0,
                                    'processed_chars': 0,
                                    'segment_progress': 0
                                }
                                pbar = tqdm(
                                    total=100,
                                    desc=f"进程 {group_id:2d}",
                                    unit="%",
                                    position=group_id,
                                    leave=False,
                                    bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}% [{elapsed}] {postfix}',
                                    ncols=80
                                )
                                pbar.set_postfix({
                                    '片段数': f'{total_segments}',
                                    '字符数': f'{total_chars:,}',
                                    '状态': '处理中'
                                })
                                group_pbars[group_id] = pbar
                                
                            elif update_type == 'progress':
                                processed_segments, segment_progress, total_segments, processed_chars = update[2], update[3], update[4], update[5]
                                if group_id in group_pbars:
                                    group_info[group_id]['processed_segments'] = processed_segments
                                    group_info[group_id]['processed_chars'] = processed_chars
                                    group_info[group_id]['segment_progress'] = segment_progress
                                    group_pbars[group_id].n = int(segment_progress)
                                    group_pbars[group_id].set_postfix({
                                        '片段': f'{processed_segments}/{total_segments}',
                                        '字符': f'{processed_chars:,}',
                                        '进度': f'{segment_progress:.1f}%'
                                    })
                                    group_pbars[group_id].refresh()
                                    
                            elif update_type == 'complete':
                                processed_segments, total_segments, total_tokens = update[2], update[3], update[4]
                                completed_group_ids.add(group_id)
                                if group_id in group_pbars:
                                    group_pbars[group_id].n = 100
                                    group_pbars[group_id].set_postfix({
                                        '片段': f'{processed_segments}/{total_segments}',
                                        '状态': '完成',
                                        'Token数': f'{total_tokens:,}'
                                    })
                                    group_pbars[group_id].refresh()
                        except:
                            pass
                
                progress_thread = threading.Thread(target=update_progress_bars, daemon=True)
                progress_thread.start()
                
                group_results = [None] * len(chunk_args)
                for idx, async_result in async_results:
                    try:
                        result = async_result.get()
                        group_results[idx] = result
                    except Exception as e:
                        print(f"错误: 进程组 {idx} 处理失败: {e}")
                
                max_wait = 5.0
                wait_time = 0.0
                while len(completed_group_ids) < len(chunk_args) and wait_time < max_wait:
                    time.sleep(0.1)
                    wait_time += 0.1
                
                for pbar in group_pbars.values():
                    pbar.close()
                
                if verbose:
                    print()
                
                group_results.sort(key=lambda x: x[0] if x is not None else -1)
                token_ids = []
                for result in group_results:
                    if result is not None:
                        _, group_token_ids = result
                        token_ids.extend(group_token_ids)
        else:
            with mp.Pool(processes=num_processes) as pool:
                results = pool.map(encode_segment_group, chunk_args)
            
            results.sort(key=lambda x: x[0])
            token_ids = []
            for _, group_token_ids in results:
                token_ids.extend(group_token_ids)
        
        return token_ids
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            token_ids = self.encode(text)
            for token_id in token_ids:
                yield token_id
    
    def decode(self, ids: list[int]) -> str:
        byte_sequences = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_sequences.append(self.vocab[token_id])
            else:
                continue
        
        if not byte_sequences:
            return ""
        
        all_bytes = b''.join(byte_sequences)
        
        try:
            return all_bytes.decode('utf-8', errors='replace')
        except Exception:
            return '\ufffd' * len(all_bytes)


def encode_chunk(args: tuple) -> list[int]:
    vocab_path, merges_path, chunk_text, special_tokens = args
    
    tokenizer = BPETokenizer.from_files(vocab_path, merges_path, special_tokens=special_tokens)
    
    all_token_ids = []
    eot_bytes = "<|endoftext|>".encode('utf-8')
    eot_id = tokenizer.bytes_to_id.get(eot_bytes)
    
    lines = chunk_text.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            continue
        token_ids = tokenizer.encode(line)
        all_token_ids.extend(token_ids)
        if eot_id is not None:
            all_token_ids.append(eot_id)
    
    return all_token_ids


def encode_chunk_with_idx(args: tuple) -> tuple[int, list[int]]:
    idx, chunk_arg = args
    result = encode_chunk(chunk_arg)
    return (idx, result)


def encode_segment_group(args: tuple) -> tuple[int, list[int]]:
    if len(args) >= 7:
        group_idx, segments_group, is_special_group, vocab, merges, special_tokens, progress_queue = args
    else:
        group_idx, segments_group, is_special_group, vocab, merges, special_tokens = args
        progress_queue = None
    
    tokenizer = BPETokenizer(vocab, merges, special_tokens)
    
    total_segments = len(segments_group)
    total_chars = sum(len(seg) for seg in segments_group)
    
    if progress_queue is not None:
        progress_queue.put(('start', group_idx, total_segments, total_chars))
    
    token_ids = []
    processed_segments = 0
    processed_chars = 0
    last_reported_chars = 0
    
    if total_chars > 1000000:
        report_interval = 50000
    elif total_chars > 100000:
        report_interval = 20000
    else:
        report_interval = 10000
    
    for segment_idx, (segment, is_special) in enumerate(zip(segments_group, is_special_group)):
        segment_token_ids = tokenizer._encode_segment(segment, is_special)
        token_ids.extend(segment_token_ids)
        
        processed_segments += 1
        processed_chars += len(segment)
        
        is_last_segment = (segment_idx == len(segments_group) - 1)
        if progress_queue is not None and ((processed_chars - last_reported_chars) >= report_interval or is_last_segment):
            segment_progress = (processed_segments / total_segments) * 100 if total_segments > 0 else 0
            progress_queue.put(('progress', group_idx, processed_segments, segment_progress, total_segments, processed_chars))
            last_reported_chars = processed_chars
    
    if progress_queue is not None:
        total_tokens = len(token_ids)
        progress_queue.put(('complete', group_idx, processed_segments, total_segments, total_tokens))
    
    return (group_idx, token_ids)


def parallel_encode_file(
    text_file: str,
    vocab_path: str,
    merges_path: str,
    special_tokens: list[str] | None = None,
    num_processes: int | None = None,
    verbose: bool = False,
) -> list[int]:
    if special_tokens is None:
        special_tokens = ["<|endoftext|>"]

    if num_processes is None:
        num_processes = mp.cpu_count()
    
    file_size = os.path.getsize(text_file)
    
    if special_tokens:
        split_token_bytes = special_tokens[0].encode('utf-8')
    else:
        split_token_bytes = b'\n'
    
    with open(text_file, 'rb') as f:
        boundaries = find_chunk_boundaries(f, num_processes, split_token_bytes)
    
    num_chunks = len(boundaries) - 1
    if verbose:
        print(f"将文件分成 {num_chunks} 个分块，使用 {num_processes} 个进程并行编码...")
        print(f"文件大小: {file_size / (1024**2):.2f} MB")
    
    chunk_args = []
    chunk_sizes = []
    with open(text_file, 'rb') as f:
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            chunk_size = end - start
            chunk_sizes.append(chunk_size)
            f.seek(start)
            chunk_bytes = f.read(chunk_size)
            try:
                chunk_text = chunk_bytes.decode('utf-8', errors='ignore')
            except Exception:
                chunk_text = chunk_bytes.decode('utf-8', errors='replace')
            chunk_args.append((vocab_path, merges_path, chunk_text, special_tokens))
    
    if len(chunk_args) == 1:
        all_token_ids = encode_chunk(chunk_args[0])
    else:
        start_time = time.time()
        processed_bytes = 0
        completed_chunks = 0
        
        with mp.Pool(processes=num_processes) as pool:
            if verbose:
                chunk_results_dict = {}
                chunk_pbars = []
                chunk_start_times = {}
                
                for i in range(num_chunks):
                    chunk_size_mb = chunk_sizes[i] / (1024**2)
                    pbar = tqdm(
                        total=1,
                        desc=f"分块 {i+1:2d}/{num_chunks}",
                        unit="",
                        position=i,
                        leave=False,
                        bar_format='{desc}: {bar}| {elapsed} {postfix}',
                        ncols=100,
                        miniters=0,
                        mininterval=0.1
                    )
                    pbar.set_postfix({'大小': f'{chunk_size_mb:.2f} MB', '状态': '等待中...'})
                    chunk_pbars.append(pbar)
                    chunk_start_times[i] = time.time()
                
                chunk_args_with_idx = [(i, chunk_arg) for i, chunk_arg in enumerate(chunk_args)]
                async_results = []
                for idx, chunk_arg_with_idx in enumerate(chunk_args_with_idx):
                    async_result = pool.apply_async(encode_chunk_with_idx, (chunk_arg_with_idx,))
                    async_results.append((idx, async_result))
                    chunk_pbars[idx].set_postfix({'大小': f'{chunk_sizes[idx] / (1024**2):.2f} MB', '状态': '处理中...'})
                    chunk_pbars[idx].refresh()
                
                import threading
                refresh_thread = None
                
                def refresh_bars():
                    while completed_chunks < num_chunks:
                        for i, pbar in enumerate(chunk_pbars):
                            if i not in chunk_results_dict:
                                elapsed = time.time() - chunk_start_times[i]
                                if elapsed > 0:
                                    chunk_size_mb = chunk_sizes[i] / (1024**2)
                                    estimated_rate = chunk_size_mb / elapsed * 60 if elapsed > 0.1 else 0
                                    pbar.set_postfix({
                                        '大小': f'{chunk_size_mb:.2f} MB',
                                        '状态': '处理中...',
                                        '已用': f'{elapsed:.1f}s',
                                        '速率': f'{estimated_rate:.1f} MB/min' if estimated_rate > 0 else '计算中...'
                                    })
                                pbar.refresh()
                        time.sleep(0.3)
                
                refresh_thread = threading.Thread(target=refresh_bars, daemon=True)
                refresh_thread.start()
                
                while completed_chunks < num_chunks:
                    for idx, async_result in async_results:
                        if idx not in chunk_results_dict and async_result.ready():
                            try:
                                result_idx, result = async_result.get(timeout=0.1)
                                chunk_results_dict[result_idx] = result
                                completed_chunks += 1
                                processed_bytes += chunk_sizes[result_idx]
                                
                                chunk_pbars[result_idx].update(1)
                                elapsed_chunk = time.time() - chunk_start_times[result_idx]
                                if elapsed_chunk > 0:
                                    chunk_speed = (chunk_sizes[result_idx] / elapsed_chunk / (1024**2)) * 60
                                    chunk_pbars[result_idx].set_postfix({
                                        '大小': f'{chunk_sizes[result_idx] / (1024**2):.2f} MB',
                                        '状态': '完成',
                                        '速度': f'{chunk_speed:.1f} MB/min'
                                    })
                                chunk_pbars[result_idx].refresh()
                            except Exception:
                                pass
                    time.sleep(0.1)
                
                elapsed = time.time() - start_time
                if elapsed > 0:
                    speed_mb_min = (processed_bytes / elapsed / (1024**2)) * 60
                    progress_pct = processed_bytes / file_size * 100
                    print(f"\n总体进度: {progress_pct:.1f}% | 速度: {speed_mb_min:.1f} MB/min | 已处理: {processed_bytes / (1024**2):.1f} MB / {file_size / (1024**2):.1f} MB")
                
                for pbar in chunk_pbars:
                    pbar.close()
                
                chunk_results = [chunk_results_dict[i] for i in range(num_chunks)]
            else:
                chunk_results = pool.map(encode_chunk, chunk_args)
        
        all_token_ids = []
        for chunk_token_ids in chunk_results:
            all_token_ids.extend(chunk_token_ids)
    
    return all_token_ids


# 为了符合 adapters 要求，添加别名
Tokenizer = BPETokenizer

