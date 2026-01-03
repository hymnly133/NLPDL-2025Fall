import json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
from vllm import LLM, SamplingParams, RequestOutput
from vllm.logprobs import SampleLogprobs
from data import drgrpo_grader
from zero_shot import (
    get_prompts_with_metadata,
    MODEL_NAME,
    SAVE_DIR,
    DATA_DIR,
    PROMPT_TEMPLATE_PATH,
)

# 评估的 N 值
N_VALUES = [1, 4, 8, 16]
# 创建一个类似 vLLM 输出格式的对象
class MockOutput:
    def __init__(self, text):
        self.text = text
        self.logprobs = None  # N=1 时不需要 logprobs

class MockRequestOutput:
    def __init__(self, text):
        self.outputs = [MockOutput(text)]

def load_zero_shot_results() -> List[Dict]:
    """加载零样本脚本的结果（用于 N=1）"""
    results_path = SAVE_DIR / "results.jsonl"
    if not results_path.exists():
        raise FileNotFoundError(
            f"零样本结果文件不存在: {results_path}。请先运行 zero_shot.py"
        )
    
    results = []
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(json.loads(line))
    return results


def compute_average_log_prob(logprobs_list: List[Dict[int, SampleLogprobs]] | None) -> float:
    """
    计算生成序列的平均对数概率（归一化对数似然）
    
    Args:
        logprobs_list: vLLM 返回的 logprobs 列表，每个元素是一个字典
                      字典的键是 token_id，值是该 token 的对数概率
                      根据 vLLM/OpenAI API 约定，被采样的 token 的对数概率总是包含在字典中
                      当 logprobs=k 时，字典包含被采样 token 的对数概率和最多 k 个其他候选
    
    Returns:
        平均对数概率（每个 token 的平均对数概率）
    """
    if not logprobs_list:
        return float("-inf")
    
    total_log_prob = 0.0
    count = 0
    # print(logprobs_list)
    
    for token_logprobs in logprobs_list:
        if token_logprobs is None:
            continue
        for _, log_prob in token_logprobs.items():
            total_log_prob += log_prob.logprob
            count += 1
            #只取第一个就行
            break

    if count == 0:
        return float("-inf")

    return total_log_prob / count


def generate_n_samples(
    prompts: List[str], n: int, llm: LLM, sampling_params: SamplingParams
) -> List[List[RequestOutput]]:
    """
    为每个 prompt 生成 N 个样本
    
    Args:
        prompts: prompt 列表
        n: 每个 prompt 生成的样本数
        llm: vLLM 模型实例
        sampling_params: 采样参数
    
    Returns:
        每个 prompt 的 N 个样本列表
    """
    # 将每个 prompt 重复 N 次
    expanded_prompts = []
    for prompt in prompts:
        expanded_prompts.extend([prompt] * n)
    
    # 生成所有样本
    all_results = llm.generate(expanded_prompts, sampling_params)
    
    # 重新组织结果：每个 prompt 的 N 个样本
    results_per_prompt: List[List[RequestOutput]] = []
    for i in range(len(prompts)):
        start_idx = i * n
        end_idx = (i + 1) * n
        results_per_prompt.append(all_results[start_idx:end_idx])
    
    return results_per_prompt


def evaluate_pass_at_n(
    results_per_prompt: List[List[RequestOutput | MockRequestOutput]], ground_truths: List[str]
) -> float:
    """
    评估 pass@N 准确率
    
    Args:
        results_per_prompt: 每个 prompt 的 N 个样本列表
        ground_truths: 每个 prompt 的真实答案列表
    
    Returns:
        pass@N 准确率
    """
    correct_count = 0
    total = len(results_per_prompt)
    
    for i, samples in enumerate(results_per_prompt):
        ground_truth = ground_truths[i]
        # 检查至少有一个样本是否正确
        has_correct = False
        for sample in samples:
            text = sample.outputs[0].text
            reward = drgrpo_grader.r1_zero_reward_fn(text, ground_truth, fast=False)
            if reward["reward"] == 1:
                has_correct = True
                break
        
        if has_correct:
            correct_count += 1
    
    return correct_count / total if total > 0 else 0.0


def evaluate_best_at_n(
    results_per_prompt: List[List[RequestOutput | MockRequestOutput]], ground_truths: List[str]
) -> float:
    """
    评估 Best@N 准确率
    
    使用归一化对数似然（平均对数概率）选择最佳样本
    
    Args:
        results_per_prompt: 每个 prompt 的 N 个样本列表
        ground_truths: 每个 prompt 的真实答案列表
    
    Returns:
        Best@N 准确率
    """
    correct_count = 0
    total = len(results_per_prompt)
    
    for i, samples in enumerate(results_per_prompt):
        ground_truth = ground_truths[i]
        
        # 计算每个样本的平均对数概率
        sample_scores = []
        for sample in samples:
            # 获取 logprobs
            # vLLM 的 logprobs 在 outputs[0].logprobs 中
            # logprobs 是一个列表，每个元素对应一个生成的 token
            # 每个元素是一个字典 {token_id: log_prob}
            logprobs = None
            if hasattr(sample, 'outputs') and len(sample.outputs) > 0:
                if hasattr(sample.outputs[0], 'logprobs'):
                    logprobs = sample.outputs[0].logprobs
            
            if logprobs is None:
                # 如果没有 logprobs（例如从零样本结果加载的 N=1 情况）
                # 使用默认值，这会导致该样本不会被选为最佳样本
                avg_log_prob = float("-inf")
            else:
                avg_log_prob = compute_average_log_prob(logprobs)
            
            sample_scores.append((avg_log_prob, sample))
        
        # 选择平均对数概率最高的样本
        if sample_scores:
            best_sample = max(sample_scores, key=lambda x: x[0])[1]
            text = best_sample.outputs[0].text
            reward = drgrpo_grader.r1_zero_reward_fn(text, ground_truth, fast=False)
            if reward["reward"] == 1:
                correct_count += 1
    
    return correct_count / total if total > 0 else 0.0


def main():
    # 加载数据
    prompts_with_metadata = get_prompts_with_metadata()
    prompt_strings = [item["prompt"] for item in prompts_with_metadata]
    ground_truths = [item["answer"] for item in prompts_with_metadata]
    
    # 初始化模型（只初始化一次）
    llm = LLM(
        model=MODEL_NAME,
        gpu_memory_utilization=0.65,
        max_model_len=2048,
    )
    
    # 存储所有结果
    pass_at_n_results = {}
    best_at_n_results = {}
    
    # 处理 N=1：使用零样本结果
    print("加载 N=1 的结果（来自 zero_shot.py）...")
    try:
        zero_shot_results = load_zero_shot_results()
        if len(zero_shot_results) != len(prompts_with_metadata):
            print(f"警告: 零样本结果数量 ({len(zero_shot_results)}) 与数据数量 ({len(prompts_with_metadata)}) 不匹配")
            print("将重新生成 N=1 的结果...")
            zero_shot_results = None
    except Exception as e:
        print(f"加载零样本结果失败: {e}")
        print("将重新生成 N=1 的结果...")
        zero_shot_results = None

    # 评估每个 N 值
    for n in N_VALUES:
        print(f"\n评估 N={n}...")
        
        if n == 1 and zero_shot_results is not None:
            # 使用零样本结果
            print("使用零样本结果...")
            results_per_prompt: List[List[RequestOutput| MockRequestOutput]] = []
            for result in zero_shot_results:
                results_per_prompt.append([MockRequestOutput(result["response"])])
        else:
            # 生成 N 个样本
            print(f"生成 {n} 个样本...")
            sampling_params = SamplingParams(
                max_tokens=1024,
                temperature=1.0,
                top_p=1.0,
                stop=["</answer>"],
                include_stop_str_in_output=True,
                logprobs=1,  # 请求返回每个生成 token 的对数概率（用于 Best@N）
                # logprobs=1 表示返回被采样 token 的对数概率和最多 1 个其他候选
                # 被采样的 token 的对数概率总是包含在返回的字典中
            )
            results_per_prompt = generate_n_samples(
                prompt_strings, n, llm, sampling_params
            )
        
        # 评估 pass@N
        pass_at_n = evaluate_pass_at_n(results_per_prompt, ground_truths)
        pass_at_n_results[n] = pass_at_n
        print(f"pass@{n} = {pass_at_n:.4f} ({pass_at_n*100:.2f}%)")
        
        # 评估 Best@N（需要 logprobs，所以 N=1 时如果使用零样本结果可能无法计算）
        if n == 1:
            # 对于零样本结果，Best@1 应该等于 pass@1
            best_at_n = pass_at_n
        else:
            best_at_n = evaluate_best_at_n(results_per_prompt, ground_truths)
        best_at_n_results[n] = best_at_n
        print(f"Best@{n} = {best_at_n:.4f} ({best_at_n*100:.2f}%)")
    
    # 打印总结
    print("\n" + "="*50)
    print("总结:")
    print("="*50)
    print(f"{'N':<6} {'pass@N':<15} {'Best@N':<15}")
    print("-"*50)
    for n in N_VALUES:
        print(
            f"{n:<6} {pass_at_n_results[n]:<15.4f} {best_at_n_results[n]:<15.4f}"
        )
    print("="*50)
    
    # 保存结果
    results_dict = {
        "pass_at_n": pass_at_n_results,
        "best_at_n": best_at_n_results,
    }
    results_path = SAVE_DIR / "best_of_n_results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    print(f"\n结果已保存到: {results_path}")
    
    # 绘制图表
    plot_results(pass_at_n_results, best_at_n_results)


def plot_results(pass_at_n_results: Dict[int, float], best_at_n_results: Dict[int, float]):
    """
    绘制 pass@N 和 Best@N 准确率随 N 变化的图表
    
    Args:
        pass_at_n_results: pass@N 结果字典
        best_at_n_results: Best@N 结果字典
    """
    n_values = sorted(pass_at_n_results.keys())
    pass_scores = [pass_at_n_results[n] * 100 for n in n_values]  # 转换为百分比
    best_scores = [best_at_n_results[n] * 100 for n in n_values]
    
    plt.figure(figsize=(10, 6))
    plt.plot(n_values, pass_scores, marker='o', label='pass@N', linewidth=2, markersize=8)
    plt.plot(n_values, best_scores, marker='s', label='Best@N', linewidth=2, markersize=8)
    plt.xlabel('N', fontsize=12)
    plt.ylabel('准确率 (%)', fontsize=12)
    plt.title('pass@N 和 Best@N 准确率对比', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(n_values)
    
    # 添加数值标签
    for i, (n, pass_score, best_score) in enumerate(zip(n_values, pass_scores, best_scores)):
        plt.annotate(f'{pass_score:.2f}%', (n, pass_score), 
                    textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
        plt.annotate(f'{best_score:.2f}%', (n, best_score), 
                    textcoords="offset points", xytext=(0,-15), ha='center', fontsize=9)
    
    plt.tight_layout()
    
    # 保存图表
    plot_path = SAVE_DIR / "best_of_n_plot.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {plot_path}")
    
    # 计算并打印差距分析
    print("\n差距分析:")
    print("-" * 50)
    for n in n_values:
        gap = pass_at_n_results[n] - best_at_n_results[n]
        gap_percent = gap * 100
        print(f"N={n}: pass@N - Best@N = {gap_percent:.2f}%")
    print("-" * 50)


if __name__ == "__main__":
    main()
