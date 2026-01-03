import json
from pathlib import Path
from typing import List, Dict, Iterator
from functools import lru_cache
from vllm import LLM, SamplingParams
from data import drgrpo_grader
# 配置路径
DATA_DIR = Path("./data/gsm8k")
PROMPT_TEMPLATE_PATH = Path("./data/r1_zero.prompt")
MODEL_NAME = "Qwen/Qwen3-0.6B"
SAVE_DIR = Path("./results")
if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

@lru_cache(maxsize=1)
def _load_prompt_template() -> str:
    """加载并缓存prompt模板"""
    if not PROMPT_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Prompt template not found at {PROMPT_TEMPLATE_PATH}")
    return PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")


def get_prompt(question: str) -> str:
    """根据问题生成格式化的prompt"""
    template = _load_prompt_template()
    return template.format(question=question)


def get_data(split: str = "test") -> Iterator[Dict]:
    """
    使用现代方法加载JSONL数据集（使用标准库，无外部依赖）
    
    Args:
        split: 数据集分割名称，默认为"test"
    
    Yields:
        数据字典，包含"question"和"answer"字段
    """
    dataset_path = DATA_DIR / f"{split}.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
    # 使用pathlib和标准库json加载JSONL文件
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:  # 跳过空行
                continue
            yield json.loads(line)


def get_prompts(split: str = "test") -> List[str]:
    """
    获取格式化的prompt列表，用于vLLM批量生成
    
    Args:
        split: 数据集分割名称，默认为"test"
    
    Returns:
        格式化的prompt列表
    """
    prompts = []
    for data in get_data(split):
        prompt = get_prompt(data["question"])
        prompts.append(prompt)
    return prompts


def get_prompts_with_metadata(split: str = "test") -> List[Dict]:
    """
    获取prompt及其元数据，用于vLLM生成和后续评估
    
    Args:
        split: 数据集分割名称，默认为"test"
    
    Returns:
        包含prompt和原始数据的字典列表
    """
    results = []
    for data in get_data(split):
        prompt = get_prompt(data["question"])
        results.append({
            "prompt": prompt,
            "question": data["question"],
            "answer": data["answer"]
        })
    return results


if __name__ == "__main__":
    # 获取带元数据的数据（用于后续评估）
    prompts_with_metadata = get_prompts_with_metadata()
    print(prompts_with_metadata[0]["prompt"])
    # 提取prompt字符串列表用于vLLM生成
    prompt_strings = [item["prompt"] for item in prompts_with_metadata]
    
    # 降低GPU内存利用率以适配可用内存
    llm = LLM(
        model=MODEL_NAME,
        gpu_memory_utilization=0.6,  # 降低到0.7（默认0.9），适配10.76 GiB可用内存
        max_model_len=2048,  # 可选：限制最大序列长度以节省内存
    )
    sampling_params = SamplingParams(
        max_tokens=1024,
        temperature=1.0,
        top_p=1.0,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    results = llm.generate(prompt_strings, sampling_params)
    
    # # 打印生成结果
    # for i, result in enumerate(results):
    #     print(f"Question {i+1}: {prompts_with_metadata[i]['question']}")
    #     print(f"Generated: {result.outputs[0].text}\n")
        

    # 计算指标
    correct = 0
    format_only = 0
    neither = 0
    
    for i, result in enumerate(results):
        text = result.outputs[0].text
        ground_truth = prompts_with_metadata[i]["answer"]
        reward = drgrpo_grader.r1_zero_reward_fn(text, ground_truth)
        prompts_with_metadata[i]["reward"] = reward
        prompts_with_metadata[i]["response"] = text
        
        if reward["reward"] == 1:
            correct += 1
        elif reward["format_reward"] == 1:
            format_only += 1
        else:
            neither += 1
    print(f"Correct: {correct}, Format Only: {format_only}, Neither: {neither}")
    with open(SAVE_DIR / "results.jsonl", "w") as f:
        for item in prompts_with_metadata:
            f.write(json.dumps(item) + "\n")
    print(f"Results saved to {SAVE_DIR / 'results.jsonl'}")