# HW3 Report

## 2. Zero-shot Evaluation

### question 1

#### a

查看`zero_shot.py`中的代码，主要实现了从`data/gsm8k/test.jsonl`加载GSM8K测试示例，使用`r1_zero`提示将它们格式化为语言模型的字符串提示，以及为每个示例生成输出，以及评估指标

#### b

在1319个测试示例中
Correct: 0, Format Only: 281,  Neither: 1038
观察了10个格式奖励为0的情况，认为是模型输出问题，基本没有遵守输出格式
观察了10个格式奖励为1但答案奖励为0的情况，认为是解析器问题，如下：

```text
"answer": "First multiply the five remaining vacuum cleaners by two to find out how many Melanie had before she visited the orange house: 5 * 2 = <<5*2=10>>10\nThen add two to figure out how many vacuum cleaners she had before visiting the red house: 10 + 2 = <<10+2=12>>12\nNow we know that 2/3 * x = 12, where x is the number of vacuum cleaners Melanie started with. We can find x by dividing each side of the equation by 2/3, which produces x = 18\n#### 18", "reward": {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0}, "response": " reasoning process: Let's break the problem down step by step.\n\nFirst, we know that Melanie sold a third of her vacuum cleaners at the green house. Let's call her total number of vacuum cleaners $ V $. So, the number sold at the green house will be $ \\frac{1}{3}V $.\n\nNext, she sold 2 more vacuum cleaners to the red house. This means the remaining number of vacuum cleaners after selling at the green house is $ V - \\frac{1}{3}V - 2 $.\n\nThen, she sold half of what was left at the orange house. The remaining number after selling to the red house is $ V - \\frac{1}{3}V - 2 $, which we can write as $ \\frac{2}{3}V - 2 $. Half of that will be $ \\frac{1}{2} \\left( \\frac{2}{3}V - 2 \\right) $.\n\nAfter selling at the orange house, she has 5 vacuum cleaners left. So the equation becomes:\n$ \\frac{1}{2} \\left( \\frac{2}{3}V - 2 \\right) = 5 $.\n\nNow solve for $ V $: $ \\frac{2}{3}V - 2 = 10 $, so $ \\frac{2}{3}V = 12 $, which gives $ V = 18 $.\n\nThus, Melanie started with 18 vacuum cleaners.\n</think> <answer> 18 </answer>"}
```

可以看到模型正确输出了18的答案和格式，但是解析器认为答案错误

#### c

正确率为0。
格式正确率为21.3%。

## 3. Best-of-N Evaluation

## 4. GRPO
