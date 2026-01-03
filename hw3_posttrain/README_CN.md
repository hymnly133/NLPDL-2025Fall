# HW3: 后训练

## 1. 作业概述

在本作业中，你将获得训练语言模型进行推理和执行智能体任务的实践经验。

**你将实现的内容**：

1. GSM8K 数据集的零样本提示基线。应用 Best-of-N 来观察测试时扩展的强度。
2. 组相对策略优化（GRPO），用于通过已验证的奖励改进推理性能。
3. 尽力使用语言模型进行科学发现。

## 2. 测量零样本 GSM8K 性能

我们将首先测量基础语言模型在 GSM8K 测试集上的性能。建立这个基线有助于理解训练将如何影响模型行为。

除非另有说明，对于 GSM8K 上的实验，我们将使用来自 DeepSeekR1-Zero 模型的以下提示。我们将其称为 `r1_zero` 提示：

```
A conversation between User and Assistant. The User takes a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and them provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: {question}
Assistant: <think>
```

`r1_zero` 提示位于文本文件 `NLPDL-2025Fall/hw3_posttrain/data/r1_zero.prompt` 中。

在提示中，`question` 指的是我们插入的某个问题（例如，`Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?`）。期望模型扮演助手的角色，开始生成思考过程（因为我们已经包含了左思考标签 `<think>`），用 `</think>` 关闭思考过程，然后在答案标签内生成最终的符号答案，如 `<answer> 4x + 10 </answer>`。让模型生成像 `<answer> </answer>` 这样的标签的目的是，我们可以轻松解析模型的输出并将其与真实答案进行比较，并且当我们看到正确的答案标签 `</answer>` 时可以停止响应生成。

**关于提示选择的说明**。事实证明，`r1_zero` 提示并不是最大化 RL 后下游性能的最佳选择，因为提示与 Qwen3-0.6B 模型的预训练方式之间存在不匹配。Liu 等人发现，简单地用问题（没有其他内容）提示模型，从一开始就具有很高的准确率，例如，在 100+ 步 RL 后匹配 `r1_zero` 提示的性能。他们的发现表明 Qwen3-0.6B 已经在这样的问答对上进行了预训练。

然而，我们为本次作业选择 `r1_zero` 提示，因为使用它的 RL 在少量步骤中显示出明显的准确率改进，使我们能够快速了解 RL 的机制并检查正确性，即使我们没有达到最佳最终性能。

### 2.1 使用 vLLM 进行离线语言模型推理

为了评估我们的语言模型，我们需要为各种提示生成续写（响应）。虽然人们当然可以实现自己的生成函数（例如，如你在作业 1 中所做的那样），但 RL 的高效实现需要高性能推理技术，而实现这些推理技术超出了本次作业的范围。因此，在本作业中，我们建议使用 vLLM 进行离线批量推理。vLLM 是一个高吞吐量和内存高效的语言模型推理引擎，它结合了各种有用的效率技术（例如，优化的 CUDA 内核、用于高效注意力 KV 缓存的 PagedAttention 等）。要使用 vLLM 为提示列表生成续写：

```python
from vllm import LLM, SamplingParams

# 示例提示。
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# 创建一个采样参数对象，在换行符处停止生成
sampling_params = SamplingParams(
    temperature=1.0, top_p=1.0, max_tokens=1024, stop=["\n"]
)

# 创建一个 LLM
llm = LLM(model=<path to model>)

# 从提示生成文本。输出是一个 RequestOutput 对象列表
# 包含提示、生成的文本和其他信息
outputs = llm.generate(prompts, sampling_params)

# 打印输出
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")   
```

在上面的示例中，`LLM` 可以用 HuggingFace 模型的名称初始化（如果本地找不到，将自动下载并缓存），或者用 HuggingFace 模型的路径初始化。由于下载可能需要很长时间（特别是对于较大的模型，例如 70B 参数），我们建议提前将它们下载到集群上的某个路径。

### 3.2 零样本 GSM8K 基线

**提示设置**。要评估零样本性能，你只需加载示例并使用上面的 `r1_zero` 提示提示语言模型回答问题。

**评估指标**。当我们评估多项选择或二元响应任务时，评估指标是明确的——我们测试模型是否输出完全正确的答案。

在数学问题中，我们假设存在已知的真实答案（例如，0.5），但我们不能简单地测试模型是否输出完全 0.5——它也可以回答 `<answer> 1/2 </answer>`。因此，在评估 GSM8K 时，我们必须解决匹配语言模型语义等价响应的棘手问题。

为此，我们想要提出一些答案解析函数，它接收模型的输出和已知的真实答案作为输入，并返回一个布尔值，指示模型的输出是否正确。例如，奖励函数可以接收模型以 `<answer> Whe sold 15 clips. </answer>` 结尾的字符串输出和黄金答案 `72`，如果模型的输出正确则返回 `True`，否则返回 `False`（在这种情况下，它应该返回 `False`）。

对于我们的 GSM8K 实验，我们将使用推理 RL 最新工作中使用的快速且相当准确的答案解析器。此奖励函数在 `data.drgrpo_grader.r1_zero_reward_fn` 中实现，除非另有说明，否则你应该使用它来评估 GSM8K 上的性能。

**生成超参数**。生成响应时，我们将使用温度 1.0、top-p 1.0、最大生成长度 1024 进行采样。提示要求模型以字符串 `</answer>` 结束其答案，因此我们可以指示 vLLM 在模型输出此字符串时停止：

```python
sampling_params.stop = ["</answer>"]
sampling_params.include_stop_str_in_output = True
```

> 问题 1：
>
> (a) 编写一个脚本（`zero_shot.py`）来评估 Qwen3-0.6B 在 GSM8K 上的零样本性能。此脚本应该 (1) 从 `data/gsm8k/test.jsonl` 加载 GSM8K 测试示例，(2) 使用 `r1_zero` 提示将它们格式化为语言模型的字符串提示，以及 (3) 为每个示例生成输出。此脚本还应该 (4) 计算评估指标并 (5) 将示例、模型生成和相应的评估分数序列化到磁盘，以便在后续问题中进行分析。
>
> **交付物**：评估基线零样本 GSM8K 性能的脚本
>
> (b) 在 Qwen3-0.6B 上运行你的评估脚本。有多少模型生成属于以下类别：(1) 格式和答案奖励都为 1 的正确结果，(2) 格式奖励为 1 但答案奖励为 0，(3) 格式奖励为 0 且答案奖励为 0？观察至少 10 个格式奖励为 0 的情况，你认为问题是出在基础模型的输出还是解析器？为什么？在（至少 10 个）格式奖励为 1 但答案奖励为 0 的情况下呢？
>
> **交付物**：关于模型和奖励函数性能的评论，包括每个类别的示例。
>
> (c) Qwen3-0.6B 零样本基线在 GSM8K 上表现如何？
>
> **交付物**：1-2 句话，包含评估指标

### 3.3 Best-of-N 测试时扩展

上一节的零样本基线测量 `pass@1` 准确率：我们生成一个响应并检查它是否正确。一种无需任何训练即可提高性能的简单方法是使用 **Best-of-N (Best@N)** 采样。这个想法是使用高温（如 $T=1.0$）从同一提示生成 $N$ 个候选响应，以获得多样化的解决方案集。然后，我们使用选择机制从 $N$ 个候选中选择"最佳"响应。

在本作业中，我们将研究两个相关指标：

1. **`pass@N`**：此指标测量模型*解决*问题的*能力*。我们生成 $N$ 个样本，并根据我们的 `r1_zero_reward_fn` 检查*至少有一个*是否正确。如果有一个或多个正确，则认为问题"通过"。这给出了给定 $N$ 的性能上限，假设选择方法是完美的。请注意，`pass@1` 正是你刚刚计算的零样本基线。
2. **`Best@N`**：此指标测量模型从其自己的 $N$ 个样本中*识别*正确答案的能力。根据你的要求，我们*不会*使用真实答案 `r1_zero_reward_fn` 进行选择。相反，我们将使用模型自己的"分数"。此分数的标准选择是生成序列的**归一化对数似然**（即每个 token 的平均对数概率）。
   - 过程是：(1) 生成 $N$ 个样本。(2) 对于每个样本，计算其平均对数概率。(3) 选择具有*最高*平均对数概率的单个样本。(4) 仅使用 `r1_zero_reward_fn` 评估*这个选定的单个样本*。`Best@N` 准确率是最高分样本正确的提示百分比。

要实现这一点，你需要配置 vLLM 为每个提示生成 $N$ 个样本，并为每个生成的 token 返回对数概率。

> 问题 2：
>
> (a) 编写一个脚本（`best_of_n.py`），使用 Qwen3-0.6B 在 GSM8K 测试集上实现并评估 **`pass@N`**。对于 $N=1$，使用你零样本脚本的生成结果。
>
> **交付物**：报告 $N \in \{1, 4, 8, 16\}$ 的 `pass@N` 准确率。你可以通过将 pass@1 结果与问题 1 对齐来检查实现的正确性。
>
> (b) 使用 (a) 中*相同*的生成样本，使用归一化对数似然（平均对数概率）作为评分函数来选择最佳样本，实现并评估 **`Best@N`**。
>
> **交付物**：报告 $N \in \{1, 4, 8, 16\}$ 的 `Best@N` 准确率。（注意：`Best@1` 应该等于 `pass@1`）。
>
> (c) 绘制 `pass@N` 和 `Best@N` 准确率作为 $N$ 的函数。它们如何比较？`pass@N` 和 `Best@N` 之间的差距告诉你关于模型解决数学问题的能力与其仅使用似然*识别*自己正确解决方案的能力的什么信息？
>
> **交付物**：`pass@N` 和 `Best@N` 与 $N$ 的关系图，以及 1-3 句话分析差距。

## 4. 策略梯度入门

语言模型研究中的一个令人兴奋的新发现是，对强基础模型执行针对已验证奖励的 RL 可以显著提高其推理能力和性能。最强大的此类开放推理模型，如 DeepSeek R1 和 Kimi k2，都是使用策略梯度训练的，这是一种可以优化任意奖励函数的强大强化学习算法。

我们在下面提供了语言模型 RL 策略梯度的简要介绍。你可以使用这些材料来回顾 RL 的关键概念。

### 4.1 语言模型作为策略

具有参数 $\theta$ 的因果语言模型（LM）定义了给定当前前缀 $s_t$（状态/观察）的下一个 token $a_t\in \mathcal V$ 的概率分布。在 RL 的上下文中，我们将下一个 token $a_t$ 视为*动作*，将当前文本前缀 $s_t$ 视为*状态*。因此，LM 是一个分类随机策略

$$
a_t\sim \pi_\theta(\cdot|s_t), \quad \pi_\theta(a_t|s_t) = [softmax(f_\theta(s_t))]_{a_t}.
$$

在使用策略梯度优化策略时，需要两个基本操作：

1. 从策略中采样：从上述分类分布中抽取动作 $a_t$；
2. 对动作的对数似然进行评分：评估 $\log \pi_\theta(a_t|s_t)$。

通常，在使用 LLM 进行 RL 时，$s_t$ 是到目前为止产生的部分完成/解决方案，每个 $a_t$ 是解决方案的下一个 token；当发出文本结束 token 时，回合结束，如 `<|end_of_text|>`，或在我们 `r1_zero` 提示的情况下为 `</answer>`。

### 4.2 轨迹

（有限视野）轨迹是智能体经历的状态和动作的交错序列：

$$
\tau = (s_0,a_0, s_1, a_1, \cdots, s_T, a_T),
$$

其中 $T$ 是轨迹的长度，即 $a_T$ 是文本结束 token 或我们已经达到 token 的最大生成预算。

初始状态从起始分布中抽取，$s_0\sim \rho_0(s_0)$；在使用 LLM 进行 RL 的情况下，$\rho_0(s_0)$ 是格式化提示上的分布。在一般设置中，状态转换遵循某些环境动态 $s_{t+1}\sim P(\cdot|s_t,a_t)$。在使用 LLM 进行 RL 时，环境是确定性的：下一个状态是旧前缀与发出的 token 的连接，$s_{t+1} = s_t||a_t$。轨迹也称为回合或 rollout；我们将互换使用这些术语。

### 4.3 奖励和回报

标量奖励 $r_t= R(s_t,a_t)$ 判断在状态 $s_t$ 采取的动作的即时质量。对于已验证域上的 RL，标准做法是将中间步骤的奖励分配为零，并将已验证的奖励分配给终端动作

$$
R_T = R(S_T,a_T):= 1[\text{if the trajectory $s_T\|a_T$ matches the ground-truth according to our reward function}]
$$

1[.] 是指示函数。回报 $R(\tau)$ 沿轨迹聚合奖励。两个常见选择是有限视野无折扣回报

$$
R(\tau) := \sum_{t=0}^T r_t,
$$

和无限视野折扣回报，

$$
R(\tau):=\sum_{t=0}^\infty \gamma^tr_t, 0<\gamma <1.
$$

在我们的情况下，我们将使用无折扣公式，因为回合有一个自然的终止点（文本结束或最大生成长度）。

智能体的目标是最大化期望回报

$$
J(\theta) = \mathbb E_{\tau\sim \pi_\theta}[R(\tau)],
$$

导致优化问题

$$
\theta^* = \arg\max_\theta J(\theta).
$$

### 4.4 原始策略梯度

接下来，让我们尝试在期望回报上使用梯度上升来学习策略参数 $\theta$：

$$
\theta_{k+1} == \theta_k + \alpha \nabla_\theta J(\theta_k).
$$

我们将用于执行此操作的核心恒等式是 REINFORCE 策略梯度，如下所示。

$$
\nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log\pi_\theta(a_t|s_t) R(\tau)].
$$

**推导策略梯度**。我们是如何得到这个方程的？为了完整性，我们将在下面给出这个恒等式的推导。我们将使用几个恒等式。

1. 轨迹的概率由下式给出
  
$$
   P(\tau|\theta) = \rho_0(s_0)\Pi_{t=0}^T P(s_{t+1}|s_t,a_t)\pi_\theta(a_t|s_t).
$$

   因此，轨迹的对数概率为：

$$
   \log P(\tau|\theta)= \log\rho_0(s_0)+\sum_{t=0}^T [\log P(s_{t+1}|s_t,a_t)+\log \pi_\theta(a_t|s_t)].
$$

2. 对数导数技巧：

$$
   \nabla_\theta P = P\nabla_\theta \log P.
$$

3. 环境项在 $\theta$ 中是一致的。$\rho_0, P(\cdot|\cdot)$ 和 $R(\tau)$ 不依赖于策略参数，所以

$$
   \nabla_\theta \rho_0 = \nabla_\theta P = \nabla_\theta R(\tau) = 0.
$$

   应用上述事实：

$$
   \begin{aligned}
   \nabla_\theta J(\theta) &= \nabla_\theta \mathbb E_{\tau\sim\pi_\theta}[R(\tau)] \\
   &= \nabla_\theta \sum_{\tau} P(\tau|\theta) R(\tau) \\
   &= \sum_\tau \nabla_\theta P(\tau|\theta) R(\tau) \\
   &= \sum_\tau P(\tau|\theta) \nabla_\theta \log P(\tau|\theta) R(\tau) \\
   &= \mathbb E_{\tau\sim\pi_\theta} [\nabla_\theta \log P(\tau|\theta) R(\tau)]
   \end{aligned}
$$

   因此，代入轨迹的对数概率并使用环境项在 $\theta$ 中为常数的事实，我们得到原始或 REINFORCE 策略梯度：

$$
   \nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)R(\tau)].
$$

   直观地说，这个梯度将增加具有高回报的轨迹中每个动作的对数概率，否则会降低它们。

   **梯度的样本估计**。给定一批 N 个 rollout $\mathcal =\{\tau^{(i)}\}_{i=1}^N$，通过采样起始状态 $s_0^{(i)}\sim \rho_0(s_0)$ 然后在环境中运行策略 $\pi_\theta$ 收集，我们形成梯度的无偏估计量

$$
   \hat g = \frac1N \sum_{i=1}^N \sum_{t=0}^T \nabla_\theta \log \pi_\theta (a_t^{(i)}|s_t^{(i)})R(\tau^{(i)}).
$$

   此向量用于梯度上升更新 $\theta\leftarrow \theta + \alpha \hat g$。

### 4.3 策略梯度基线

   原始策略梯度的主要问题是梯度估计的高方差。缓解这种情况的常用技术是从奖励中减去仅依赖于状态的*基线*函数 $b$。这是一种*控制变量*：想法是通过减去与其相关的项来减少估计量的方差，而不引入偏差。

   让我们将带基线的策略梯度定义为：

$$
   B = \mathbb E_{\tau \sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)(R(\tau) - b(s_t))].
$$

   例如，合理的基线是策略价值函数 $V^\pi (s) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau) |s_t=s]$，即如果我们在 $s_t=s$ 开始并从此处遵循策略 $\pi_\theta$ 的期望回报。那么，数量 $(R(\tau) - V^\pi (s_t))$ 直观地是实现的轨迹比预期好多少。

   只要基线仅依赖于状态，带基线的策略梯度就是无偏的。我们可以通过将带基线的策略梯度重写为

$$
   B = \mathbb E_{\tau\sim\pi_\theta} [\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)R(\tau)] - \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)b(s_t)].
$$

   专注于基线项，我们看到

$$
    \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)b(s_t)] = \sum_{t=0}^T \mathbb E_{s_t}[b(s_t)\mathbb E_{a_t\sim \pi_\theta(\cdot|s_t)}\nabla_\theta \log \pi_\theta(a_t|s_t)].
$$

   通常，得分函数的期望为零：$\mathbb E_{x\sim P_\theta}[\nabla_\theta \log P_\theta(x)]=0$。因此，$B = \nabla_\theta J(\pi_\theta)$，

   所以我们得出结论，带基线的策略梯度是无偏的。

### 4.6 离策略策略梯度

   REINFORCE 是一种*同策略*算法：训练数据由我们正在优化的同一策略收集。我们需要进行大量推理来采样新的 rollout 批次，只是为了采取一个梯度步骤。LM 的行为通常不能在单步中发生显著变化，因此这种同策略方法效率很低。

   **离策略策略梯度**。在离策略学习中，我们改为从与我们正在优化的策略不同的某个策略采样 rollout。流行策略梯度算法（如 PPO 和 GRPO）的离策略变体使用来自策略先前版本 $\pi_{\theta_{old}}$ 的 rollout 来优化当前策略 $\pi_\theta$。离策略策略梯度估计是

$$
   \hat{g}_{off-policy} = \frac1N \sum_{i=1}^N\sum_{t=0}^T \frac{\pi_\theta(a_t^{(i)}|s_t^{(i)})}{\pi_{\theta_{old}}(a_t^{(i)}|s_t^{(i)})}\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})R(\tau^{(i)})
$$

   这看起来像是原始策略梯度的重要性采样版本。

## 5. GRPO

   接下来，我们将描述组相对策略优化（GRPO），这是你将实现并用于解决数学问题的策略梯度变体。

### 5.1 GRPO 算法

   **优势估计**。GRPO 的核心思想是从策略 $\pi_\theta$ 为每个问题采样许多输出，并使用它们来计算基线。这很方便，因为我们避免了学习神经网络价值函数 $V_\phi(s)$ 的需要，这很难训练，从系统角度来看也很麻烦。对于问题 $q$ 和组输出 $\{o^{(i)}\}_{i=1}^G\sim\pi_\theta(\cdot|q)$，让 $r^{(i)}=R(q,o^{(i)})$ 是第 $i$ 个输出的奖励。DeepSeekMath 和 DeepSeek R1 将第 $i$ 个输出的组归一化奖励计算为

$$
   A^{(i)} = \frac{r^{(i)}-mean(r^{(1)},r^{(2)},\cdots, r^{(G)})}{std(r^{(1)}, r^{(2)},\cdots, r^{(G)}) + advantage\_eps}\quad (Eq.28)
$$

   其中 $\texttt{advantage\_eps}$ 是一个小常数，用于防止除以零。请注意，这个优势 $A^{(i)}$ 对于响应中的每个 token 都是相同的，即 $A_t^{(i)} = A^{(i)}, \forall t\in 1,\cdots, |o^{(i)}|$，因此我们在下面省略 $t$ 下标。

   **GRPO 目标**。GRPO 目标结合了三个想法：

   1. 离策略策略梯度；
   2. 使用组归一化计算优势 $A^{(i)}$；
   3. 如 PPO 中的裁剪机制。

   裁剪的目的是在单个 rollout 批次上采取多个梯度步骤时保持稳定性。它通过防止策略 $\pi_\theta$ 偏离旧策略太远来工作。

   GRPO-Clip 目标使用 min 函数来裁剪概率比，防止策略在训练期间偏离旧策略太远。

让我们首先写出完整的 GRPO-Clip 目标，然后我们可以建立一些关于裁剪做什么的直觉（Eq.29）：

$$
\begin{align*}
J_{GRPO-Clip}(\theta) &= E_{q\sim \mathcal D, \{o^{(i)}\}_{i=1}^G \sim \pi_\theta(\cdot|q)}\\&[\frac1G\sum_{i=1}^G \frac1{|o^{(i)}|}\sum_{t=1}^{|o^{(i)|}}\min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}A^{(i)}, clip(\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})},1-\epsilon, 1+\epsilon)A^{(i)})]
\end{align*}
$$

超参数 $\epsilon>0$ 控制策略可以改变多少。要看到这一点，我们可以用更直观的方式重写每 token 目标。定义函数

$$
g(\epsilon, A^{(i)}) = \begin{cases}
(1+\epsilon) A^{(i)} \quad \text{if }A^{(i)}\ge 0\\
(1-\epsilon) A^{(i)} \quad \text{if }A^{(i)} <0
\end{cases}
$$

我们可以将每 token 目标重写为

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}A^{(i)}, g(\epsilon, A^{(i)}))
$$

我们现在可以按情况推理。当优势 $A^{(i)}$ 为正时，每 token 目标简化为

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}, 1+\epsilon) A^{(i)}
$$

由于 $A^{(i)}>0$，如果动作 $o_t^{(i)}$ 在 $\pi_\theta$ 下变得更可能，即如果 $\pi_\theta (o_t^{(i)}|q, o_{<t}^{(i)})$ 增加，目标就会上升。使用 min 的裁剪限制了目标可以增加多少。因此，策略 $\pi_\theta$ 不会被激励偏离旧策略 $\pi_{\theta_{old}}$ 太远。

类似地，当优势为负时，模型试图降低 $\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})$，但不会被激励将其降低到 $(1-\epsilon)\pi_{\theta_{old}}(o_t^{(i)}|q,o_{<t}^{(i)})$ 以下。

### 5.2 实现

现在我们已经对 GRPO 训练循环和目标有了高层次的理解，我们将开始实现它的各个部分。

**计算优势（组归一化奖励）**。首先，我们将实现为 rollout 批次中的每个示例计算优势的逻辑，即组归一化奖励。我们将考虑两种可能的方式来获得组归一化奖励：等式 28 中提出的方法，以及最近的简化方法。

Dr. GRPO [Liu et al., 2025] 强调，通过 $\text{std}(r^{(1)}, r^{(2)}, \cdots, r^{(G)})$ 归一化会奖励批次中答案正确性变化较小的问题，这可能不是理想的。他们建议简单地移除归一化步骤，计算

$$
A^{(i)} = r^{(i)} - \text{mean}(r^{(1)},r^{(2)},\cdots, r^{(G)}).
$$

我们将在本作业的后面实现这两种变体并比较它们的性能。

> 问题 3：组归一化
>
> **交付物**：实现一个方法 `compute_group_normalized_rewards`，计算每个 rollout 响应的原始奖励，在它们的组内归一化它们，并返回归一化和原始奖励以及你认为有用的任何元数据。
>
> **测试**：运行 `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_normalize_by_std` 和 `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_no_normalize_by_std` 来验证你的实现。
>
> 推荐以下接口：
>
> ```python
> def compute_group_normalized_rewards(
>  reward_fn,
>     rollout_responses,
>     repeated_ground_truths,
>     group_size,
>     advantage_eps,
>     normalized_by_std,
> ):
>     """
>      Args:
>      reward_fn: Callable[[str, str], dict[str, float]] 对 rollout 响应与真实答案进行评分，产生一个包含键 "reward"、"format_reward" 和 "answer_reward" 的字典。
>         rollout_response: list[str] 来自策略的 Rollout。此列表的长度是 rollout_batch_size = n_prompts_per_rollout_batch * group_size。
>         repeated_groud_truth: list[str] 示例的真实答案。此列表的长度是 rollout_batch_size，因为每个示例的真实答案重复了 group_size 次。
>         group_size: int 每个问题（组）的响应数。
>         advantage_eps: float。归一化中避免除以零的小常数。
>         normalize_by_std: bool。如果为 True，除以每组的标准差；否则仅减去组均值。
>         Returns:
>         tuple[torch.Tensor, torch.Tensor, dict[str, float]]。
>          `advantages` shape (rollout_batch_size,)。每个 rollout 响应的组归一化奖励。
>          `raw_rewards` shape (rollout_batch_size,)。每个 rollout 响应的未归一化奖励。
>          `metadata` 你选择的其他要记录的统计信息（例如，奖励的均值、标准差、最大值/最小值）
>     """
> ```

**原始策略梯度损失**。接下来，我们将实现一些计算"损失"的方法。

提醒/免责声明：这些并不是真正意义上的损失，不应作为评估指标报告。对于 RL，你应该跟踪训练和验证回报以及其他指标。

我们将从原始策略梯度损失开始，它简单地将优势乘以动作的对数概率（并取负）。对于问题 $q$、响应 $o$ 和响应 token $o_t$，原始每 token 策略梯度损失是

$$
-A_t\cdot \log p_\theta(o_t|q,o_{<t}).
$$

> 问题 4：原始策略梯度
>
> **交付物**：实现一个方法 `compute_naive_policy_gradient_loss`，使用原始奖励或预计算的优势计算每 token 策略梯度损失。
>
> **测试**：运行 `pytest tests/test_grpo.py::test_compute_naive_policy_gradient_loss` 来验证你的实现。
>
> 推荐以下接口：
>
> ```python
> def compute_naive_policy_gradient_loss(
>     raw_rewards_or_advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
> ) -> torch.Tensor:
>     """
>     计算每 token 策略梯度损失，使用原始奖励或
>     预计算（已归一化）的优势。
> 
>     Args:
>         raw_rewards_or_advantages (torch.Tensor):
>             形状 (batch_size, 1) 的张量。每个
>             rollout 响应的标量奖励/优势。
>         policy_log_probs (torch.Tensor):
>             形状 (batch_size, sequence_length) 的张量。每个生成 token 的对数概率。
> 
>     Returns:
>         torch.Tensor:
>             形状 (batch_size, sequence_length) 的张量，包含
>             每 token 策略梯度损失，可以在训练期间跨批次和序列维度聚合。
> 
>     Notes:
>         在应用损失之前，将 `raw_rewards_or_advantages` 广播到 sequence_length
>         维度。
>     """
> ```

**GRPO-Clip 损失**。接下来我们将实现更有趣的 GRPO-Clip 损失。

每 token GRPO-Clip 损失是

$$
-\min(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})}A_t, clip(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})},1-\epsilon, 1+\epsilon)A_t).
$$

> 问题 5：GRPO-Clip 损失
>
> **交付物**：实现一个方法 `compute_grpo_clip_loss`，计算每 token GRPO-Clip 损失。
>
> **测试**：运行 `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_large_cliprange` 和 `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_small_cliprange` 来验证你的实现。
>
> 推荐以下接口：
>
> ```python
> def compute_grpo_clip_loss(
>     advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
>     old_log_probs: torch.Tensor,
>     cliprange: float,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     计算每 token GRPO-Clip 损失。
> 
>     Args:
>         advantages (torch.Tensor):
>             形状 (batch_size, 1)。每个示例的优势 A。
>         policy_log_probs (torch.Tensor):
>             形状 (batch_size, sequence_length)。来自正在训练的
>             策略的每 token 对数概率。
>         old_log_probs (torch.Tensor):
>             形状 (batch_size, sequence_length)。来自
>             旧策略的每 token 对数概率。
>         cliprange (float):
>             裁剪参数 ε（例如，0.2）。
> 
>     Returns:
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 形状 (batch_size, sequence_length) 的张量，每 token
>                 裁剪损失。
>             metadata:
>                 包含你想要记录的任何内容的字典。我们建议记录
>                 每个 token 是否被裁剪——即 min 右侧的
>                 裁剪策略梯度项是否低于左侧。
> 
>     Notes:
>         • 将 `advantages` 广播到 `sequence_length` 维度。
>     """
> ```

**策略梯度损失包装器**。我们将运行消融实验，比较三种不同版本的策略梯度：

(a) `no_baseline`：没有基线的原始策略梯度损失，即优势只是原始奖励 $A=R(q,o)$。

(b) `reinforce_with_baseline`：原始策略梯度损失，但使用我们的组归一化奖励作为优势。如果 $\bar r$ 是来自 `compute_group_normalized_rewards` 的组归一化奖励（可能或可能不通过组标准差归一化），那么 $A=\bar{r}$。

(c) `grpo_clip`：GRPO-Clip 损失。

为了方便，我们将实现一个包装器，让我们可以轻松地在三种策略梯度损失之间切换。

> 问题 6：策略梯度包装器
>
> **交付物**：实现 `compute_policy_gradient_loss`，一个便利包装器，分派到正确的损失例程（`no_baseline`、`reinforce_with_baseline` 或 `grpo_clip`）并返回每 token 损失和任何辅助统计信息。
>
> **测试**：运行 `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_no_baseline`、`pytest tests/test_grpo.py::test_compute_policy_gradient_loss_reinforce_with_baseline` 和 `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_grpo_clip` 来验证你的实现。
>
> 推荐以下接口：
>
> ```python
> def compute_policy_gradient_loss(
>     policy_log_probs: torch.Tensor,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     选择并计算所需的策略梯度损失。
> 
>     Args:
>         policy_log_probs (torch.Tensor):
>             形状 (batch_size, sequence_length)。来自正在训练的
>             策略的每 token 对数概率。
>         loss_type (Literal):
>             "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip" 之一。
>         raw_rewards (torch.Tensor | None):
>             如果 loss_type == "no_baseline" 则需要；形状 (batch_size, 1)。
>         advantages (torch.Tensor | None):
>             对于 "reinforce_with_baseline" 和 "grpo_clip" 需要；
>             形状 (batch_size, 1)。
>         old_log_probs (torch.Tensor | None):
>             对于 "grpo_clip" 需要；形状 (batch_size, sequence_length)。
>         cliprange (float | None):
>             对于 "grpo_clip" 需要；用于裁剪的标量 ε。
> 
>     Returns:
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 形状 (batch_size, sequence_length) 的张量，每 token 损失。
>             metadata:
>                 来自底层例程的统计信息字典（例如，GRPO-Clip 的裁剪
>                 分数）。
> 
>     Notes:
>         • 根据需要委托给 `compute_naive_policy_gradient_loss` 或
>           `compute_grpo_clip_loss`。
>         • 执行参数检查（断言所需的张量/值存在）。
>         • 将任何返回的元数据聚合到单个字典中。
>     """
> 
> ```

**掩码均值**。到目前为止，我们已经有了计算优势、对数概率、每 token 损失以及有用的统计信息（如每 token 熵和裁剪分数）所需的逻辑。为了将形状为 `(batch_size, sequence_length)` 的每 token 损失张量减少为损失向量（每个示例一个标量），我们将计算损失在序列维度上的均值，但仅针对响应对应的索引（即 `mask[i, j] = 1` 的 token 位置）。

按序列长度归一化在 LLM 的 RL 中很常见，但这并不总是正确的选择。我们将从一个标准原语开始——通常称为 **masked_mean**——然后稍后评估替代方案。我们将允许指定计算均值的维度；如果 `dim is None`，我们计算**所有**掩码元素的均值。这对于平均每 token 熵、裁剪分数等很方便。

> 问题 7：掩码均值
>
> **交付物**：实现一个方法 `masked_mean`，在尊重布尔掩码的同时平均张量元素。
>
> **测试**：运行 `pytest tests/test_grpo.py -k masked_mean` 来验证你的实现（针对不同维度的测试）。
>
> 推荐以下接口：
>
> ```python
> def masked_mean(
>     tensor: torch.Tensor,
>     mask: torch.Tensor,
>     dim: int | None = None,
> ) -> torch.Tensor:
>     """
>     沿给定维度计算 `tensor` 的均值，仅考虑
>     `mask == 1` 的那些元素。
> 
>     Args:
>         tensor (torch.Tensor):
>             要平均的数据。
>         mask (torch.Tensor):
>             与 `tensor` 相同的形状；位置为 1 的包含在均值中。
>         dim (int | None):
>             要平均的维度。如果为 `None`，计算
>             所有掩码元素的均值。
> 
>     Returns:
>         torch.Tensor:
>             掩码均值；形状遵循 `tensor.mean(dim)` 语义。
>     """
> ```

**GRPO 微批次训练步骤**。现在我们已经准备好实现 GRPO 的单个微批次训练步骤（回想一下，对于训练小批次，如果 `gradient_accumulation_steps > 1`，我们迭代多个微批次）。

具体来说，给定原始奖励或优势和对数概率，我们将计算每 token 损失，使用 `masked_mean` 聚合为每个示例的标量损失，在批次维度上平均，调整梯度累积，并反向传播。

> 问题 8：微批次训练步骤
>
> **交付物**：实现 GRPO 的单个微批次更新，包括策略梯度损失、使用掩码平均和梯度缩放。
>
> **测试**：运行 `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip` 和 `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip_10_steps` 来验证你的实现。
>
> ```python
> def grpo_microbatch_train_step(
>     policy_log_probs: torch.Tensor,
>     response_mask: torch.Tensor,
>     gradient_accumulation_steps: int,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     在微批次上执行前向和后向传播。
> 
>     Args:
>         policy_log_probs (batch_size, sequence_length):
>             来自正在训练的策略的每 token 对数概率。
>         response_mask (batch_size, sequence_length):
>             响应 token 为 1，提示/填充为 0。
>         gradient_accumulation_steps:
>             每个优化器步骤的微批次数。
>         loss_type:
>             "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip" 之一。
>         raw_rewards:
>             当 loss_type == "no_baseline" 时需要；形状 (batch_size, 1)。
>         advantages:
>             当 loss_type != "no_baseline" 时需要；形状 (batch_size, 1)。
>         old_log_probs:
>             GRPO-Clip 需要；形状 (batch_size, sequence_length)。
>         cliprange:
>             GRPO-Clip 的裁剪参数 c。
> 
>     Returns:
>         (loss, metadata)
>         loss:
>             标量张量。微批次损失，针对梯度
>             累积进行了调整。我们返回这个以便我们可以记录它。
>         metadata:
>             来自底层损失调用的元数据字典，以及你可能想要记录的任何其他
>             统计信息。
>     """
> ```
>
> - 在此函数中调用 `loss.backward()`。确保调整梯度累积。

**整合所有内容：GRPO 训练循环**。现在我们将整合一个完整的 GRPO 训练循环。下面我们提供一些起始超参数。如果你有正确的实现，你应该看到使用这些参数的合理结果。

```python
# 如果你的 GPU 内存大小较小，请降低批次大小。
n_grpo_steps: int = 200
learning_rate: float = 1e-5
advantage_eps: float = 1e-6 
rollout_batch_size: int = 256 
group_size: int = 8 
sampling_temperature: float = 1.0 
sampling_min_tokens: int = 4 # 如 Expiter，禁止空字符串响应 
sampling_max_tokens: int = 1024 
epochs_per_rollout_batch: int = 1 # 同策略 
train_batch_size: int = 256 # 同策略。 
gradient_accumulation_steps: int = 128 # 微批次大小为 2
gpu_memory_utilization: float = 0.85 
loss_type: Literal[ "no_baseline", "reinforce_with_baseline", "grpo_clip", ] = "reinforce_with_baseline" use_std_normalization: bool = True 
optimizer = torch.optim.AdamW( 
    policy.parameters(), 
    lr=learning_rate, 
    weight_decay=0.0, 
    betas=(0.9, 0.95), 
) 
```

这些默认超参数将使你从同策略设置开始——对于每个 rollout 批次，我们采取单个梯度步骤。就超参数而言，这意味着 `train_batch_size` 等于 `rollout_batch_size`，`epochs_per_rollout_batch` 等于 1。

以下是一些健全性检查断言和常量，应该消除一些边缘情况并为你指明正确的方向：

```python
assert train_batch_size % gradient_accumulation_steps == 0
micro_train_batch_size = train_batch_size // gradient_accumulation_steps
assert rollout_batch_size % group_size == 0
n_prompts_per_rollout_batch = rollout_batch_size // group_size
assert train_batch_size >= group_size
n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size
```

**额外提示**

- 使用 `r1_zero` 提示。
- 配置 vLLM 在**第二个**答案标签 `</answer>` 处停止生成（如之前的实验）。
- 使用 **Typer** 进行参数解析。
- 启用梯度裁剪，**裁剪值 = 1.0**。
- 定期记录**验证奖励**（例如，每 5-10 步）。
- 在比较超参数时，在**≥ 1024 个验证示例**上进行评估，因为 CoT/RL 评估可能有噪声。
- 使用我们的损失实现，**GRPO-Clip 应该仅用于离策略**（它需要旧的对数概率）。

- 当每个 rollout 批次进行多个 epoch 的梯度更新时，**计算一次旧的对数概率并在每个 epoch 中重用它们**（不要每个 epoch 都重新计算）。
- **不要**对旧的对数概率进行微分。
- 跟踪**裁剪分数**（在离策略训练中相关）。

- 每次优化器更新要记录的内容

  - 损失

  - 梯度范数

  - Token 熵

  - 裁剪分数（仅离策略）
    - 训练奖励
      - 总计
      - 格式
      - 答案

  - 任何其他可能对调试有用的内容

  > 问题 8：GRPO 训练循环。
  >
  > **交付物**：实现 GRPO 的完整训练循环。开始在 MATH 上训练策略，并确认你看到验证奖励改进，以及随时间推移的合理 rollout。提供验证奖励相对于步骤的图表，以及一些随时间推移的示例 rollout。

### 6 GRPO 实验

现在我们可以开始实验我们的 GRPO 训练循环，尝试不同的超参数和算法调整。每个实验将需要 2 个 GPU，一个用于 vLLM 实例，一个用于策略。

**关于提前停止运行的说明**。如果你在 200 个 GRPO 步骤之前看到超参数之间的显著差异（例如，配置发散或明显次优），你当然应该随时提前停止实验，为后续运行节省时间和计算。下面提到的 GPU 小时数是粗略估计。

> 问题 9：调整学习率（2 分）（6 H100 小时）
>
> - **交付物：** 从上面建议的超参数开始，对学习率进行扫描并报告最终验证答案奖励（或如果优化器发散则注明发散）。
> - **交付物：** 在 GSM8K 上达到至少 25% 验证准确率的模型。
> - **交付物：** 关于你注意到的其他记录指标的任何其他趋势的简短 2 句话讨论。

对于其余实验，你可以使用在上面的扫描中表现最好的学习率。

**基线的影响**。继续使用上面的超参数（除了你调整的学习率），我们现在将研究基线的影响。我们在同策略设置中，因此我们将比较损失类型：

- `no_baseline`
- `reinforce_with_baseline`

请注意，`use_std_normalization` 在默认超参数中为 `True`。

> 问题 10：基线的影响（2 分）（2 H100 小时）
>
> - **交付物：** 使用 `reinforce_with_baseline` 和 `no_baseline` 训练策略。
> - **交付物：** 与每种损失类型相关的验证奖励曲线。
> - **交付物：** 关于你注意到的其他记录指标的任何其他趋势的简短 2 句话讨论。

对于接下来的几个实验，你应该使用在上述实验中发现的最佳损失类型。

------

**长度归一化**。正如我们在实现 `masked_mean` 时暗示的那样，按序列长度平均损失并不是必要的，甚至是不正确的。如何对损失求和的选择是一个重要的超参数，它导致对策略动作的不同类型的信用归因。

让我们通过 Lambert [2024] 的一个例子来说明这一点。检查 GRPO 训练步骤，我们首先获得每 token 策略梯度损失（暂时忽略裁剪）：

```python
advantages # (batch_size, 1)
per_token_probability_ratios # (batch_size, sequence_length)
per_token_loss = -advantages * per_token_probability_ratios
```

其中我们已经将优势广播到序列长度。让我们比较两种聚合这些每 token 损失的方法：

- 我们实现的 `masked_mean`，它在每个序列中平均未掩码的 token。
- 在每个序列中对未掩码的 token 求和，并除以常数标量（我们的 `masked_normalize` 方法支持 `constant_normalizer != 1.0`）[Liu et. al., 2025, Yu et. al., 2025]。

我们将考虑一个例子，其中批次大小为 2，第一个响应有 4 个 token，第二个响应有 7 个 token。然后，我们可以看到这些归一化方法如何影响梯度。

```python
from your_utils import masked_mean, masked_normalize
ratio = torch.tensor([ [1, 1, 1, 1, 1, 1, 1,], [1, 1, 1, 1, 1, 1, 1,], ], requires_grad=True)
advs = torch.tensor([ [2, 2, 2, 2, 2, 2, 2,], [2, 2, 2, 2, 2, 2, 2,], ])
masks = torch.tensor([ 
    # generation 1: 4 tokens 
    [1, 1, 1, 1, 0, 0, 0,], 
    # generation 2: 7 tokens 
    [1, 1, 1, 1, 1, 1, 1,], 
])
# Normalize with each approach 
max_gen_len = 7 
masked_mean_result = masked_mean(ratio * advs, masks, dim=1) 
masked_normalize_result = masked_normalize( ratio * advs, masks, dim=1, constant_normalizer=max_gen_len)
print("masked_mean", masked_mean_result) 
print("masked_normalize", masked_normalize_result)
# masked_mean tensor([2., 2.], grad_fn=<DivBackward0>) 
# masked_normalize tensor([1.1429, 2.0000], grad_fn=<DivBackward0>)
masked_mean_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad:
# tensor([[0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]]) 
ratio.grad.zero_()
masked_normalize_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad: 
# tensor([[0.1429, 0.1429, 0.1429, 0.1429, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]])
```

> 问题 11：思考长度归一化（1 分）
>
> - **交付物：** 比较两种方法（尚未运行实验）。每种方法的优缺点是什么？是否有任何特定设置或示例，其中一种方法似乎更好？

> 问题 12：长度归一化的影响（2 分）（2 H100 小时）
>
> - **交付物：** 使用端到端 GRPO 训练运行比较 `masked_mean` 和 `masked_normalize` 的归一化。报告验证答案奖励曲线。评论发现，包括任何其他有明显趋势的指标。
> - **提示：** 考虑与稳定性相关的指标，例如梯度范数。

为以下实验修复到表现更好的长度归一化方法。

**使用组标准差的归一化**。回想一下我们基于 Shao et al. [2024]、DeepSeek-AI et al. [2025] 的 `compute_group_normalized_rewards` 的标准实现，其中我们通过组标准差归一化。Liu et al. [2025] 指出，除以组标准差可能会给训练过程引入不希望的偏差：标准差较低的问题（例如，太容易或太难的问题，所有奖励几乎全部为 1 或全部为 0）在训练期间会收到更高的权重。

Liu et al. [2025] 建议移除标准差的归一化，我们已经...

> 问题 13：标准差归一化的影响（2 分）（2 H100 小时）
>
> - **交付物：** 比较 `use_std_normalization == True` 和 `use_std_normalization == False` 的性能。报告验证答案奖励曲线。评论发现，包括任何其他有明显趋势的指标。
> - **提示：** 考虑与稳定性相关的指标，例如梯度范数。

为以下实验修复到表现更好的组归一化方法。

**离策略与同策略**。到目前为止我们实验过的超参数都是同策略的：我们对每个 rollout 批次只采取一个梯度步骤，因此我们几乎完全使用策略梯度的"原则性"近似 $\tilde{g}$（除了上面提到的长度和优势归一化选择）。

虽然这种方法在理论上是合理的且稳定的，但它是低效的。Rollout 需要从策略进行慢速生成，因此是 GRPO 的主要成本；对每个 rollout 批次只采取一个梯度步骤似乎是浪费的，这可能不足以有意义地改变策略的行为。

我们现在将实验离策略训练，其中我们对每个 rollout 批次采取多个梯度步骤（甚至多个 epoch）。

> 问题 14：实现离策略 GRPO
>
> - **交付物**：实现离策略 GRPO 训练。
>
>   根据你上面完整 GRPO 训练循环的实现，你可能已经拥有这样做的基础设施。如果没有，你需要实现以下内容：
>
>   - 你应该能够对每个 rollout 批次采取多个 epoch 的梯度步骤，其中每个 rollout 批次的 epoch 数和优化器更新数由 `rollout_batch_size`、`epochs_per_rollout_batch` 和 `train_batch_size` 控制。
>   - 编辑你的主训练循环，在每个 rollout 批次生成阶段之后和梯度步骤的内循环之前从策略获取响应 logprobs——这些将是 `old_log_probs`。
>   - 我们建议使用 `torch.inference_mode()`。
>   - 你应该使用 `"GRPO-Clip"` 损失类型。

现在我们可以使用每个 rollout 批次的 epoch 数和优化器更新数来控制我们在多大程度上是离策略的。

> 问题 15：离策略 GRPO 超参数扫描（4 分）（12 H100 小时）
>
> - **交付物**：固定 rollout_batch_size = 256，选择 `epochs_per_rollout_batch` 和 `train_batch_size` 的范围进行扫描。首先对有限数量的 GRPO 步骤（$\le 50$）进行广泛扫描，以了解性能情况，然后对更多 GRPO 步骤（200）进行更集中的扫描。提供简要的实验日志，解释你选择的范围。
>
>   与你的同策略运行（epochs_per_rollout_batch = 1 和 train_batch_size = 256）进行比较，报告相对于验证步骤数以及相对于挂钟时间的图表。
>
>   报告验证答案奖励曲线。评论发现，包括任何其他有明显趋势的指标，如熵和响应长度。将模型响应在训练过程中的熵与你之前在 EI 实验中观察到的进行比较。
>
> - **提示：** 你需要更改 `gradient_accumulation_steps` 以保持内存使用恒定。

**在离策略设置中消融裁剪**。回想一下，GRPO-Clip 中裁剪的目的是防止策略在对单个 rollout 批次采取许多梯度步骤时偏离旧策略太远。接下来，我们将在离策略设置中消融裁剪，以测试它在多大程度上实际上是必要的。换句话说，我们将使用每 token 损失

$$
-\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\theta_{old}}(o_t|q,o_{<t})}A_t.
$$

> **问题 (grpo_off_policy_clip_ablation)：离策略 GRPO-Clip 消融（2 分）（2 H100 小时）**
>
> - **交付物：** 将未裁剪的每 token 损失实现为新的损失类型 `"GRPO-No-Clip"`。从上一个问题中获取你表现最好的离策略超参数，并运行未裁剪版本的损失。报告验证答案奖励曲线。与你的 GRPO-Clip 运行相比，评论发现，包括任何其他有明显趋势的指标，如熵、响应长度和梯度范数。

**提示的影响**。作为最后一次消融，我们将研究一个令人惊讶的现象：RL 期间使用的提示可能会对模型的性能产生巨大影响，这取决于模型的预训练方式。我们将不使用 `data/r1_zero.prompt` 处的 `R1-Zero` 提示，而是使用 `data/question_only.prompt` 处的极其简单的提示：

```
{question}
```

你将同时使用此提示进行训练和验证，并将你的奖励函数（在训练和验证中都使用）更改为位于 `drgrpo_grader.py` 中的 `question_only_reward_fn`。

> 问题 16：提示消融（2 分）（2 H100 小时）
>
> - **交付物：** 报告 R1-Zero 提示和仅问题提示的验证答案奖励曲线。指标如何比较，包括任何其他有明显趋势的指标，如熵、响应长度和梯度范数？尝试解释你的发现。

## 7. 使用 LLM 进行科学发现：接吻数挑战

在前面的部分中，你在"真实答案"已知的任务上训练模型（即数学问题的答案）。在这个最后的开放部分中，你将使用语言模型来完成更具挑战性的任务：**科学发现**。你的目标是找到一个著名数学问题的新*下界*，其中最优答案是未知的。

### 7.1 问题：11 维中的接吻数

$d$ 维中的**接吻数** $\tau_d$ 是可以同时接触（或"接吻"）相同大小的中心单位球的最大非重叠单位球数。找到 $\tau_d$ 的精确值是一个众所周知的难题。这些值仅在 $d = 1, 2, 3, 4, 8, 24$ 时已知。对于 $d=11$，精确值未知，但已知界限为 $595 \le \tau_{11} \le 870$。

你的任务是使用 LLM 找到一组大的向量，证明 $\tau_{11}$ 的强下界。

### 7.2 你的任务：可验证的构造

你将构造 $\mathbb{R}^{11}$ 中的一组整数向量 $C$（即 $C \subset \mathbb{Z}^{11}$），使得 $0 \notin C$ 且以下条件成立：

$$\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|$$

如果此条件成立，可以证明以点 $\{2x/\|x\| : x \in C\}$ 为中心的单位球形成有效的接吻配置。这意味着你将建立一个新的下界，$\tau_{11} \geq |C|$。

**你的分数就是 $|C|$，即你集合中的向量数。**

### 7.3 资源和评估

为了帮助你，我们提供了几个资源：

1. **免费 API 访问：** 你将获得 **Qwen3-32B** 的免费 API 积分，这是一个非常强大的模型。我们鼓励你使用此模型，但你也可以使用你有权访问的任何其他模型。注意：我们不会退还任何 API 成本，我们感谢你使用便宜的模型来获得良好的结果，所以我们不希望你在此任务上花费大量资金。

2. **起始程序：** 在 `data/kissing_number/program.py` 中，你将找到一个（非常简单的）起始程序，它输出一组向量。这是你将修改的文件。

3. **验证器：** 在 `data/kissing_number/evaluator.py` 中，我们提供了一个验证器脚本。你可以从终端运行它：

   Bash

   ```
   python data/kissing_number/evaluator.py data/kissing_number/program.py
   ```

   验证器将在沙盒环境中运行你的 `program.py`，提取向量集 $C$，并检查条件。它将输出指标，包括 `num_points`（$|C|$）、`dimension`（必须为 11）和 `validity`（如果条件成立则为 1.0，否则为 0.0）。你的分数是 `num_points` *当且仅当* `validity` 为 1.0。

### 7.4 建议的方法

这是一个开放的问题。你可以使用任何你喜欢的方法。以下是一些受本作业中的技术和最新研究启发的建议。

1. 基线：简单提示

首先简单地要求模型（例如，Qwen3-32B）解决问题。

> **提示：** "I need to find a set of integer vectors C in 11 dimensions such that 0 is not in C and $\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|$. My score is the number of vectors in C. Please write a Python program that defines a global variable `points` as a list of such vectors."

通过验证器运行输出。它可能会失败或给出非常小的分数。

2. 智能体式改进

这是真正发现的开始。将验证器视为智能体循环中的工具（类似于论文 [arXiv:2507.15855] 中的方法）。

- **步骤 1：生成。** 提示 LLM 生成带有候选集 `points` 的 Python 脚本。

- **步骤 2：验证。** 运行 `evaluator.py` 并获取反馈。

- **步骤 3：改进（循环）。**

  - **如果失败（validity: 0.0）：** 验证器将给出特定错误，例如 `"Minimum squared distance 36 < maximum squared norm 40"`。将此*确切错误*复制回你的提示。

    > **提示：** "Your previous attempt failed with this error: `Minimum squared distance 36 < maximum squared norm 40`. This means the condition was violated. Please analyze your set of vectors and propose a new, corrected set that fixes this error."

  - **如果成功（validity: 1.0）：** 你有一个有效的下界！现在，尝试改进它。

    > **提示：** "Your previous set of vectors was valid and achieved a score of [Your Score]. This is great! Now, can you try to *add more vectors* to this set while still satisfying the condition? For example, can you find a new vector `z` such that its norm is no more than the current max norm, and its distance to all other vectors is at least that max norm?"

重复此循环，使用你的对话历史来建立在先前成功的基础上并从失败中学习。这是一种手动、验证器引导的搜索形式。

3. 使用验证器的 Best-of-N

你可以应用第 3.3 节中的 Best@N 想法。

1. 从 LLM 生成 $N$ 个不同的程序/向量集（例如，使用高温或不同的"种子"提示）。
2. 在所有 $N$ 个上运行 `evaluator.py`。
3. 你的"最佳"样本是具有 `validity: 1.0` 和最高 `num_points` 的样本。

这是一种强大的测试时方法，使用验证器作为你的"选择机制"而不是对数似然。

4. 混合方法（你可以将 Best-of-N 与任何方法结合）

> 问题 17：接吻数挑战（10 分）
>
> **交付物**：
>
> 1. **`program.py`**：你最终的、表现最好的 Python 脚本，位于 `data/kissing_number/program.py`。它必须可由 `evaluator.py` 运行并输出你最好的向量集 $C$。
> 2. **`conversation_log.json`**：你与 LLM(s) 交互的*完整对话日志*（作为 JSON 字典）。这是强制性的，以显示你的工作以及你如何使用模型进行发现。
> 3. **`report.md`**：一份 1-2 页的报告，详细说明：
>    - **方法论：** 你使用了什么方法？（例如，"使用 Qwen3-32B 的迭代改进循环"、"使用验证器的 Best@N"等）。
>    - **过程：** 描述你的"旅程"。你的初始分数是多少？你的最终分数是多少？展示 1-2 个导致突破（或有趣失败）的提示示例。
>    - **最终结果：** 说明你的最终分数（$|C|$）对于 $d=11$。
>    - **反思：** 你学到了什么？你策略中最有效的部分是什么？
>
> **评分**：这个问题是开放式的。你的成绩将基于你在报告和对话日志中展示的努力、创造力和严谨性，以及你达到的最终分数 $|C|$。具有非平凡分数（$|C| > 11$）和清晰报告的有效提交将获得良好的成绩。出色的分数将获得加分。
