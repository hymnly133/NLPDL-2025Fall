from __future__ import annotations

from typing import Callable, Literal

import torch


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """
    Compute group-normalized rewards (advantages) for GRPO.

    For each group of responses (group_size responses per question), compute
    raw rewards and then normalize them within the group.

    Args:
        reward_fn: Callable that scores rollout responses against ground truths.
            Takes (response, ground_truth) and returns a dict with keys
            "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str], rollouts from the policy.
            Length is rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str], ground truths for the examples.
            Length is rollout_batch_size, because each ground truth is repeated
            group_size times.
        group_size: int, number of responses per question (group).
        advantage_eps: float, small constant to avoid division by zero in normalization.
        normalize_by_std: bool, if True, divide by per-group standard deviation;
            otherwise subtract only the group mean.

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            advantages: shape (rollout_batch_size,). Group-normalized rewards.
            raw_rewards: shape (rollout_batch_size,). Unnormalized rewards.
            metadata: dict with statistics to log (e.g., mean, std, max/min of rewards).
    """
    # Compute raw rewards for each response
    raw_rewards_list = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(response, ground_truth)
        raw_rewards_list.append(reward_dict["reward"])

    raw_rewards = torch.tensor(raw_rewards_list, dtype=torch.float32)

    # Compute group-normalized rewards (advantages)
    rollout_batch_size = len(rollout_responses)
    n_groups = rollout_batch_size // group_size
    advantages = torch.zeros_like(raw_rewards)

    # Compute statistics for metadata
    all_group_means = []
    all_group_stds = []

    # Process each group
    for group_idx in range(n_groups):
        start_idx = group_idx * group_size
        end_idx = start_idx + group_size
        group_rewards = raw_rewards[start_idx:end_idx]

        # Compute group mean
        group_mean = torch.mean(group_rewards)
        all_group_means.append(group_mean.item())

        # Compute advantages for this group
        if normalize_by_std:
            # Normalize by standard deviation: (r - mean) / (std + eps)
            group_std = torch.std(group_rewards)
            all_group_stds.append(group_std.item())
            advantages[start_idx:end_idx] = (group_rewards - group_mean) / (
                group_std + advantage_eps
            )
        else:
            # Only subtract mean: r - mean
            advantages[start_idx:end_idx] = group_rewards - group_mean
            all_group_stds.append(0.0)  # No std normalization

    # Compute metadata
    metadata = {
        "mean_reward": torch.mean(raw_rewards).item(),
        "std_reward": torch.std(raw_rewards).item(),
        "min_reward": torch.min(raw_rewards).item(),
        "max_reward": torch.max(raw_rewards).item(),
        "mean_group_mean": sum(all_group_means) / len(all_group_means) if all_group_means else 0.0,
        "mean_group_std": sum(all_group_stds) / len(all_group_stds) if all_group_stds else 0.0,
    }

    return advantages, raw_rewards, metadata


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute policy gradient loss using either raw rewards or advantages.

    Args:
        raw_rewards_or_advantages: torch.Tensor of shape (batch_size, 1): 
            the raw rewards or advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.

    Returns:
        torch.Tensor of shape (batch_size, sequence_length): 
            the policy gradient per-token loss.
    """
    return -raw_rewards_or_advantages * policy_log_probs


def compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GRPO-Clip loss.

    Args:
        advantages: torch.Tensor of shape (batch_size, 1): 
            the advantages for each rollout response.
        policy_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the policy.
        old_log_probs: torch.Tensor of shape (batch_size, sequence_length): 
            the log-probs of the old policy.
        cliprange: float, the clip range for the ratio.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            torch.Tensor of shape (batch_size, sequence_length): 
                the GRPO-Clip per-token loss.
            dict[str, torch.Tensor]: metadata for the GRPO-Clip loss 
                (used to compute clip fraction).
    """
    # Compute probability ratio: π_θ / π_old = exp(log π_θ - log π_old)
    ratio = torch.exp(policy_log_probs - old_log_probs)
    
    # Broadcast advantages from (batch_size, 1) to (batch_size, sequence_length)
    advantages_broadcast = advantages.expand_as(policy_log_probs)
    
    # Compute clipped ratio
    clipped_ratio = torch.clamp(ratio, 1 - cliprange, 1 + cliprange)
    
    # Compute loss: -min(ratio * A, clipped_ratio * A)
    loss = -torch.min(
        ratio * advantages_broadcast,
        clipped_ratio * advantages_broadcast,
    )
    
    # Compute clip fraction: fraction of tokens that were clipped
    clipped = (ratio != clipped_ratio).float()
    metadata = {
        "clip_fraction": clipped.mean().item(),
    }
    return loss, metadata


def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    选择并计算所需的策略梯度损失。

    Args:
        policy_log_probs (torch.Tensor):
            形状 (batch_size, sequence_length)。来自正在训练的
            策略的每 token 对数概率。
        loss_type (Literal):
            "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip" 之一。
        raw_rewards (torch.Tensor | None):
            如果 loss_type == "no_baseline" 则需要；形状 (batch_size, 1)。
        advantages (torch.Tensor | None):
            对于 "reinforce_with_baseline" 和 "grpo_clip" 需要；
            形状 (batch_size, 1)。
        old_log_probs (torch.Tensor | None):
            对于 "grpo_clip" 需要；形状 (batch_size, sequence_length)。
        cliprange (float | None):
            对于 "grpo_clip" 需要；用于裁剪的标量 ε。

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]:
            loss:
                形状 (batch_size, sequence_length) 的张量，每 token 损失。
            metadata:
                来自底层例程的统计信息字典（例如，GRPO-Clip 的裁剪
                分数）。

    Notes:
        • 根据需要委托给 `compute_naive_policy_gradient_loss` 或
          `compute_grpo_clip_loss`。
        • 执行参数检查（断言所需的张量/值存在）。
        • 将任何返回的元数据聚合到单个字典中。
    """
    if loss_type == "no_baseline":
        loss = compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs)
        return loss, {}
    elif loss_type == "reinforce_with_baseline":
        loss = compute_naive_policy_gradient_loss(advantages, policy_log_probs)
        return loss, {}
    elif loss_type == "grpo_clip":
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    else:
        raise ValueError(f"Invalid loss type: {loss_type}")
    
    
def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
) -> torch.Tensor:
    """
    沿给定维度计算 `tensor` 的均值，仅考虑
    `mask == 1` 的那些元素。

    Args:
        tensor (torch.Tensor):
            要平均的数据。
        mask (torch.Tensor):
            与 `tensor` 相同的形状；位置为 1 的包含在均值中。
        dim (int | None):
            要平均的维度。如果为 `None`，计算
            所有掩码元素的均值。

    Returns:
        torch.Tensor:
            掩码均值；形状遵循 `tensor.mean(dim)` 语义。
    """
    
    # Convert mask to float for computation
    mask_float = mask.float()
    # print(f"mask_float: {mask_float}")
    # Compute weighted sum: sum of tensor values where mask==1
    weighted_sum = (tensor * mask_float).sum(dim=dim)
    
    # Compute sum of mask values (number of valid elements)
    mask_sum = mask_float.sum(dim=dim)
    
    # Avoid division by zero: if mask_sum is 0, return 0
    # Use a small epsilon to avoid numerical issues
    # epsilon = 1e-16
    return weighted_sum / (mask_sum)


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    执行一个微批次的前向和反向传播。

    Args:
        policy_log_probs (batch_size, sequence_length):
            来自正在训练的策略的每 token 对数概率。
        response_mask (batch_size, sequence_length):
            响应 token 为 1，提示/填充为 0。
        gradient_accumulation_steps:
            每次优化器步骤的微批次数。
        loss_type:
            "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip" 之一。
        raw_rewards:
            当 loss_type == "no_baseline" 时需要；形状 (batch_size, 1)。
        advantages:
            当 loss_type != "no_baseline" 时需要；形状 (batch_size, 1)。
        old_log_probs:
            对于 GRPO-Clip 需要；形状 (batch_size, sequence_length)。
        cliprange:
            GRPO-Clip 的裁剪参数 ε。

    Returns:
        (loss, metadata)
        loss:
            标量张量。微批次损失，已调整梯度累积。我们返回它以便记录日志。
        metadata:
            包含底层损失调用的元数据以及您可能想要记录的任何其他统计信息的字典。
    """
    # 1. 计算每个 token 的策略梯度损失
    print("grpo_microbatch_train_step")
    per_token_loss, loss_metadata = compute_policy_gradient_loss(
        policy_log_probs=policy_log_probs,
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        old_log_probs=old_log_probs,
        cliprange=cliprange,
    )
    
    # 2. 使用 masked_mean 沿序列维度聚合，得到每个样本的损失
    # per_token_loss: (batch_size, sequence_length)
    # response_mask: (batch_size, sequence_length)
    # 结果: (batch_size,)
    per_example_loss = masked_mean(
        tensor=per_token_loss,
        mask=response_mask,
        dim=1,  # 沿序列维度求平均
    )
    
    # 3. 对批次维度求平均，得到标量损失
    loss = per_example_loss.mean()
    
    # 4. 调整梯度累积：除以累积步数
    # 这样当我们累积多个微批次时，梯度的总和是正确的
    adjusted_loss = loss / gradient_accumulation_steps
    
    print("adjusted_loss", adjusted_loss)
    # 5. 反向传播
    adjusted_loss.backward()
    print("backward done")
    # 准备返回的元数据
    metadata = {
        "per_example_loss_mean": per_example_loss.mean().item(),
        "per_example_loss_std": per_example_loss.std().item(),
        **loss_metadata,  # 包含来自 compute_policy_gradient_loss 的元数据
    }
    
    # 返回未调整的损失（用于日志记录）和元数据
    return loss, metadata