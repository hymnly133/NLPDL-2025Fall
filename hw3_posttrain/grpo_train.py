"""
GRPO Training Script (Problems 9-16)

This script implements the complete GRPO training loop with support for:
- Different loss types (no_baseline, reinforce_with_baseline, grpo_clip)
- On-policy and off-policy training
- Length normalization ablations
- Standard deviation normalization ablations
- Different prompts (r1_zero, question_only)

Usage:
    python grpo_train.py --loss_type reinforce_with_baseline --n_grpo_steps 200
"""

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
from datetime import datetime

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from torch.utils.data import Dataset
import typer
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# Import GRPO utilities from grpo.py
from grpo import (
    compute_group_normalized_rewards,
    compute_policy_gradient_loss,
    masked_mean,
    grpo_microbatch_train_step,
)
from data.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from zero_shot import get_prompt, get_data


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompt_template(prompt_path: Path) -> str:
    """Load prompt template from file."""
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found at {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


class GSM8KDataset(Dataset):
    """Dataset for GSM8K problems."""
    
    def __init__(self, data_path: Path, prompt_template: str):
        self.prompt_template = prompt_template
        self.examples = []
        
        with data_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                prompt = prompt_template.format(question=data["question"])
                self.examples.append((prompt, data["answer"]))
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        return self.examples[idx]


def tokenize_prompt_and_output(
    prompt_strs: List[str],
    output_strs: List[str],
    tokenizer: AutoTokenizer,
    max_seq_len: int = 2048,
) -> Dict[str, torch.Tensor]:
    """
    Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: AutoTokenizer, the tokenizer to use.
        max_seq_len: int, maximum sequence length.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, seq_len):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, seq_len):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, seq_len):
                a mask on the response tokens in `labels`.
    """
    batch_size = len(prompt_strs)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    
    input_ids_list = []
    labels_list = []
    response_mask_list = []
    
    for i in range(batch_size):
        # Tokenize prompt and output separately
        prompt_encoded = tokenizer(prompt_strs[i], add_special_tokens=False, return_tensors="pt")
        output_encoded = tokenizer(output_strs[i], add_special_tokens=False, return_tensors="pt")
        
        prompt_ids = prompt_encoded["input_ids"][0].tolist()
        output_ids = output_encoded["input_ids"][0].tolist()
        
        # Combine: prompt + output (full sequence)
        full_ids = prompt_ids + output_ids
        
        # Truncate if too long (keep prompt as much as possible)
        if len(full_ids) > max_seq_len:
            # Keep prompt, truncate output
            prompt_len = len(prompt_ids)
            max_output_len = max_seq_len - prompt_len
            if max_output_len > 0:
                full_ids = prompt_ids + output_ids[:max_output_len]
            else:
                # Prompt itself is too long, truncate prompt
                full_ids = prompt_ids[:max_seq_len]
        
        # Create input_ids (remove last token for next-token prediction)
        input_ids = full_ids[:-1] if len(full_ids) > 1 else [pad_token_id]
        
        # Create labels (shifted by 1, same as input_ids but shifted)
        labels = full_ids[1:] if len(full_ids) > 1 else [pad_token_id]
        
        # Create response mask: 1 for output tokens, 0 for prompt tokens
        prompt_len = len(prompt_ids)
        # Labels length matches input_ids length
        response_mask = [0] * max(0, prompt_len - 1) + [1] * max(0, len(labels) - (prompt_len - 1))
        
        # Ensure all have same length
        target_len = len(input_ids)
        if len(labels) < target_len:
            labels = labels + [pad_token_id] * (target_len - len(labels))
            response_mask = response_mask + [0] * (target_len - len(response_mask))
        elif len(labels) > target_len:
            labels = labels[:target_len]
            response_mask = response_mask[:target_len]
        
        # Pad to max_seq_len
        pad_len = max_seq_len - target_len
        if pad_len > 0:
            input_ids = input_ids + [pad_token_id] * pad_len
            labels = labels + [pad_token_id] * pad_len
            response_mask = response_mask + [0] * pad_len
        
        input_ids_list.append(input_ids)
        labels_list.append(labels)
        response_mask_list.append(response_mask)
    
    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "response_mask": torch.tensor(response_mask_list, dtype=torch.long),
    }


def get_response_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Get the conditional log-probs of the response given the prompt,
    and optionally the entropy of the next token predictions.

    Args:
        model: PreTrainedModel, the model to score.
        input_ids: torch.Tensor of shape (batch_size, sequence_length):
            the tokenized prompt and output.
        labels: torch.Tensor of shape (batch_size, sequence_length):
            shifted input_ids.
        return_token_entropy: bool, whether to return the entropy of the
            next token predictions.

    Returns:
        dict[str, torch.Tensor]:
            "log_probs": torch.Tensor of shape (batch_size, sequence_length):
                the conditional log-probs of the response given the prompt.
            "token_entropy": Optional[torch.Tensor] of shape (batch_size, sequence_length):
                the entropy of the next token predictions.
    """
    # Forward pass
    print("start getting response log probs")
    print(input_ids.shape)
    import gc
    gc.collect()
    from vllm.distributed.parallel_state import destroy_model_parallel
    destroy_model_parallel()
    outputs = model(input_ids=input_ids)
    logits = outputs.logits  # (batch_size, seq_len, vocab_size)
    print("end getting response log probs")
    # Compute log probabilities for all tokens
    log_probs_all = torch.nn.functional.log_softmax(logits, dim=-1)  # (batch_size, seq_len, vocab_size)
    
    # Get log prob for the actual token at each position
    batch_size, seq_len, vocab_size = log_probs_all.shape
    labels_expanded = labels.unsqueeze(-1)  # (batch_size, seq_len, 1)
    
    # Gather log probs for the actual tokens
    log_probs_selected = torch.gather(
        log_probs_all,
        dim=2,
        index=labels_expanded,
    ).squeeze(-1)  # (batch_size, seq_len)
    
    result = {"log_probs": log_probs_selected}
    
    if return_token_entropy:
        # Compute entropy: -sum(p * log(p)) over vocabulary dimension
        probs = torch.nn.functional.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * log_probs_all, dim=-1)  # (batch_size, seq_len)
        result["token_entropy"] = entropy
    
    return result


def vllm_generate(
    llm: LLM,
    prompts: List[str],
    n: int = 1,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 1024,
    stop: Optional[List[str]] = None,
    min_tokens: int = 4,
) -> List[List[str]]:
    """
    Generate completions using vLLM.

    Args:
        llm: LLM instance from vLLM.
        prompts: List of prompt strings.
        n: Number of samples per prompt.
        temperature: Sampling temperature.
        top_p: Top-p sampling parameter.
        max_tokens: Maximum tokens to generate.
        stop: Stop tokens.
        min_tokens: Minimum tokens to generate.

    Returns:
        List of lists of completions. Each inner list contains n completions for one prompt.
    """
    # Expand prompts: repeat each prompt n times
    expanded_prompts = []
    for prompt in prompts:
        expanded_prompts.extend([prompt] * n)
    
    print(stop)
    print(expanded_prompts[0])
    print(max_tokens)
    # Create sampling params
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=stop,
        min_tokens=min_tokens,
        include_stop_str_in_output=True,
    )
    
    # Generate
    outputs = llm.generate(expanded_prompts, sampling_params)
    
    # Reorganize: group by original prompt
    results = []
    for i in range(len(prompts)):
        start_idx = i * n
        end_idx = (i + 1) * n
        completions = []
        for output in outputs[start_idx:end_idx]:
            text = output.outputs[0].text
            completions.append(text)
        results.append(completions)
    
    return results

    


@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""

    # Model and data
    model_name: str = "Qwen/Qwen3-0.6B"
    train_path: Path = Path("./data/gsm8k/train.jsonl")
    val_path: Path = Path("./data/gsm8k/test.jsonl")
    prompt_path: Path = Path("./data/r1_zero.prompt")
    results_dir: Path = Path("results/grpo")

    # GRPO hyperparameters
    n_grpo_steps: int = 200
    learning_rate: float = 1e-5
    advantage_eps: float = 1e-6
    rollout_batch_size: int = 256
    group_size: int = 8
    sampling_temperature: float = 1.0
    sampling_min_tokens: int = 4
    sampling_max_tokens: int = 1024

    # Training configuration
    epochs_per_rollout_batch: int = 1  # On-policy by default
    train_batch_size: int = 128  # On-policy by default
    gradient_accumulation_steps: int = 128  # microbatch size = 2
    grad_clip: float = 1.0
    max_seq_len: int = 1532

    # Loss configuration
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = "reinforce_with_baseline"
    use_std_normalization: bool = True
    use_length_normalization: bool = True
    cliprange: float = 0.2  # For GRPO-Clip

    # Prompt configuration
    prompt_type: Literal["r1_zero", "question_only"] = "r1_zero"

    # Logging and evaluation
    eval_every_steps: int = 5
    eval_batch_size: int = 128
    save_every_steps: int = 50
    log_every_steps: int = 1

    # System
    seed: int = 42
    gpu_memory_utilization: float = 0.5
    sync_every_steps: int = 1  # Sync model to vLLM every N steps (1 = every step, for on-policy)
    old_log_probs_batch_size: int = 1 # Batch size for computing old log probs (smaller = less memory)

    def __post_init__(self):
        # Validation
        assert self.train_batch_size % self.gradient_accumulation_steps == 0
        assert self.rollout_batch_size % self.group_size == 0
        assert self.train_batch_size >= self.group_size

        # Computed values
        self.micro_train_batch_size = self.train_batch_size // self.gradient_accumulation_steps
        self.n_prompts_per_rollout_batch = self.rollout_batch_size // self.group_size
        self.n_microbatches_per_rollout_batch = self.rollout_batch_size // self.micro_train_batch_size

        # Set prompt and reward function based on prompt_type
        if self.prompt_type == "question_only":
            self.prompt_path = Path("./data/question_only.prompt")
            self.reward_fn = question_only_reward_fn
        else:
            self.prompt_path = Path("./data/r1_zero.prompt")
            self.reward_fn = r1_zero_reward_fn


class GRPOTrainer:
    """GRPO Trainer implementing the full training loop."""

    def __init__(self, config: GRPOConfig):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Set up results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{config.loss_type}_std{config.use_std_normalization}_len{config.use_length_normalization}"
        self.run_dir = config.results_dir / f"{exp_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        with (self.run_dir / "config.json").open('w') as f:
            json.dump(asdict(config), f, indent=2, default=str)

        # Load prompt template and datasets
        self.prompt_template = load_prompt_template(config.prompt_path)
        self.train_ds = GSM8KDataset(config.train_path, self.prompt_template)
        self.val_ds = GSM8KDataset(config.val_path, self.prompt_template)

        print(f"Loaded {len(self.train_ds)} training examples")
        print(f"Loaded {len(self.val_ds)} validation examples")

        # Initialize vLLM for generation
        print("Initializing vLLM for generation...")
        self.llm = LLM(
            model=config.model_name,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_model_len=config.max_seq_len,
        )

        # Initialize torch model for training
        print("Initializing torch model for training...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.train()

        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.0,
            betas=(0.9, 0.95),
        )

        # Training state
        self.global_step = 0
        self.training_logs = []
        
        # Create temporary directory for model syncing
        self.temp_sync_dir = self.run_dir / "temp_sync_model"
        self.temp_sync_dir.mkdir(exist_ok=True)

    def sync_model_to_vllm(self):
        """
        Sync trained model weights to vLLM instance.
        
        This is critical for on-policy training, where rollouts should be
        generated using the current policy, not an outdated one.
        """
        print("  Syncing model weights to vLLM...")
        
        # Save current training model to temporary directory
        self.model.save_pretrained(self.temp_sync_dir)
        self.tokenizer.save_pretrained(self.temp_sync_dir)
        
        # Release old vLLM instance to free GPU memory
        from vllm.distributed.parallel_state import destroy_model_parallel
        import gc
        destroy_model_parallel()
        del self.llm # Isn't necessary for releasing memory, but why not
        gc.collect()
        torch.cuda.empty_cache()
        # Reload vLLM with updated weights
        self.llm = LLM(
            model=str(self.temp_sync_dir),
            gpu_memory_utilization=self.cfg.gpu_memory_utilization,
            max_model_len=self.cfg.max_seq_len,
        )
        print("  Model sync complete.")

    def sample_train_prompts(self, n_prompts: int) -> List[Tuple[str, str]]:
        """Sample random prompts from training set."""
        indices = random.sample(range(len(self.train_ds)), k=min(n_prompts, len(self.train_ds)))
        return [self.train_ds[i] for i in indices]

    def generate_rollouts(self, prompts: List[str], n_samples: int) -> List[str]:
        """Generate rollouts using vLLM."""
        # Determine stop tokens based on prompt type
        if self.cfg.prompt_type == "question_only":
            stop_tokens = ["\n\n", self.tokenizer.eos_token]
        else:
            # Stop at first </answer> tag
            stop_tokens = ["</answer>"]

        print("start generating rollouts")
        all_completions = vllm_generate(
            self.llm,
            prompts,
            n=n_samples,
            temperature=self.cfg.sampling_temperature,
            top_p=1.0,
            max_tokens=self.cfg.sampling_max_tokens,
            stop=stop_tokens,
            min_tokens=self.cfg.sampling_min_tokens,
        )
        print("end generating rollouts")
        # Flatten: n_prompts * group_size completions
        rollouts = []
        for completions_per_prompt in all_completions:
            rollouts.extend(completions_per_prompt)

        return rollouts

    @torch.no_grad()
    def evaluate(self, n_samples: Optional[int] = None) -> Dict[str, float]:
        """Evaluate on validation set."""
        if n_samples is None:
            # Evaluate on ≥ 1024 validation examples when comparing hyperparameters
            n_samples = max(self.cfg.eval_batch_size, min(1024, len(self.val_ds)))

        # Sample validation examples
        val_indices = random.sample(range(len(self.val_ds)), k=n_samples)
        val_prompts = [self.val_ds[i][0] for i in val_indices]
        val_golds = [self.val_ds[i][1] for i in val_indices]

        # Generate single completion per prompt
        completions = self.generate_rollouts(val_prompts, n_samples=1)

        # Compute rewards
        total_reward = 0.0
        total_format = 0.0
        total_answer = 0.0

        for completion, gold in zip(completions, val_golds):
            scores = self.cfg.reward_fn(completion, gold)
            total_reward += scores.get("reward", 0.0)
            total_format += scores.get("format_reward", 0.0)
            total_answer += scores.get("answer_reward", 0.0)

        return {
            "reward": total_reward / n_samples,
            "format_reward": total_format / n_samples,
            "answer_reward": total_answer / n_samples,
        }

    def train_step(self) -> Dict[str, float]:
        """Execute one GRPO training step."""
        step_metrics = {}

        # 1. Sample prompts and generate rollouts
        sampled_examples = self.sample_train_prompts(self.cfg.n_prompts_per_rollout_batch)
        prompts = [ex[0] for ex in sampled_examples]
        golds = [ex[1] for ex in sampled_examples]

        print(f"  Generating {self.cfg.rollout_batch_size} rollouts...")
        rollouts = self.generate_rollouts(prompts, n_samples=self.cfg.group_size)

        # 2. Compute rewards and advantages
        repeated_golds = [gold for gold in golds for _ in range(self.cfg.group_size)]

        advantages, raw_rewards, reward_metadata = compute_group_normalized_rewards(
            reward_fn=self.cfg.reward_fn,
            rollout_responses=rollouts,
            repeated_ground_truths=repeated_golds,
            group_size=self.cfg.group_size,
            advantage_eps=self.cfg.advantage_eps,
            normalize_by_std=self.cfg.use_std_normalization,
        )

        # Log train rewards: Total, Format, Answer
        step_metrics["train/mean_reward"] = reward_metadata.get("mean_reward", 0.0)
        step_metrics["train/std_reward"] = reward_metadata.get("std_reward", 0.0)
        step_metrics["train/min_reward"] = reward_metadata.get("min_reward", 0.0)
        step_metrics["train/max_reward"] = reward_metadata.get("max_reward", 0.0)
        
        # Compute format and answer rewards separately
        format_rewards = []
        answer_rewards = []
        for rollout, gold in zip(rollouts, repeated_golds):
            scores = self.cfg.reward_fn(rollout, gold)
            format_rewards.append(scores.get("format_reward", 0.0))
            answer_rewards.append(scores.get("answer_reward", 0.0))
        
        step_metrics["train/mean_format_reward"] = sum(format_rewards) / len(format_rewards) if format_rewards else 0.0
        step_metrics["train/mean_answer_reward"] = sum(answer_rewards) / len(answer_rewards) if answer_rewards else 0.0

        # 3. Tokenize rollouts
        repeated_prompts = [prompt for prompt in prompts for _ in range(self.cfg.group_size)]
        tokenized = tokenize_prompt_and_output(
            repeated_prompts,
            rollouts,
            self.tokenizer,
            max_seq_len=self.cfg.max_seq_len,
        )

        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        response_mask = tokenized["response_mask"]

        # 4. Get old log probs if doing off-policy or GRPO-Clip
        # Compute once and reuse for each epoch (don't recompute every epoch)
        old_log_probs = None
        if self.cfg.loss_type == "grpo_clip" or self.cfg.epochs_per_rollout_batch > 1:
            print(f"  Computing old log probs (batch_size={self.cfg.old_log_probs_batch_size})...")
            self.model.eval()
            old_log_probs_list = []
            for i in range(0, len(input_ids), self.cfg.old_log_probs_batch_size):
                batch_input = input_ids[i:i+self.cfg.old_log_probs_batch_size].to(self.device)
                batch_labels = labels[i:i+self.cfg.old_log_probs_batch_size].to(self.device)
                with torch.inference_mode():  # Do not differentiate with respect to old log probs
                    result = get_response_log_probs(
                        self.model,
                        batch_input,
                        batch_labels,
                        return_token_entropy=False,
                    )
                # Detach to ensure no gradients flow through old_log_probs
                old_log_probs_list.append(result["log_probs"].detach().cpu())
            old_log_probs = torch.cat(old_log_probs_list, dim=0)
            self.model.train()

        # 5. Training loop: epochs and microbatches
        epoch_losses = []
        epoch_grad_norms = []
        epoch_entropies = []
        epoch_clip_fractions = []

        for epoch in range(self.cfg.epochs_per_rollout_batch):
            # Shuffle indices for this epoch
            indices = torch.randperm(len(input_ids))
            
            # Track gradient accumulation counter per epoch
            # This ensures proper gradient accumulation within each epoch
            grad_accum_counter = 0
            n_microbatches = (len(indices) + self.cfg.micro_train_batch_size - 1) // self.cfg.micro_train_batch_size

            for mb_idx in range(0, len(indices), self.cfg.micro_train_batch_size):
                # Get microbatch indices
                mb_indices = indices[mb_idx:mb_idx + self.cfg.micro_train_batch_size]

                # Prepare microbatch
                mb_input = input_ids[mb_indices].to(self.device)
                mb_labels = labels[mb_indices].to(self.device)
                mb_mask = response_mask[mb_indices].to(self.device)
                mb_advantages = advantages[mb_indices].unsqueeze(1).to(self.device)
                mb_raw_rewards = raw_rewards[mb_indices].unsqueeze(1).to(self.device)

                mb_old_log_probs = None
                if old_log_probs is not None:
                    # Ensure old_log_probs is detached (no gradients)
                    mb_old_log_probs = old_log_probs[mb_indices].to(self.device).detach()

                # Forward pass to get policy log probs
                result = get_response_log_probs(
                    self.model,
                    mb_input,
                    mb_labels,
                    return_token_entropy=True,
                )
                policy_log_probs = result["log_probs"]
                token_entropy = result["token_entropy"]

                # Compute loss and backward
                loss, loss_metadata = grpo_microbatch_train_step(
                    policy_log_probs=policy_log_probs,
                    response_mask=mb_mask,
                    gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
                    loss_type=self.cfg.loss_type,
                    raw_rewards=mb_raw_rewards if self.cfg.loss_type == "no_baseline" else None,
                    advantages=mb_advantages if self.cfg.loss_type != "no_baseline" else None,
                    old_log_probs=mb_old_log_probs,
                    cliprange=self.cfg.cliprange if self.cfg.loss_type == "grpo_clip" else None,
                )

                epoch_losses.append(loss.item())
                avg_entropy = masked_mean(token_entropy, mb_mask, dim=None).item()
                epoch_entropies.append(avg_entropy)

                if "clip_fraction" in loss_metadata:
                    epoch_clip_fractions.append(loss_metadata["clip_fraction"])

                # Increment gradient accumulation counter
                grad_accum_counter += 1
                
                # Optimizer step every gradient_accumulation_steps microbatches
                # Also update on the last microbatch of the epoch if there are accumulated gradients
                should_update = (
                    grad_accum_counter % self.cfg.gradient_accumulation_steps == 0 or
                    (mb_idx + self.cfg.micro_train_batch_size >= len(indices) and grad_accum_counter > 0)
                )
                
                if should_update:
                    # Gradient clipping
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.cfg.grad_clip
                    )
                    epoch_grad_norms.append(grad_norm.item())

                    # Optimizer step
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    
                    # Reset counter after update
                    grad_accum_counter = 0

        # Aggregate epoch metrics
        step_metrics["train/loss"] = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        step_metrics["train/grad_norm"] = sum(epoch_grad_norms) / len(epoch_grad_norms) if epoch_grad_norms else 0.0
        step_metrics["train/entropy"] = sum(epoch_entropies) / len(epoch_entropies) if epoch_entropies else 0.0

        if epoch_clip_fractions:
            step_metrics["train/clip_fraction"] = sum(epoch_clip_fractions) / len(epoch_clip_fractions)

        return step_metrics

    def train(self):
        """Main training loop."""
        print("\n" + "=" * 80)
        print(f"Starting GRPO training: {self.cfg.loss_type}")
        print(f"Results directory: {self.run_dir}")
        print("=" * 80 + "\n")

        set_seed(self.cfg.seed)

        # # Initial evaluation
        # print("Initial evaluation...")
        # val_metrics = self.evaluate()
        # print(f"Initial validation: {val_metrics}")

        # Training loop
        for step in range(1, self.cfg.n_grpo_steps + 1):
            print(f"\n--- GRPO Step {step}/{self.cfg.n_grpo_steps} ---")

            # Sync model to vLLM BEFORE generating rollouts
            # For on-policy training (epochs_per_rollout_batch == 1), sync every step before rollouts
            # For off-policy training, sync frequency is controlled by sync_every_steps
            # This ensures rollouts are generated using the latest model weights
            if step != 1 and step % self.cfg.sync_every_steps == 0:
                print(step, self.cfg.sync_every_steps)
                print("syncing model to vLLM")
                self.sync_model_to_vllm()
                print("model synced to vLLM")

            # Training step (generates rollouts and trains)
            train_metrics = self.train_step()

            # Log metrics
            if step % self.cfg.log_every_steps == 0:
                log_entry = {"step": step, **train_metrics}

                # Evaluation
                if step % self.cfg.eval_every_steps == 0:
                    print(f"  Running evaluation...")
                    val_metrics = self.evaluate()
                    log_entry.update({f"val/{k}": v for k, v in val_metrics.items()})
                    print(f"  Validation: {val_metrics}")

                # Save log
                self.training_logs.append(log_entry)
                with (self.run_dir / "training_log.jsonl").open('a') as f:
                    f.write(json.dumps(log_entry) + "\n")

                # Print summary
                print(f"  Train loss: {train_metrics.get('train/loss', 0.0):.4f}")
                print(f"  Train reward: {train_metrics.get('train/mean_reward', 0.0):.4f}")
                if 'val/reward' in log_entry:
                    print(f"  Val reward: {log_entry['val/reward']:.4f}")

            # Save checkpoint
            if step % self.cfg.save_every_steps == 0:
                checkpoint_dir = self.run_dir / f"checkpoint_step{step}"
                checkpoint_dir.mkdir(exist_ok=True)
                self.model.save_pretrained(checkpoint_dir)
                self.tokenizer.save_pretrained(checkpoint_dir)
                print(f"  Saved checkpoint to {checkpoint_dir}")

        print("\n" + "=" * 80)
        print("Training complete!")
        print("=" * 80)


app = typer.Typer(help="GRPO Training Script")


@app.command()
def main(
    model_name: str = typer.Option("Qwen/Qwen2.5-0.6B", help="Model name or path"),
    results_dir: Path = typer.Option(Path("results/grpo"), help="Results directory"),
    n_grpo_steps: int = typer.Option(200, help="Number of GRPO steps"),
    learning_rate: float = typer.Option(1e-5, help="Learning rate"),
    rollout_batch_size: int = typer.Option(256, help="Rollout batch size"),
    group_size: int = typer.Option(8, help="Group size for GRPO"),
    train_batch_size: int = typer.Option(256, help="Training batch size"),
    gradient_accumulation_steps: int = typer.Option(128, help="Gradient accumulation steps"),
    epochs_per_rollout_batch: int = typer.Option(1, help="Epochs per rollout batch"),
    loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"] = typer.Option(
        "reinforce_with_baseline", help="Loss type"
    ),
    use_std_normalization: bool = typer.Option(True, help="Use std normalization"),
    use_length_normalization: bool = typer.Option(True, help="Use length normalization"),
    cliprange: float = typer.Option(0.2, help="Clip range for GRPO-Clip"),
    prompt_type: Literal["r1_zero", "question_only"] = typer.Option(
        "r1_zero", help="Prompt type"
    ),
    seed: int = typer.Option(42, help="Random seed"),
    eval_every_steps: int = typer.Option(5, help="Evaluate every N steps"),
    old_log_probs_batch_size: int = typer.Option(8, help="Batch size for computing old log probs"),
):
    """GRPO Training Script."""
    # Create config
    config = GRPOConfig(
        model_name=model_name,
        results_dir=results_dir,
        n_grpo_steps=n_grpo_steps,
        learning_rate=learning_rate,
        rollout_batch_size=rollout_batch_size,
        group_size=group_size,
        train_batch_size=train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs_per_rollout_batch=epochs_per_rollout_batch,
        loss_type=loss_type,
        use_std_normalization=use_std_normalization,
        use_length_normalization=use_length_normalization,
        cliprange=cliprange,
        prompt_type=prompt_type,
        seed=seed,
        eval_every_steps=eval_every_steps,
        old_log_probs_batch_size=old_log_probs_batch_size,
    )

    # Create trainer and train
    trainer = GRPOTrainer(config)
    trainer.train()


# ============================================================================
# Experiment Runner Functions
# ============================================================================

def run_problem9_learning_rate_sweep():
    """Problem 9: Learning rate sweep."""
    print("\n" + "=" * 80)
    print("PROBLEM 9: Learning Rate Sweep")
    print("=" * 80 + "\n")

    learning_rates = [5e-6, 1e-5, 2e-5, 5e-5]

    for lr in learning_rates:
        print(f"\nTraining with learning_rate={lr}")
        config = GRPOConfig(
            learning_rate=lr,
            n_grpo_steps=200,
            loss_type="reinforce_with_baseline",
            use_std_normalization=True,
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


def run_problem10_baseline_ablation():
    """Problem 10: Effect of baselining."""
    print("\n" + "=" * 80)
    print("PROBLEM 10: Baseline Ablation")
    print("=" * 80 + "\n")

    loss_types = ["no_baseline", "reinforce_with_baseline"]

    for loss_type in loss_types:
        print(f"\nTraining with loss_type={loss_type}")
        config = GRPOConfig(
            loss_type=loss_type,
            n_grpo_steps=200,
            learning_rate=1e-5,  # Use best LR from problem 9
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


def run_problem12_length_normalization():
    """Problem 12: Effect of length normalization."""
    print("\n" + "=" * 80)
    print("PROBLEM 12: Length Normalization Ablation")
    print("=" * 80 + "\n")

    for use_length_norm in [True, False]:
        print(f"\nTraining with use_length_normalization={use_length_norm}")
        config = GRPOConfig(
            use_length_normalization=use_length_norm,
            n_grpo_steps=200,
            learning_rate=1e-5,
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


def run_problem13_std_normalization():
    """Problem 13: Effect of std normalization."""
    print("\n" + "=" * 80)
    print("PROBLEM 13: Std Normalization Ablation")
    print("=" * 80 + "\n")

    for use_std in [True, False]:
        print(f"\nTraining with use_std_normalization={use_std}")
        config = GRPOConfig(
            use_std_normalization=use_std,
            n_grpo_steps=200,
            learning_rate=1e-5,
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


def run_problem15_off_policy():
    """Problem 15: Off-policy hyperparameter sweep."""
    print("\n" + "=" * 80)
    print("PROBLEM 15: Off-Policy Training Sweep")
    print("=" * 80 + "\n")

    # Broad sweep: different epochs and batch sizes
    configs = [
        {"epochs": 1, "train_batch": 256},   # On-policy baseline
        {"epochs": 2, "train_batch": 512},   # Mild off-policy
        {"epochs": 4, "train_batch": 1024},  # More off-policy
        {"epochs": 8, "train_batch": 1024},  # Heavy off-policy
    ]

    for cfg in configs:
        epochs = cfg["epochs"]
        train_batch = cfg["train_batch"]
        grad_accum = train_batch // 2  # Keep microbatch size = 2

        print(f"\nTraining with epochs={epochs}, train_batch_size={train_batch}")
        config = GRPOConfig(
            loss_type="grpo_clip",
            epochs_per_rollout_batch=epochs,
            train_batch_size=train_batch,
            gradient_accumulation_steps=grad_accum,
            n_grpo_steps=200,
            learning_rate=1e-5,
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


def run_problem16_prompt_ablation():
    """Problem 16: Prompt ablation."""
    print("\n" + "=" * 80)
    print("PROBLEM 16: Prompt Ablation")
    print("=" * 80 + "\n")

    for prompt_type in ["r1_zero", "question_only"]:
        print(f"\nTraining with prompt_type={prompt_type}")
        config = GRPOConfig(
            prompt_type=prompt_type,
            n_grpo_steps=200,
            learning_rate=1e-5,
            eval_every_steps=5,
        )
        trainer = GRPOTrainer(config)
        trainer.train()


# Add commands to Typer app
@app.command()
def problem9():
    """Run Problem 9: Learning rate sweep."""
    run_problem9_learning_rate_sweep()


@app.command()
def problem10():
    """Run Problem 10: Baseline ablation."""
    run_problem10_baseline_ablation()


@app.command()
def problem12():
    """Run Problem 12: Length normalization ablation."""
    run_problem12_length_normalization()


@app.command()
def problem13():
    """Run Problem 13: Std normalization ablation."""
    run_problem13_std_normalization()


@app.command()
def problem15():
    """Run Problem 15: Off-policy hyperparameter sweep."""
    run_problem15_off_policy()


@app.command()
def problem16():
    """Run Problem 16: Prompt ablation."""
    run_problem16_prompt_ablation()


if __name__ == "__main__":
    app()
