import math
import torch
import torch.nn as nn
import numpy as np
import numpy.typing as npt
import os
from typing import BinaryIO, IO

from typing import Optional, List, Tuple, Iterable
from einops import einsum, rearrange
from jaxtyping import Float, Int
from torch import Tensor


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype))
        else:
            self.register_parameter('bias', None)
        
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)
        
        if bias:
            nn.init.trunc_normal_(self.bias, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # weight 存储为 (out_features, in_features)，需要转置后与 x 相乘
        output = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            output = output + self.bias
        return output


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        
        # embedding 权重必须是浮点类型才能计算梯度
        if dtype is None:
            weight_dtype = torch.float32
        else:
            test_tensor = torch.tensor(0.0, dtype=dtype)
            if torch.is_floating_point(test_tensor):
                weight_dtype = dtype
            else:
                weight_dtype = torch.float32
        
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=weight_dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        # 转为 float32 避免溢出
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        normalized = x / rms
        result = normalized * self.gain
        return result.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, bias=False, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, bias=False, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1_x = self.w1(x)
        w3_x = self.w3(x)
        # SiLU 激活：x * sigmoid(x)
        silu_w1_x = w1_x * torch.sigmoid(w1_x)
        # 门控机制：SiLU(w1*x) ⊙ w3*x
        gated = silu_w1_x * w3_x
        output = self.w2(gated)
        return output

class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        
        # 预计算所有位置和频率的 cos/sin 值
        freqs = torch.arange(0, d_k // 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (theta ** (freqs / (d_k // 2)))
        positions = torch.arange(0, max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]
        cos_vals = torch.cos(angles)
        sin_vals = torch.sin(angles)
        
        self.register_buffer('cos_vals', cos_vals, persistent=False)
        self.register_buffer('sin_vals', sin_vals, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 将 d_k 维分成 d_k//2 对
        x_reshaped = x.reshape(*x.shape[:-1], self.d_k // 2, 2)
        x1, x2 = x_reshaped[..., 0], x_reshaped[..., 1]
        
        pos_flat = token_positions.flatten().long()
        cos = self.cos_vals[pos_flat]
        sin = self.sin_vals[pos_flat]
        
        cos = cos.reshape(*token_positions.shape, self.d_k // 2)
        sin = sin.reshape(*token_positions.shape, self.d_k // 2)
        
        # 旋转操作：[x1', x2'] = [cos*x1 - sin*x2, sin*x1 + cos*x2]
        x1_rot = cos * x1 - sin * x2
        x2_rot = sin * x1 + cos * x2
        x_rot = torch.stack([x1_rot, x2_rot], dim=-1)
        
        return x_rot.reshape(*x.shape)

def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # 减去最大值提高数值稳定性
    x_max = torch.max(x, dim=dim, keepdim=True)[0]
    is_finite = torch.isfinite(x_max)
    x_shifted = torch.where(is_finite, x - x_max, torch.zeros_like(x))
    exp_x = torch.exp(x_shifted)
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    # 处理全为 -inf 的情况，返回均匀分布
    dim_size = x.shape[dim]
    uniform_dist = torch.ones_like(exp_x) / dim_size
    return torch.where(sum_exp > 0, exp_x / sum_exp, uniform_dist)

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    d_k = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        # mask: True 表示可以 attend，False 表示不能 attend
        # 将 False 位置设为 -inf，softmax 后变为 0
        mask_tensor = mask.float()
        mask_tensor = torch.where(mask, torch.zeros_like(mask_tensor), torch.full_like(mask_tensor, float('-inf')))
        scores = scores + mask_tensor
    
    attn_weights = softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, value)
    return output

class CasualMultiheadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.use_rope = use_rope
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        
        self.w_q = Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.w_k = Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.w_v = Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        self.w_o = Linear(d_model, d_model, bias=False, device=device, dtype=dtype)
        
        if use_rope:
            if theta is None or max_seq_len is None:
                raise ValueError("theta and max_seq_len must be provided when use_rope=True")
            self.rope = RoPE(theta, self.d_k, max_seq_len, device=device)
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
        batch_dims = x.shape[:-2]
        seq_len = x.shape[-2]
        
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        # 将 d_model 维度拆分成 num_heads 个头
        Q = Q.reshape(*batch_dims, seq_len, self.num_heads, self.d_k)
        K = K.reshape(*batch_dims, seq_len, self.num_heads, self.d_k)
        V = V.reshape(*batch_dims, seq_len, self.num_heads, self.d_v)
        
        if self.use_rope:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device).expand(*batch_dims, seq_len)
            
            # 对每个头分别应用 RoPE
            Q_list = []
            K_list = []
            for head_idx in range(self.num_heads):
                Q_head = Q[..., head_idx, :]
                K_head = K[..., head_idx, :]
                Q_head_rope = self.rope(Q_head, token_positions)
                K_head_rope = self.rope(K_head, token_positions)
                Q_list.append(Q_head_rope)
                K_list.append(K_head_rope)
            Q = torch.stack(Q_list, dim=-2)
            K = torch.stack(K_list, dim=-2)
        
        # 调整维度顺序：(..., seq_len, num_heads, d_k) -> (..., num_heads, seq_len, d_k)
        Q = Q.transpose(-3, -2)
        K = K.transpose(-3, -2)
        V = V.transpose(-3, -2)
        
        # 因果掩码：位置 i 只能看到位置 j <= i
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        
        batch_size = 1
        for dim in batch_dims:
            batch_size *= dim
        
        Q_flat = Q.reshape(batch_size * self.num_heads, seq_len, self.d_k)
        K_flat = K.reshape(batch_size * self.num_heads, seq_len, self.d_k)
        V_flat = V.reshape(batch_size * self.num_heads, seq_len, self.d_v)
        
        attn_output = scaled_dot_product_attention(Q_flat, K_flat, V_flat, mask=causal_mask)
        attn_output = attn_output.reshape(*batch_dims, self.num_heads, seq_len, self.d_v)
        attn_output = attn_output.transpose(-3, -2)
        attn_output = attn_output.reshape(*batch_dims, seq_len, self.d_model)
        output = self.w_o(attn_output)
        
        return output

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = CasualMultiheadSelfAttention(
            d_model, num_heads, device=device, dtype=dtype,
            use_rope=use_rope, theta=theta, max_seq_len=max_seq_len
        )
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm 结构：先归一化再计算，最后残差连接
        x_norm = self.norm1(x)
        attn_out = self.attn(x_norm)
        x = x + attn_out
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out
        return x

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.use_rope = use_rope
        
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model, num_heads, d_ff, device=device, dtype=dtype,
                use_rope=use_rope, theta=theta, max_seq_len=context_length
            )
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, bias=False, device=device, dtype=dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits
    
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        eos_token_id: int = 256,
    ) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device
        batch_size = prompt.shape[0]
        generated = prompt.clone()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                current_seq = generated
                if current_seq.shape[1] > self.context_length:
                    current_seq = current_seq[:, -self.context_length:]
                
                logits = self.forward(current_seq)
                next_token_logits = logits[:, -1, :]
                
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                probs = softmax(next_token_logits, dim=-1)
                
                if top_p < 1.0:
                    # Top-p (nucleus) sampling：只从累积概率 <= top_p 的 token 中采样
                    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
                    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumsum_probs <= top_p
                    mask[:, 0] = True  # 至少保留概率最大的 token
                    
                    filtered_probs = torch.zeros_like(probs)
                    for b in range(batch_size):
                        keep_indices = sorted_indices[b][mask[b]]
                        filtered_probs[b][keep_indices] = probs[b][keep_indices]
                        filtered_probs[b] = filtered_probs[b] / filtered_probs[b].sum()
                    
                    probs = filtered_probs
                
                next_token = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_token], dim=1)
                
                if (next_token == eos_token_id).all():
                    break
        
        return generated

class LSTMCell(nn.Module):
    def __init__(
        self,
        d_model: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.gate_linear = Linear(2 * d_model, 4 * d_model, bias=True, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        
        if state is None:
            h_prev = torch.zeros(batch_size, self.d_model, device=x.device, dtype=x.dtype)
            c_prev = torch.zeros(batch_size, self.d_model, device=x.device, dtype=x.dtype)
        else:
            h_prev, c_prev = state
        
        combined = torch.cat([x, h_prev], dim=-1)
        gates = self.gate_linear(combined)
        # 将输出分成 4 个门：遗忘门、输入门、输出门、候选值
        f_t, i_t, o_t, g_t = torch.chunk(gates, 4, dim=-1)
        
        f_t = torch.sigmoid(f_t)  # 遗忘门
        i_t = torch.sigmoid(i_t)  # 输入门
        o_t = torch.sigmoid(o_t)  # 输出门
        g_t = torch.tanh(g_t)     # 候选值
        
        # 更新细胞状态和隐藏状态
        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        
        return h_t, c_t

class LSTM(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_layers: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.cells = nn.ModuleList([
            LSTMCell(d_model, device=device, dtype=dtype)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, _ = x.shape
        
        if state is None:
            h_states = [None] * self.num_layers
            c_states = [None] * self.num_layers
        else:
            h_states_all, c_states_all = state
            h_states = [h_states_all[layer] for layer in range(self.num_layers)]
            c_states = [c_states_all[layer] for layer in range(self.num_layers)]
        
        outputs = []
        
        for t in range(seq_len):
            x_t = x[:, t, :]
            
            for layer_idx in range(self.num_layers):
                cell = self.cells[layer_idx]
                if h_states[layer_idx] is None:
                    state_t = None
                else:
                    state_t = (h_states[layer_idx], c_states[layer_idx])
                h_t, c_t = cell(x_t, state_t)
                h_states[layer_idx] = h_t
                c_states[layer_idx] = c_t
                # 当前层的输出作为下一层的输入
                x_t = h_t
            
            outputs.append(x_t)
        
        output = torch.stack(outputs, dim=1)
        h_final = torch.stack(h_states, dim=0)
        c_final = torch.stack(c_states, dim=0)
        
        return output, (h_final, c_final)

class LSTMLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.lstm = LSTM(d_model, num_layers, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:
        x = self.embedding(input_ids)
        lstm_out, _ = self.lstm(x, state)
        logits = self.lm_head(lstm_out)
        return logits
    
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        eos_token_id: int = 256,
    ) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device
        batch_size = prompt.shape[0]
        generated = prompt.clone()
        
        x = self.embedding(generated)
        _, state = self.lstm(x, None)
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                last_token = generated[:, -1:]
                x_t = self.embedding(last_token)
                lstm_out, state = self.lstm(x_t, state)
                logits = self.lm_head(lstm_out)
                next_token_logits = logits[:, -1, :]
                
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                probs = softmax(next_token_logits, dim=-1)
                
                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
                    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumsum_probs <= top_p
                    mask[:, 0] = True
                    
                    filtered_probs = torch.zeros_like(probs)
                    for b in range(batch_size):
                        keep_indices = sorted_indices[b][mask[b]]
                        filtered_probs[b][keep_indices] = probs[b][keep_indices]
                        filtered_probs[b] = filtered_probs[b] / filtered_probs[b].sum()
                    
                    probs = filtered_probs
                
                next_token = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_token], dim=1)
                
                if (next_token == eos_token_id).all():
                    break
        
        return generated


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                state = self.state[p]
                
                step = state.get("step", 0)
                m = state.get("m", torch.zeros_like(p.data))
                v = state.get("v", torch.zeros_like(p.data))
                
                step += 1
                state["step"] = step
                state["m"] = m
                state["v"] = v
                
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                lr_t = lr * math.sqrt(bias_correction2) / bias_correction1
                
                denom = v.sqrt().add_(eps)
                p.data.addcdiv_(m, denom, value=-lr_t)
                
                if weight_decay != 0:
                    p.data.mul_(1.0 - lr * weight_decay)
        
        return loss


def silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    return in_features * torch.sigmoid(in_features)


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start_idx = len(dataset) - context_length - 1
    if max_start_idx < 0:
        raise ValueError(f"Dataset too short: need at least {context_length + 1} tokens, got {len(dataset)}")
    
    start_indices = np.random.randint(0, max_start_idx + 1, size=batch_size)
    
    inputs = []
    targets = []
    for start_idx in start_indices:
        input_seq = dataset[start_idx:start_idx + context_length]
        target_seq = dataset[start_idx + 1:start_idx + context_length + 1]
        inputs.append(input_seq)
        targets.append(target_seq)
    
    inputs_tensor = torch.tensor(np.array(inputs), dtype=torch.long, device=device)
    targets_tensor = torch.tensor(np.array(targets), dtype=torch.long, device=device)
    
    return inputs_tensor, targets_tensor


def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    # 减去最大值提高数值稳定性
    max_logits = torch.max(inputs, dim=-1, keepdim=True)[0]
    shifted_logits = inputs - max_logits
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    target_logits = inputs.gather(1, targets.unsqueeze(1)).squeeze(1)
    # -log(softmax(inputs)[targets]) = max - target + log(sum(exp(shifted)))
    losses = max_logits.squeeze(1) - target_logits + log_sum_exp
    return losses.mean()


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    # 收集所有参数的梯度
    gradients = []
    for param in parameters:
        if param.grad is not None:
            gradients.append(param.grad.data.flatten())
    
    if len(gradients) == 0:
        return
    
    all_grads = torch.cat(gradients)
    grad_norm = torch.norm(all_grads, p=2)
    
    # 如果梯度范数超过阈值，按比例缩放
    if grad_norm > max_l2_norm:
        clip_coef = max_l2_norm / (grad_norm + 1e-6)
        
        for param in parameters:
            if param.grad is not None:
                param.grad.data.mul_(clip_coef)
                
def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    # 线性 warmup 阶段
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    # 余弦退火阶段
    elif it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_learning_rate + cosine_factor * (max_learning_rate - min_learning_rate)
    # 保持最小学习率
    else:
        return min_learning_rate

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }, out) 
    
def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(src, map_location=next(model.parameters()).device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["iteration"]