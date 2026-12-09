"""Equivalent triangular-solve implementation of the HF PyTorch DeltaNet fallback.

Derived from transformers 5.2.0 modeling_qwen3_5.py, Copyright 2025 The Qwen
Team and HuggingFace Inc., licensed under Apache-2.0. The original 63 sequential
row updates compute (I - L)^(-1) for a strictly lower triangular L. A batched
triangular solve computes the same operator with fewer launches on Windows.
The license is included in ../licenses/transformers-APACHE-2.0.txt.
"""
import torch
from torch.nn import functional as F


def triangular_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64,
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g)]
    batch, heads, length, key_dim = key.shape
    value_dim = value.shape[-1]
    padding = (chunk_size - length % chunk_size) % chunk_size
    query, key, value = [F.pad(x, (0, 0, 0, padding)) for x in (query, key, value)]
    beta, g = [F.pad(x, (0, padding)) for x in (beta, g)]
    query = query * key_dim ** -0.5
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(batch, heads, -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(batch, heads, -1, chunk_size).cumsum(-1)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    lower = -((k_beta @ key.transpose(-1, -2)) * decay).masked_fill(mask, 0)
    identity = torch.eye(chunk_size, device=query.device, dtype=lower.dtype)
    operator = torch.linalg.solve_triangular(identity - lower, identity.expand_as(lower),
                                              upper=False, unitriangular=True)
    value = operator @ v_beta
    cumulative_key = operator @ (k_beta * g.exp().unsqueeze(-1))
    state = (torch.zeros(batch, heads, key_dim, value_dim, device=value.device, dtype=value.dtype)
             if initial_state is None else initial_state.to(value))
    causal_mask = torch.triu(mask, diagonal=1)
    outputs = []
    for i in range((length + padding) // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        scores = (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]).masked_fill(causal_mask, 0)
        corrected_value = v_i - cumulative_key[:, :, i] @ state
        outputs.append((q_i * g[:, :, i, :, None].exp()) @ state + scores @ corrected_value)
        state = (state * g[:, :, i, -1, None, None].exp()
                 + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ corrected_value)
    output = torch.stack(outputs, dim=2).reshape(batch, heads, -1, value_dim)[:, :, :length]
    return output.transpose(1, 2).contiguous().to(initial_dtype), state if output_final_state else None


def install(backbone):
    changed = 0
    for module in backbone.modules():
        if module.__class__.__name__ == "Qwen3_5GatedDeltaNet":
            module.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
            changed += 1
    assert changed == 18
    return changed


def verify():
    """Compare outputs and all input gradients with the official reference."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    torch.manual_seed(314)
    reports = []
    for length, heads, dim, amp in [(97, 2, 8, False), (128, 4, 32, False), (512, 16, 128, True)]:
        dtype = torch.bfloat16 if amp else torch.float32
        data = [torch.randn(1, length, heads, dim, device="cuda", dtype=dtype) for _ in range(3)]
        data += [-0.1 * torch.rand(1, length, heads, device="cuda"),
                 torch.rand(1, length, heads, device="cuda", dtype=dtype)]
        reference_inputs = [x.detach().clone().requires_grad_(True) for x in data]
        fast_inputs = [x.detach().clone().requires_grad_(True) for x in data]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            reference, reference_state = torch_chunk_gated_delta_rule(*reference_inputs, output_final_state=True, use_qk_l2norm_in_kernel=True)
            actual, actual_state = triangular_chunk_gated_delta_rule(*fast_inputs, output_final_state=True, use_qk_l2norm_in_kernel=True)
        atol, rtol = (0.02, 0.025) if amp else (2e-5, 1e-3)
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual_state, reference_state, atol=atol, rtol=rtol)
        weight = torch.randn_like(reference)
        (reference.float() * weight).mean().backward()
        (actual.float() * weight).mean().backward()
        differences, relative_errors = [], []
        for a, b in zip(fast_inputs, reference_inputs):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-4 if amp else 2e-7, rtol=0.08 if amp else 0.005)
            differences.append(float((a.grad - b.grad).abs().max()))
            relative_error = float(torch.linalg.vector_norm((a.grad - b.grad).float())
                                   / torch.linalg.vector_norm(b.grad.float()).clamp_min(1e-12))
            assert relative_error < (0.02 if amp else 1e-4), relative_error
            relative_errors.append(relative_error)
        reports.append({"length": length, "heads": heads, "head_dim": dim, "bfloat16_autocast": amp,
                        "max_output_difference": float((actual - reference).abs().max()),
                        "max_gradient_differences": differences,
                        "relative_gradient_errors": relative_errors})
    return {"passed": True, "checks": reports}
