"""Offline checks for Qwen LoRA gradients, padding, and the refitted head inputs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
from train_qwen_lora import BinaryQwen, collate, pooled_vectors
from refit_qwen_head import pool
from qwen_delta_kernel import triangular_chunk_gated_delta_rule


class QwenModelTests(unittest.TestCase):
    def test_pooling_excludes_padding_and_final_marker_before_concatenation(self):
        ids = torch.tensor([[9, 2, 3, 9], [4, 5, 6, 9]])
        mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
        hidden = torch.tensor([[[99., 99.], [1., 3.], [3., 5.], [10., 20.]],
                               [[2., 4.], [4., 6.], [6., 8.], [30., 40.]]])
        vectors = pooled_vectors(hidden, ids, mask, 9)
        torch.testing.assert_close(vectors["mean"], torch.tensor([[2., 4.], [4., 6.]]))
        torch.testing.assert_close(vectors["last"], torch.tensor([[10., 20.], [30., 40.]]))
        x = pool({k: v.numpy() for k, v in vectors.items()}, "last_mean")
        np.testing.assert_array_equal(x, [[10., 20., 2., 4.], [30., 40., 4., 6.]])
        self.assertEqual(pool({"last": np.zeros((2, 1024)), "mean": np.ones((2, 1024))},
                              "last_mean").shape, (2, 2048))

    def test_tiny_qwen_bce_updates_lora_and_head_but_not_base_weights(self):
        torch.manual_seed(42)
        config = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8,
            max_position_embeddings=64, pad_token_id=63, eos_token_id=63)
        config._attn_implementation = "sdpa"
        base = Qwen3_5TextModel(config)
        base.requires_grad_(False)
        backbone = get_peft_model(base, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,
            r=2, lora_alpha=4, target_modules="all-linear", bias="none", lora_dropout=0.))
        model = BinaryQwen(backbone)
        batch = collate([[2, 3, 63], [4, 5, 6, 63]], 63, [0, 1], device="cpu")
        self.assertEqual(batch["attention_mask"].sum(1).tolist(), [3, 4])
        self.assertTrue(batch["attention_mask"][:, -1].eq(1).all())
        logits, loss = model(**batch)
        self.assertEqual(tuple(logits.shape), (2,))
        torch.testing.assert_close(loss, torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.tensor([0., 1.])))
        loss.backward()
        self.assertGreater(float(model.classifier.weight.grad.abs().sum()), 0.)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if "lora_B" in n))
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters()
                            if "lora_" not in n and not n.startswith("classifier.")))

    def test_triangular_fallback_matches_official_outputs_and_gradients(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
        torch.manual_seed(7)
        data = [torch.randn(1, 9, 2, 4) for _ in range(3)]
        data += [-0.1 * torch.rand(1, 9, 2), torch.rand(1, 9, 2)]
        reference_inputs = [x.clone().requires_grad_() for x in data]
        actual_inputs = [x.clone().requires_grad_() for x in data]
        kwargs = {"chunk_size": 8, "output_final_state": True, "use_qk_l2norm_in_kernel": True}
        reference, reference_state = torch_chunk_gated_delta_rule(*reference_inputs, **kwargs)
        actual, actual_state = triangular_chunk_gated_delta_rule(*actual_inputs, **kwargs)
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-3)
        torch.testing.assert_close(actual_state, reference_state, atol=2e-5, rtol=1e-3)
        reference.square().mean().backward()
        actual.square().mean().backward()
        for a, b in zip(actual_inputs, reference_inputs):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=0.005)


if __name__ == "__main__":
    unittest.main()
