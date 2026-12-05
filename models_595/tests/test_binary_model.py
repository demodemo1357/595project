"""Small offline checks for the single-logit BCE classification interface."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_bert import BertForBinaryClassification
from bert_data import collate
import torch
from transformers import BertConfig


class BinaryModelTests(unittest.TestCase):
    def test_one_logit_uses_binary_cross_entropy_and_updates_encoder(self):
        config = BertConfig(vocab_size=32, hidden_size=24, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, hidden_dropout_prob=0.,
            attention_probs_dropout_prob=0.)
        model = BertForBinaryClassification(config)
        batch = collate([[2, 8, 10, 3], [2, 11, 3]], labels=[0, 1], device="cpu")
        output = model(**batch)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            output.logits[:, 0], torch.tensor([0., 1.]))
        self.assertEqual(tuple(output.logits.shape), (2, 1))
        torch.testing.assert_close(output.loss, expected)
        output.loss.backward()
        gradient = model.bert.embeddings.word_embeddings.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_cpu_padding_excludes_padded_tokens_from_attention(self):
        batch = collate([[2, 7, 3], [2, 8, 9, 10, 3]], device="cpu")
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
        self.assertEqual(batch["attention_mask"].sum(1).tolist(), [3, 5])
        self.assertTrue(batch["input_ids"][0, 3:].eq(0).all())


if __name__ == "__main__":
    unittest.main()
