"""CPU checks for last-prompt-token training, cached decoding and restart."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from loreft import (
    LoReFT,
    _at_training_position,
    evaluate_adapter,
    fit_adapter,
    prompt_intervention,
)
from transformers import Qwen3Config, Qwen3ForCausalLM
from registration import registered
from replay import summarize


@contextmanager
def fitting(model, checkpointing):
    model.requires_grad_(False)
    model.train()
    if checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()
        model.eval()


def fixture():
    torch.manual_seed(29)
    torch.set_num_threads(1)
    model = (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=53,
                hidden_size=24,
                intermediate_size=40,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=6,
                max_position_embeddings=128,
                attention_dropout=0,
                attn_implementation="eager",
            )
        )
        .eval()
        .requires_grad_(False)
    )
    adapter = LoReFT(24, 4, 188)
    adapter.layer_index = 2
    return model, adapter


class InterventionTests(unittest.TestCase):
    def test_paired_resampling_requires_registered_problem_order_and_difficulty(self):
        evidence = registered("outcomes.json")
        for field in ("problems", "difficulties", "training_draws"):
            altered = dict(evidence)
            altered[field] = evidence[field][1:] + evidence[field][:1]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "order"):
                summarize(evidence["pass_indicators"], altered)

    def test_formula_and_later_answer_gradient(self):
        model, adapter = fixture()
        h = torch.randn(4, 24)
        q = adapter.orthonormalize(adapter.raw_basis)
        torch.testing.assert_close(q.T @ q, torch.eye(4))
        expected = torch.stack(
            [x + q @ (adapter.weight @ x + adapter.bias - q.T @ x) for x in h]
        )
        torch.testing.assert_close(adapter(h), expected)
        # A loss on the third answer token excludes the direct effect on the first token.
        with _at_training_position(model, adapter, 2):
            out = model(torch.tensor([[1, 2, 3, 4, 5]]), use_cache=False)
            out.logits[0, -1, 13].backward()
        for parameter in adapter.parameters():
            self.assertTrue(
                parameter.grad is not None and parameter.grad.norm().item() > 0
            )

    @torch.no_grad()
    def test_cached_matches_all_prefixes(self):
        model, adapter = fixture()
        for prompt in [[11], [11, 22, 33]]:
            with self.subTest(prompt=prompt):
                sequence = torch.tensor([prompt])
                cache = None
                cached_ids = sequence
                with prompt_intervention(model, adapter, len(prompt)):
                    cached_scores = []
                    for _ in range(4):
                        out = model(cached_ids, past_key_values=cache, use_cache=True)
                        cached_scores.append(out.logits[0, -1].clone())
                        cached_ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                        cache = out.past_key_values
                with _at_training_position(model, adapter, len(prompt) - 1):
                    for step in range(4):
                        scores = model(sequence, use_cache=False).logits[0, -1]
                        torch.testing.assert_close(
                            scores, cached_scores[step], atol=1e-6, rtol=2e-5
                        )
                        sequence = torch.cat(
                            [sequence, scores.argmax().reshape(1, 1)], dim=1
                        )

    def test_resume_matches_uninterrupted_and_preserves_parent(self):
        model, _ = fixture()
        rows = [
            {"id": str(i), "ids": [1, 2, i + 3], "target_ids": [10 - i, 9, 3]}
            for i in range(4)
        ]
        args = {
            "rank": 4,
            "rate": 0.001,
            "batch_size": 2,
            "epochs": 2,
            "layer_index": 2,
        }
        clean_parent = [p.clone() for p in model.parameters()]
        with TemporaryDirectory() as name:
            path = Path(name)
            a, rec = fit_adapter(
                model, rows, path / "clean", {}, lambda: None, fitting, **args
            )
            self.assertEqual(rec["steps"], 4)
            self.assertEqual(rec["trainable_parameters"], 2 * 24 * 4 + 4)

            def stop_after_step():
                if (path / "split/continuation.pt").exists():
                    raise TimeoutError("interrupted")

            with self.assertRaises(TimeoutError):
                fit_adapter(
                    model, rows, path / "split", {}, stop_after_step, fitting, **args
                )
            b, other = fit_adapter(
                model, rows, path / "split", {}, lambda: None, fitting, **args
            )
            self.assertEqual(rec["training_losses"], other["training_losses"])
            for p1, p2 in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p1, p2, atol=0, rtol=0)
            self.assertEqual(
                evaluate_adapter(model, a, rows, lambda: None),
                evaluate_adapter(model, b, rows, lambda: None),
            )
            _reused, receipt = fit_adapter(
                model, rows, path / "split", {}, self.fail, fitting, **args
            )
            self.assertEqual(receipt, other)
            self.assertTrue(0 < receipt["ortho_max_error"] < 1e-5)
            with self.assertRaisesRegex(ValueError, "configuration"):
                fit_adapter(
                    model,
                    rows,
                    path / "split",
                    {"changed": True},
                    self.fail,
                    fitting,
                    **args,
                )
        for previous, current in zip(clean_parent, model.parameters()):
            torch.testing.assert_close(previous, current, atol=0, rtol=0)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
