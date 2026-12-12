"""Check the rival gradient and installed matrix against an independent autograd calculation."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import native
from .capture import edited_model, site_identity
from .fit import save_npz
from .rival import _leading_svd, project_factors, refresh_edit


class RivalUpdateTests(unittest.TestCase):
    def test_trial_matrix_across_row_blocks(self):
        from unittest.mock import patch
        from . import rival

        rng = np.random.default_rng(42)
        left, right = rng.normal(size=(257, 3)).astype("f4"), rng.normal(size=(3, 512)).astype("f4")
        direction = rng.normal(size=(257, 512))
        clean = direction.copy()
        base = .5 * (left.astype("f8") @ right.astype("f8"))
        expected = base + (.125 * np.linalg.norm(base) / np.linalg.norm(direction)) * direction
        with patch.object(rival, "_leading_svd", wraps=rival._leading_svd) as projection:
            project_factors(left, right, direction, base_dose=.5, fraction=.125, rank=3)
        np.testing.assert_array_equal(projection.call_args.args[0], expected)
        np.testing.assert_array_equal(direction, clean)

    def test_leading_triplets_match_direct_projection(self):
        rng = np.random.default_rng(864)
        for rows, cols in [(79, 32), (32, 79), (48, 48)]:
            trial = rng.normal(size=(rows, cols))
            u, s, vt = np.linalg.svd(trial, full_matrices=False)
            for rank in [1, 8, min(rows, cols)]:
                with self.subTest(shape=trial.shape, rank=rank):
                    left, singular, right = _leading_svd(trial, rank)
                    np.testing.assert_allclose(singular, s[:rank], rtol=1e-12)
                    np.testing.assert_allclose(left.T @ left, np.eye(rank), atol=1e-12)
                    np.testing.assert_allclose(right @ right.T, np.eye(rank), atol=1e-12)
                    expected = (u[:, :rank] * s[:rank]) @ vt[:rank]
                    np.testing.assert_allclose((left * singular) @ right, expected, atol=1e-12)

    def test_ambiguous_cutoff_preserves_direct_svd(self):
        rng = np.random.default_rng(865)
        u, _ = np.linalg.qr(rng.normal(size=(35, 18)))
        v, _ = np.linalg.qr(rng.normal(size=(18, 18)))
        for leading in [[3, 2, 2], [3, 1e-11, 0]]:
            trial = (u[:, :3] * leading) @ v[:, :3].T
            expected = np.linalg.svd(trial, full_matrices=False)
            left, singular, right = _leading_svd(trial, 2)
            np.testing.assert_array_equal(left, expected[0][:, :2])
            np.testing.assert_array_equal(singular, expected[1][:2])
            np.testing.assert_array_equal(right, expected[2][:2])

    def test_incomplete_gram_spectrum_uses_direct_svd(self):
        from unittest.mock import patch
        from scipy import linalg

        trial = np.linalg.qr(np.random.default_rng(87).normal(size=(10, 10)))[0]
        # A tied spectrum can yield fewer than the requested eigenpairs on
        # some LAPACK builds. Exercise that path on every platform.
        for rank, returned in [(1, 0), (1, 1), (3, 3)]:
            partial = np.ones(returned), np.eye(10, returned)
            with self.subTest(rank=rank, returned=returned), patch.object(
                linalg, "eigh", return_value=partial
            ) as solve:
                u, s, vt = _leading_svd(trial, rank)
                solve.assert_called_once()
                self.assertEqual(s.shape, (rank,))
                np.testing.assert_allclose(s, np.ones(rank), atol=1e-12)
                np.testing.assert_allclose(u.T @ u, np.eye(rank), atol=1e-12)
                np.testing.assert_allclose(trial @ vt.T, u * s, atol=1e-12)

    def test_full_rms_gradient_and_installation(self):
        torch.manual_seed(73)
        config = Qwen3Config(
            vocab_size=47,
            hidden_size=24,
            intermediate_size=40,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=6,
        )
        model = Qwen3ForCausalLM(config).eval()
        _, down, _, _, _, _ = native._sites(model)
        weight = down.weight
        original = weight.detach().clone()
        examples = [([3, 5], [7, 11, 13], [0, 2]), ([7, 2, 5], [9, 1, 3], [0, 1, 2])]
        left = torch.randn(24, 3).numpy().astype("f4") * 0.1
        right = torch.randn(3, 40).numpy().astype("f4") * 0.1
        binding = {"projection": site_identity(model)}
        with TemporaryDirectory() as folder:
            base, updated, zero = [
                Path(folder) / n for n in ("ordinary.npz", "updated.npz", "zero.npz")
            ]
            save_npz(
                base,
                left=left,
                right=right,
                binding=json.dumps(binding),
                metrics=json.dumps(
                    {
                        "requested_rank": 3,
                        "reader_objective": "ridge",
                        "target_margin": 2.0,
                        "programs": 2,
                        "positions": 5,
                    }
                ),
            )
            with edited_model(model, base), torch.enable_grad():
                down.weight.requires_grad_(True)
                losses = []
                for prefix, ref, pos in examples:
                    seq = torch.tensor([prefix + ref[:-1]])
                    logits = model(seq, use_cache=False).logits[
                        0, [len(prefix) - 1 + i for i in pos]
                    ]
                    labels = torch.tensor([ref[i] for i in pos])
                    rows = torch.arange(len(pos))
                    rivals = logits.detach().clone()
                    rivals[rows, labels] = -torch.inf
                    gaps = logits[rows, labels] - logits[rows, rivals.argmax(dim=1)]
                    losses.append(0.5 * (2.0 - gaps).clamp(min=0).square().mean())
                (grad,) = torch.autograd.grad(sum(losses), down.weight)
            # Independently project the autograd step in physical weight space.
            b = 0.5 * left.astype("f8") @ right.astype("f8")
            radius = np.linalg.norm(b)
            trial = (
                b - 0.125 * radius * grad.double().numpy() / grad.double().norm().item()
            )
            u, s, v = np.linalg.svd(trial, full_matrices=False)
            expected = (u[:, :3] * s[:3]) @ v[:3]
            expected *= min(1.0, radius / np.linalg.norm(expected))
            stats = refresh_edit(model, examples, base, updated, binding)
            self.assertEqual((stats["programs"], stats["marked_positions"]), (2, 5))
            with edited_model(model, updated):
                delta = (down.weight.detach() - original).numpy()
                np.testing.assert_allclose(delta, expected, rtol=2e-5, atol=1e-7)
            refresh_edit(model, examples, base, zero, binding, fraction=0)
            with edited_model(model, base):
                base_weight = down.weight.detach().clone()
            with edited_model(model, zero):
                self.assertTrue(torch.equal(down.weight, base_weight))
            self.assertIs(down.weight, weight)
            self.assertTrue(torch.equal(weight.detach(), original))
            # Deployment and the refresh pass must apply identical arithmetic.
            with self.assertRaisesRegex(ValueError, "precision binding"):
                refresh_edit(model, examples, base, updated, binding, sidecar=True)
            quantized = dict(binding, base_precision="nf4-group64-bf16-resident")
            with np.load(base, allow_pickle=False) as data:
                payload = {key: data[key] for key in ("left", "right", "metrics")}
            quantized_base = Path(folder) / "quantized-ordinary.npz"
            save_npz(quantized_base, **payload, binding=json.dumps(quantized))
            with self.assertRaisesRegex(ValueError, "precision binding"):
                refresh_edit(model, examples, quantized_base, updated, quantized, sidecar=False)
            metrics = refresh_edit(model, examples, quantized_base, updated, quantized)
            self.assertEqual(metrics["application"], "output-sidecar")
            with edited_model(model, updated):
                self.assertIs(down.weight, weight)
            self.assertTrue(torch.equal(weight, original))
            with self.assertRaises(ValueError):
                refresh_edit(
                    model, examples, base, updated, dict(binding, roster=["unrelated"])
                )
            previous = updated.read_bytes()
            with self.assertRaisesRegex(ValueError, "marked-position count"):
                refresh_edit(model, examples[:1], base, updated, binding)
            self.assertEqual(updated.read_bytes(), previous)
            source_hash = hashlib.sha256(base.read_bytes()).hexdigest()

            def replace_source_during_capture():
                base.write_bytes(b"new archive under construction")
                yield from examples

            snapshot = refresh_edit(model, replace_source_during_capture(), base, updated, binding)
            self.assertEqual(snapshot["initial_edit_sha256"], source_hash)

    def test_refresh_preserves_capture_identity_and_explicit_weights(self):
        from unittest.mock import patch
        from . import fit, rival

        torch.manual_seed(104)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=31, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=4)).eval()
        examples = [([1, 2], [4, 5, 6], [0, 2]), ([7, 3], [8, 1, 5], [1, 2])]
        cached = native.collect(model, examples)
        binding = {"projection": site_identity(model)}
        weights = np.array([1., 0., .25, .75])
        with TemporaryDirectory() as folder:
            cache, base, out = [Path(folder) / n for n in ("features.npz", "base.npz", "refresh.npz")]
            save_npz(cache, **{k: cached[k].numpy() for k in ("x", "d", "m", "example")},
                     binding=json.dumps(binding), token_roster_sha256=cached["token_roster_sha256"], weights=weights)
            with patch("sys.argv", ["dgme-fit", str(cache), str(base), "--rank", "2"]):
                fit.main()
            with edited_model(model, base):
                current = native.collect(model, examples, rms_tangent=True)
            x, d, m = (current[k].numpy() for k in ("x", "d", "m"))
            expected = d.T @ ((weights * np.maximum(2 - m, 0))[:, None] * x)
            with patch.object(rival, "project_factors", wraps=project_factors) as project:
                stats = refresh_edit(model, examples, base, out, binding)
                np.testing.assert_allclose(project.call_args.args[2], expected, atol=1e-12)
            self.assertEqual(stats["token_roster_sha256"], cached["token_roster_sha256"])
            self.assertEqual(stats["position_weighting"], "explicit")
            previous = out.read_bytes()
            # Same row and program counts, different prefix or target position.
            for changed in [([1, 3], [4, 5, 6], [0, 2]), ([1, 2], [4, 5, 6], [1, 2])]:
                with self.assertRaisesRegex(ValueError, "token sequences or selected positions"):
                    refresh_edit(model, [changed, examples[1]], base, out, binding)
                self.assertEqual(previous, out.read_bytes())

    def test_refresh_invariant_to_positive_gradient_rescaling(self):
        left = np.array([[.4], [.3]])
        right = np.array([[.7, -.8]])
        direction = np.array([[.6, .3], [-.3, .7]])

        def update(scale):
            u, c, dose = project_factors(left, right, scale * direction,
                                         base_dose=.5, fraction=.125, rank=1)
            return dose * (u @ c)

        expected = update(1.)
        self.assertGreater(np.linalg.norm(expected - .5 * left @ right), .01)
        for scale in (1e-200, 1e200):
            np.testing.assert_allclose(update(scale), expected, atol=1e-8)

    def test_invalid_rank_and_zero_direction(self):
        u, c = np.eye(4)[:, :2], np.eye(4)[:2, :]
        with self.assertRaises(ValueError):
            project_factors(
                u, c, np.zeros((4, 4)), base_dose=0.5, fraction=0.125, rank=1
            )
        unew, cnew, dose = project_factors(
            u, c, np.zeros((4, 4)), base_dose=0.5, fraction=0.125, rank=2
        )
        np.testing.assert_equal(unew, u)
        np.testing.assert_equal(cnew, c)
        self.assertEqual(dose, 0.5)


if __name__ == "__main__":
    unittest.main()
