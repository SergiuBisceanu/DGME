"""CPU checks for the spectral fit, token alignment, and reversible weight merge."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import binary, selector
from .fit import fit_token_edit, save_npz


class SolverTests(unittest.TestCase):
    def test_ranks_and_optimality(self):
        rng = np.random.default_rng(608)
        n = 111
        x = rng.normal(size=(n, 19))
        d = rng.normal(size=(n, 23))
        m = rng.normal(size=n)
        ids = np.repeat(np.arange(3), [32, 58, 21])
        p = 1. / np.bincount(ids)[ids]
        gradient = d.T @ ((p * np.maximum(2.-m, 0.))[:, None] * x)
        u, _, _ = np.linalg.svd(gradient, full_matrices=False)
        expected_ridge = .03 * np.average((d @ u[:, 0])**2 * np.sum(x**2, axis=1), weights=p)
        previous = float('inf')
        for rank in (1, 3, 8, 16):
            left, right, stats = fit_token_edit(x, d, m, ids, rank)
            self.assertEqual(stats['numerical_rank'], rank)
            np.testing.assert_allclose(left @ left.T, u[:, :rank] @ u[:, :rank].T, atol=2e-7)
            self.assertAlmostEqual(stats['physical_ridge'], expected_ridge, places=10)
            residual = np.maximum(2. - m - np.sum((d @ left) * (x @ right.T), axis=1), 0.)
            measured = (np.dot(p, residual**2) + expected_ridge * np.sum(right.astype('f8')**2)) / 2
            self.assertAlmostEqual(measured, stats['objective'], places=7)
            self.assertLessEqual(measured, previous)
            previous = measured

    def test_low_rank_and_zero_loss(self):
        x = np.eye(4); d = np.ones((4, 5)); ids = np.arange(4)
        for margins, actual in [(np.ones(4), 1), (np.full(4, 3.), 0)]:
            left, right, metrics = fit_token_edit(x, d, margins, ids, 4)
            self.assertEqual(metrics['numerical_rank'], actual)
            self.assertEqual((left.shape[1], right.shape[0]), (actual, actual))
        with self.assertRaises(ValueError):
            fit_token_edit(x, d, np.ones(4), ids, 5)

    def test_tied_leading_writers_use_one_ridge_across_ranks(self):
        from unittest.mock import patch
        from scipy import linalg

        # A scaled orthogonal gradient has no preferred singular direction.
        # Here choosing different first writers changes the physical penalty.
        d = np.linalg.qr(np.random.default_rng(4).normal(size=(4, 4)))[0].T
        scale = np.arange(1., 5.)
        x = np.diag(scale)
        margins = 2. - 1. / scale
        fits = [fit_token_edit(x, d, margins, np.arange(4), r) for r in range(1, 5)]
        for u, _, stats in fits[1:]:
            np.testing.assert_array_equal(u[:, 0], fits[0][0][:, 0])
            self.assertAlmostEqual(stats["physical_ridge"], fits[0][2]["physical_ridge"])
        # Some LAPACK implementations return fewer eigenpairs for a cluster.
        with patch.object(linalg, "eigh", return_value=(np.empty(0), np.empty((4, 0)))):
            u, _, stats = fit_token_edit(x, d, margins, np.arange(4), 2)
            np.testing.assert_array_equal(u, fits[1][0])
            self.assertAlmostEqual(stats["physical_ridge"], fits[1][2]["physical_ridge"])

    def test_wide_inputs_use_output_gram(self):
        from unittest.mock import patch
        from scipy import linalg

        rng = np.random.default_rng(93)
        x = rng.normal(size=(70, 127))
        d = rng.normal(size=(70, 11))
        m = rng.normal(size=70)
        ids = np.arange(70)
        gradient = d.T @ (np.maximum(2.0-m, 0)[:,None] * x)
        reference, _, _ = np.linalg.svd(gradient, full_matrices=False)
        with patch.object(linalg, "eigh", wraps=linalg.eigh) as spectral:
            left, right, stats = fit_token_edit(x, d, m, ids, 8)
        self.assertEqual(spectral.call_args.args[0].shape, (11, 11))
        self.assertEqual(right.shape, (8, 127))
        self.assertEqual(stats["numerical_rank"], 8)
        np.testing.assert_allclose(left @ left.T, reference[:, :8] @ reference[:, :8].T, atol=2e-7)
        _, _, zero = fit_token_edit(x, d, np.full(70, 3.0), ids, 8, physical_ridge=.125)
        self.assertEqual((zero["physical_ridge"], zero["numerical_rank"]), (.125, 0))

    def test_resolved_weak_writers_match_direct_subspace(self):
        from .fit import _writer_basis

        rng = np.random.default_rng(42)
        writers = np.linalg.qr(rng.normal(size=(25, 3)))[0]
        readers = np.linalg.qr(rng.normal(size=(9, 3)))[0]
        gradient = (writers * [1.0, 1e-3, 5e-7]) @ readers.T
        basis, energy = _writer_basis(np.eye(9), gradient.T, np.ones(9), 3, "blas")
        self.assertEqual(basis.shape, writers.shape)
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(basis @ basis.T, writers @ writers.T, atol=1e-8)
        self.assertAlmostEqual(energy, 1.0)

    def test_binary(self):
        reader = binary.fit_reader([[1.]], [-1.], [1.], 2., 1.)
        writer = binary.write_direction([1., 1.], protected=[[1., 0.]])
        np.testing.assert_allclose(reader, [1.5]); np.testing.assert_allclose(writer, [0., 1.])

    def test_reader_units_preserve_the_calibrated_scalar_optimum(self):
        for units in (1e-8, 1., 1e8):
            left, right, stats = fit_token_edit([[units]], [[1.]], [0.], [0], 1)
            shift = float((left.astype(float) @ right.astype(float))[0, 0] * units)
            self.assertAlmostEqual(shift, 2 / 1.03, places=6)
            self.assertAlmostEqual(stats["objective"], 2 * .03 / 1.03, places=12)
            self.assertLess(stats["gap_bound"], 3e-8)

    def test_protection_uses_each_contrast_direction_regardless_of_magnitude(self):
        contrasts = np.eye(3)[:2]
        current = np.array([0., 1., 1.])
        for scale in (1e-200, 1., 1e200):
            writer = binary.write_direction(current, contrasts * [[1.], [scale]])
            np.testing.assert_allclose(contrasts @ writer, 0., atol=1e-12)
            self.assertAlmostEqual(float(current @ writer), 1.)
            np.testing.assert_allclose(binary.write_direction(current * scale) * scale, [0., .5, .5])
        np.testing.assert_allclose(binary.write_direction(current, np.zeros((2, 3))), [0., .5, .5])

    def test_sparse_margin_gradient_and_zero_weights(self):
        from .fit import _writer_basis

        rng = np.random.default_rng(59)
        x, d = rng.normal(size=(120, 35)), rng.normal(size=(120, 49))
        weights = np.zeros(120)
        weights[::5] = rng.uniform(0.1, 1, size=24)
        gradient = d.T @ (weights[:, None] * x)
        expected, s, _ = np.linalg.svd(gradient, full_matrices=False)
        u, energy = _writer_basis(x, d, weights, 8, "blas")
        np.testing.assert_allclose(u @ u.T, expected[:, :8] @ expected[:, :8].T, atol=1e-12)
        self.assertAlmostEqual(energy, sum(s[:8] ** 2) / sum(s ** 2))
        zero, energy = _writer_basis(x, d, weights * 0, 8, "blas")
        self.assertEqual((zero.shape, energy), ((49, 0), 0.0))
        with self.assertRaisesRegex(ValueError, "gradient_backend"):
            _writer_basis(x, d, weights * 0, 8, "unknown")

    def test_nearly_dependent_protected_contrast(self):
        basis = np.linalg.qr(np.random.default_rng(42).normal(size=(27, 4)))[0]
        prior = basis[:, :3].T
        contrast = prior[0] + prior[1] + 1e-8 * basis[:, 3]
        writer = binary.write_direction(contrast, prior)
        self.assertAlmostEqual(float(contrast @ writer), 1.0, places=7)
        np.testing.assert_allclose(prior @ writer, 0.0, atol=1e-7)
        with self.assertRaises((ValueError, ArithmeticError)):
            binary.write_direction(prior[0] + prior[1] + 1e-13 * basis[:, 3], prior)

    def test_lp_solution_and_norm_control(self):
        from .example import example_cache
        cache = example_cache()
        x, d, m, ids = (cache[k] for k in ('x', 'd', 'm', 'example'))
        common = dict(rank=8, physical_ridge=.25, position_weights=np.full(len(m), .125))
        u, ordinary, baseline = fit_token_edit(x,d,m,ids, **common)
        raw_u, raw, stats = fit_token_edit(x,d,m,ids, objective='lp', **common)
        norm_u, normed, scaled = fit_token_edit(x,d,m,ids, objective='lp_norm', **common)
        np.testing.assert_array_equal(raw_u, u)
        np.testing.assert_array_equal(norm_u, u)
        np.testing.assert_allclose(normed, raw * scaled['norm_scale'], rtol=2e-7, atol=1e-8)
        np.testing.assert_allclose(scaled['frobenius_norm'], baseline['frobenius_norm'], rtol=2e-7)
        cert = stats['raw_lp_certificate']
        self.assertLessEqual(np.abs(raw).sum(dtype='f8'), np.abs(ordinary).sum(dtype='f8') + 1e-5)
        self.assertLess(max(cert['max_reduced_cost_excess']), 1e-7)
        gain = np.sum((d @ u) * (x @ ordinary.T), axis=1)
        self.assertLessEqual(stats['objective'], .125 * np.maximum(2.-m-gain,0.).sum() + 1e-6)
        np.testing.assert_allclose(stats['objective'], cert['minimum_hinge'], atol=2e-6)
        for objective in ('lp','lp_norm'):
            a,b,zero = fit_token_edit(x,d,np.full(len(m),3.),ids, objective=objective, **common)
            self.assertEqual((a.shape[1],b.shape[0]),(0,0))
            self.assertEqual(zero['objective'],0.)
        with self.assertRaisesRegex(ValueError, 'total one'):
            fit_token_edit(x, d, m, ids, 8, position_weights=np.ones(len(m)))

    def test_binary_donor_plan_and_protected_fit(self):
        from .binary_selector import select_plan

        rng = np.random.default_rng(44)
        features = rng.normal(size=(96, 7))
        labels = np.tile([0, 1], 48)
        gaps = rng.normal(size=96)
        ids = [f"train-{i:02}" for i in range(80)]
        plan = select_plan(features @ features.T, labels[:80], labels[80:], gaps, ids)
        ordered = plan["ranked_ids"][:32]
        idx = [ids.index(k) for k in ordered]
        h = plan["by_budget"]["32"]
        u, c, _ = binary.fit_binary_edit(
            features[idx],
            gaps[idx],
            1 - 2 * labels[idx],
            [2.0, 1.0],
            target=h["target_margin"],
            multiplier=h["ridge"],
            protected=[[1.0, 0.0]],
        )
        np.testing.assert_allclose(np.array([2.0, 1.0]) @ u, [1.0])
        np.testing.assert_allclose(np.array([1.0, 0.0]) @ u, [0.0])
        self.assertEqual(len(set(ordered)), 32)
        self.assertEqual(c.shape, (1, 7))

    def test_binary_plan_rejects_reversed_labels_after_id_alignment(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        plan = {"ranked_ids": ["b", "a"], "ranked_signs": [1, -1],
                "by_budget": {"2": {"target_margin": 2., "ridge": .03}}}
        with TemporaryDirectory() as folder:
            cache, edit, policy = [Path(folder) / f for f in ("features.npz", "edit.npz", "plan.json")]
            policy.write_text(json.dumps(plan))
            argv = ["dgme-binary", str(cache), str(edit), "--plan", str(policy), "--budget", "2"]
            with patch("sys.argv", argv), redirect_stdout(StringIO()):
                inputs = dict(ids=["a", "b"], features=np.eye(2), margins=[0., 0.], contrast=[1., 0.])
                save_npz(cache, **inputs, labels=[-1, 1])
                binary.main()
                original = edit.read_bytes()
                save_npz(cache, **inputs, labels=[1, -1])
                with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                    binary.main()
                self.assertIn("answer labels", errors.getvalue())
                self.assertEqual(edit.read_bytes(), original)
                del plan["ranked_signs"]
                policy.write_text(json.dumps(plan))
                binary.main()  # Original plans carried only the IDs.

    def test_lp_prices_the_complete_feature_design(self):
        from scipy.optimize import linprog
        from .lp import linear_reader

        rng = np.random.default_rng(493)
        n, rank, width = 17, 3, 29
        x = rng.normal(size=(n, width))
        c = rng.normal(size=(n, rank))
        b = rng.normal(loc=1.5, size=n)
        weights = rng.uniform(0.5, 1.5, size=n)
        ordinary = np.full((rank, width), 0.015)
        reader, certificate = linear_reader(x, c, b, weights, ordinary)

        # Solve the two full LPs independently with every signed coefficient.
        design = (c[:, :, None] * x[:, None, :]).reshape(n, -1)
        size = rank * width
        rows = np.column_stack((-design, design, -np.eye(n)))
        mass = np.r_[np.ones(2 * size), np.zeros(n)]
        loss = np.r_[np.zeros(2 * size), weights]
        first = linprog(loss, A_ub=np.vstack((rows, mass)), b_ub=np.r_[-b, np.abs(ordinary).sum()])
        self.assertTrue(first.success)
        second = linprog(mass, A_ub=np.vstack((rows, loss)), b_ub=np.r_[-b, first.fun + 1e-7])
        self.assertTrue(second.success)
        self.assertAlmostEqual(first.fun, certificate["minimum_hinge"], places=7)
        self.assertAlmostEqual(second.fun, certificate["l1"], places=6)
        actual = weights @ np.maximum(b - design @ reader.ravel(), 0)
        self.assertAlmostEqual(actual, certificate["loss"], places=6)

    def test_cross_tokenizer_selector(self):
        # Donor has two single-character tokens per band; grafted tokens span pairs.
        sel = selector.transfer(
            "abcdefgh",
            list(range(8)),
            [(i, i + 1) for i in range(8)],
            [1.0, 0.0] * 4,
            [1, 2, 3, 4],
            [(0, 2), (2, 4), (4, 6), (6, 8)],
            9,
        )
        self.assertEqual(sel["donor_selected_positions"], [1, 3, 5, 7])
        self.assertEqual(sel["recipient_selected_positions_with_eos"], [0, 1, 2, 3, 4])


class NativeTests(unittest.TestCase):
    def test_selected_positions_and_roster(self):
        from . import capture

        class SimpleTokenizer:
            eos_token_id = 9

            def encode(self, text, *, add_special_tokens):
                return list(range(1, len(text) + 1))

        r = {"id": "a", "target": "abcdefg", "prompt": "q"}
        data = {"split": "train", "programs": [r]}
        mask = {
            "source_sha256": selector.digest(r["target"]),
            "recipient_target_ids_with_eos": [1, 2, 3, 4, 5, 6, 7, 9],
            "recipient_selected_positions_with_eos": [0, 1, 2, 3, 4, 5, 6, 7],
        }
        masks = {"schema": "dgme-four-band-positions-v1", "programs": {"a": mask}}
        draws = {"old": ["a"], "registered": {"source_ids": ["a"], "positions": {"a": [1, 3, 6, 7]}}}
        self.assertEqual(capture.training_roster({"draws": draws}, "old"), (["a"], None))
        for value in (8, None):
            entry = {"source_ids": ["a"], "positions": value}
            self.assertEqual(capture.training_roster({"draws": {"v": entry}}, "v"), (["a"], None))
        for value in ([1, 3, 7], "7", True, -1):
            entry = {"source_ids": ["a"], "positions": value}
            with self.assertRaisesRegex(ValueError, "registered positions"):
                capture.training_roster({"draws": {"v": entry}}, "v")
        ids, positions = capture.training_roster({"draws": draws}, "registered")
        implicit = list(
            capture.encoded_examples(data, masks, SimpleTokenizer(), ids, chat=False, content_positions=3)
        )
        explicit = list(
            capture.encoded_examples(
                data, masks, SimpleTokenizer(), ids, chat=False, registered_positions=positions
            )
        )
        self.assertEqual(implicit, explicit)
        self.assertEqual(implicit[0][-1], [1, 3, 6, 7])
        # A count-only protocol checks the registered donor mask. An explicitly
        # requested subsample can then use fewer of its positions.
        self.assertEqual(list(capture.encoded_examples(
            data, masks, SimpleTokenizer(), ids, chat=False, content_positions=3,
            registered_mask_count=8)), implicit)
        with self.assertRaisesRegex(ValueError, "registered position count"):
            list(capture.encoded_examples(data, masks, SimpleTokenizer(), ids, chat=False,
                                          registered_mask_count=7))
        with self.assertRaisesRegex(ValueError, "registered positions"):
            list(
                capture.encoded_examples(
                    data, masks, SimpleTokenizer(), ids, chat=False, registered_positions={"a": [1, 4]}
                )
            )

    def test_gpt_neox_capture_and_merge(self):
        import torch
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        from . import capture, native

        torch.manual_seed(55)
        model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=53, hidden_size=32, intermediate_size=40,
                                                 num_attention_heads=4, num_hidden_layers=1)).eval()
        rows = [([1, 2, i+3], [40-i, i+8], [0, 1]) for i in range(12)]
        prompts = [e[0] for e in rows]
        binary_rows = capture.binary_features(model, prompts, (4,7))
        with torch.no_grad():
            logits = model(torch.tensor(prompts)).logits[:,-1]
        np.testing.assert_allclose(binary_rows['margins'], (logits[:,4]-logits[:,7]).numpy(), atol=1e-6)
        cache = native.collect(model, rows)
        left, right, stats = fit_token_edit(*(cache[k].numpy() for k in ('x','d','m','example')), rank=8)
        self.assertEqual(stats['numerical_rank'], 8)
        weight = model.gpt_neox.layers[-1].mlp.dense_4h_to_h.weight
        original = weight.detach().clone()
        binding = dict(projection=capture.site_identity(model))
        with TemporaryDirectory() as temp:
            path = Path(temp)/'edit.npz'
            save_npz(path, left=left, right=right, binding=json.dumps(binding))
            with capture.edited_model(model, path):
                delta = (model.gpt_neox.layers[-1].mlp.dense_4h_to_h.weight.detach()-original).numpy()
                np.testing.assert_allclose(delta, .5*(left @ right), atol=1e-6)
            self.assertIs(model.gpt_neox.layers[-1].mlp.dense_4h_to_h.weight, weight)
            self.assertTrue(torch.equal(weight.detach(), original))
            with torch.no_grad():
                weight[0, 0] += 1.
            with self.assertRaisesRegex(ValueError, 'projection binding'):
                with capture.edited_model(model, path):
                    pass


if __name__ == '__main__':
    unittest.main()
