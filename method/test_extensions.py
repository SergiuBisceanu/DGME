"""Known-answer checks for the binary dose, protected reader, NF4 and output correction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import binary, native
from .capture import edited_model, site_identity
from .fit import fit_token_edit, save_npz
from .protected import anchor_covariance, protected_reader
from .quantized import LEVELS, output_sidecar, pack_groups, unpack_groups


class ProtectedTests(unittest.TestCase):
    def test_protected_reader_invariant_to_input_units(self):
        for units in (1e-8, 1., 1e8):
            x = np.array([[units]])
            left, ordinary, metrics = fit_token_edit(x, [[1.]], [0.], [0])
            reader, result = protected_reader(x, [[1.]], [0.], [0], left, ordinary,
                                              metrics["physical_ridge"], x, [0])
            self.assertEqual(result["selected_strength"], 1.)
            self.assertAlmostEqual(reader.item() * units, 2 / 1.06, places=6)
            self.assertLess(result["gap_bound"], 3e-8)

    def test_selected_gain_and_energy(self):
        rng = np.random.default_rng(42)
        x, d = rng.normal(size=(30, 7)), rng.normal(size=(30, 9))
        groups, margins = np.repeat([2, 4, 17], 10), rng.normal(size=30)
        left, ordinary, metrics = fit_token_edit(x, d, margins, groups, 3)
        anchors = np.column_stack([np.ones(8), np.zeros((8, 6))])
        reader, result = protected_reader(x, d, margins, groups, left, ordinary,
                                         metrics["physical_ridge"], anchors, [9] * 8)
        def gain(r):
            shifts = .5 * np.sum((d @ left) * (x @ r.T), axis=1)
            return (np.maximum(2 - margins, 0.)**2 - np.maximum(2 - margins - shifts, 0.)**2).sum()
        self.assertGreater(result["selected_strength"], 0)
        self.assertGreaterEqual(gain(reader) / gain(ordinary), .95)
        self.assertLess(result["selected_energy"], result["ordinary_energy"])
        self.assertAlmostEqual(result["selected_energy"], 7 * np.linalg.norm(left @ reader[:, 0])**2, places=5)
        for trial in result["trials"][:-1]:
            self.assertLess(trial["retained_gain_fraction"], .95)
        np.testing.assert_array_equal(anchor_covariance(np.eye(2)[[0, 0, 1]], [3, 3, 9]), np.eye(2))
        with self.assertRaises(ValueError):
            protected_reader(x, d, margins, groups, left, ordinary + 2, metrics["physical_ridge"], anchors, [9]*8)


class NativeExtensionTests(unittest.TestCase):
    def test_nf4_codes_and_storage(self):
        levels = torch.tensor(LEVELS)
        source = levels.repeat(3, 4)
        source[1] *= 7.5
        source[2].zero_()
        codes, scale = pack_groups(source.bfloat16())
        self.assertEqual((codes.numel(), scale.numel()), (96, 3))
        self.assertEqual(codes[0, 0].item(), 1)
        self.assertEqual(codes[0, 7].item(), 239)
        self.assertTrue(torch.equal(codes[2], torch.full((32,), 119, dtype=torch.uint8)))
        norm = source.bfloat16().float() / torch.where(scale > 0, scale, 1.)[:, None]
        expected = levels[(norm[..., None] - levels).abs().argmin(-1)] * scale[:, None]
        self.assertTrue(torch.equal(unpack_groups(codes, scale), expected.bfloat16()))

    def test_binary_default_and_quantized_sidecar(self):
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=30, hidden_size=24,
            intermediate_size=40, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, head_dim=6)).eval()
        _, site, _, _, _, _ = native._sites(model)
        binding = json.dumps({"projection": site_identity(model)})
        x = torch.linspace(-1, 1, 40).reshape(1, 40)
        weight = site.weight
        orig = site(x).detach()
        with TemporaryDirectory() as work:
            folder = Path(work)
            features, edit = folder / "binary-features.npz", folder / "edit.npz"
            save_npz(features, features=x.numpy(), margins=np.array([-1.]), labels=np.array([1]),
                     contrast=np.linspace(0.1, 0.9, 24), binding=binding)
            with patch("sys.argv", ["dgme-binary", str(features), str(edit),"--target","2","--multiplier","0.1"]):
                binary.main()
            with np.load(edit) as state:
                self.assertEqual(state["deployment_dose"].item(), 1.)
                left, right = torch.from_numpy(state["left"]), torch.from_numpy(state["right"])
                old = folder / "old-binary.npz"
                save_npz(old, **{k:state[k] for k in state.files if k != "deployment_dose"})
            for artifact in (old, edit):
                with edited_model(model, artifact):
                    expected = weight.float() + left.float() @ right.float()
                    self.assertTrue(torch.equal(site.weight, expected))
                self.assertIs(site.weight, weight)
            stored = folder / "qdgme.npz"
            save_npz(stored, left=left.float().numpy(), right=right.float().numpy(), binding=binding)
            with output_sidecar(model, stored):
                self.assertIs(site.weight, weight)
                expected = orig + ((x @ (.5 * right.float()).T) @ left.float().T)
                torch.testing.assert_close(site(x), expected)
            self.assertTrue(torch.equal(site(x), orig))
            with self.assertRaisesRegex(ValueError, "FP32 range"):
                with output_sidecar(model, stored, dose=1e39):
                    self.fail("overflowing factors should be rejected before deployment")
            self.assertTrue(torch.equal(site(x), orig))


if __name__ == "__main__":
    unittest.main()
