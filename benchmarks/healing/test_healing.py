"""Small checks of the physical mask, normalization replay and all three D1 readers."""
from pathlib import Path
import json
import unittest

import torch

from fit import fit, shifted_logits
from pruning import mask_hash, removed_experts


class HealingTests(unittest.TestCase):
    def test_registered_mask(self):
        manifest = json.loads((Path(__file__).parent / "mask.json").read_bytes())
        layers = [dict(layer=i, removed_original_ids=removed_experts(i, 256)) for i in range(40)]
        self.assertEqual(layers, manifest["layers"])
        self.assertEqual(mask_hash(layers), "82a46396a88674a44afd20ea56c406fa4fd56ae7086be2c9ec2fdc04329b358b")

    def test_denominator_and_objectives(self):
        torch.manual_seed(23)
        n, h, v = 12, 9, 15
        head, raw, writer = torch.randn(v, h), torch.randn(n, h), torch.randn(h)
        a = torch.randn(n, 4)
        scale = (0.01 + raw.square().mean(-1)).sqrt()
        z = (raw @ head.T) / scale[:, None]
        d = head @ writer
        cross = ((raw / scale[:, None]) * writer).mean(-1)
        ss = writer.square().mean()
        u = a @ torch.tensor([.07, .15, -.08, .02])
        r = raw + (scale*u)[:, None]*writer
        teacher = (r @ head.T) / (.01 + r.square().mean(-1, keepdim=True)).sqrt()
        torch.testing.assert_close(shifted_logits(z, d, u, cross, ss), teacher)
        for arm in ("dgme", "distill", "joint"):
            w, metrics = fit(a, z, teacher, z, d, cross, ss, z[:, 0]-z[:, 1],
                             torch.sign(torch.arange(n)-5.5), arm)
            self.assertTrue(torch.isfinite(w).all())
            self.assertEqual(w.shape, (4,))
            if arm != "dgme":
                self.assertLess(metrics["final"], metrics["initial"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
