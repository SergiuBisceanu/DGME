"""Check interruption, paired receipts, and the original greedy decoder on CPU."""
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

import run


class TinyTokenizer:
    eos_token_id = 40

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


class SimulatedGPU:
    def __init__(self):
        self.calls = 0
        self.limit = 5

    def prompt(self, task):
        return [1, 2]

    def fit_digest(self, method, draw):
        return "test-fit-" + method + str(draw)

    def status(self, phase, **details):
        pass

    def timing(self, observed, remaining_blocks):
        assert {k: len(v) for k, v in observed.items()} == {"parent": 1, **{a: 3 for a in run.METHODS}}

    def generate(self, method, draw, ids):
        if self.calls == self.limit:
            raise TimeoutError("simulated interruption")
        self.calls += 1
        return dict(token_ids=[3], steps=2, stop="eos", completion="3",
                    ttft_s=0.1, after_first_s=0.1, elapsed_s=0.2)


class WorkerTests(unittest.TestCase):
    def test_scorable_partial_resume_and_tamper(self):
        gpu = SimulatedGPU()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            tasks = [{"id": f"prob-{i}"} for i in range(2)]
            def execute():
                run.stage_blocks(path, "p", tasks, TinyTokenizer(), [40], 41,
                                 gpu, lambda: None, lambda: 200)
            with self.assertRaises(TimeoutError):
                execute()
            first = run.native.read(path / "blocks/000/draw-0.complete.json")
            self.assertEqual(len(first["members"]), 4)
            self.assertFalse((path / "blocks/000/complete.json").exists())
            gpu.limit = 20
            execute()
            self.assertEqual(gpu.calls, 20)
            completed = run.native.read(path / "complete.json")
            for block_no, checksum in completed["blocks"].items():
                block = path / "blocks" / block_no
                self.assertEqual(run.native.digest(block / "complete.json"), checksum)
                receipt = run.native.read(block / "complete.json")
                self.assertEqual(len(receipt["members"]), 10)
                for name, digest in receipt["members"].items():
                    self.assertEqual(run.native.digest(block / name), digest)
            execute()
            self.assertEqual(gpu.calls, 20)
            dest = path / "blocks/000/parent.json"
            corrupted = run.native.read(dest)
            corrupted["draw"] = 0
            run.native.save(dest, corrupted)
            with self.assertRaisesRegex(ValueError, "identity"):
                execute()

    def test_decoder_matches_full_prefix_argmax(self):
        torch.manual_seed(19)
        tok = TinyTokenizer()
        cfg = Qwen3MoeConfig(vocab_size=41, hidden_size=16, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                            intermediate_size=24, moe_intermediate_size=12,
                            num_experts=4, num_experts_per_tok=2, eos_token_id=40)
        model = Qwen3MoeForCausalLM(cfg).eval()
        prefix, expected = [1, 9, 3], []
        with torch.inference_mode():
            for _ in range(5):
                out = model(torch.tensor([prefix + expected]), use_cache=False)
                token = int(out.logits[0, -1].argmax())
                if token == tok.eos_token_id:
                    break
                expected.append(token)
            measured = run.native.generate(model, tok, {"ids": prefix}, 5, lambda: None)
        self.assertEqual(expected, measured["token_ids"])
        self.assertEqual(measured["stop"], "limit" if len(expected) == 5 else "eos")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
