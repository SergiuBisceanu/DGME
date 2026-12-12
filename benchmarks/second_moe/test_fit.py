"""Small routed Qwen check for gates, tied merges, cached CE and per-step restart."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

import fit


def tiny(dtype=torch.float32):
    torch.manual_seed(48)
    cfg = Qwen3MoeConfig(vocab_size=96, hidden_size=32, intermediate_size=48, moe_intermediate_size=32,
                         num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         max_position_embeddings=128, attention_dropout=0., router_jitter_noise=0.)
    cfg._experts_implementation = "eager"
    return Qwen3MoeForCausalLM(cfg).to(dtype).eval().requires_grad_(False)


def rows():
    gen = torch.Generator().manual_seed(151)
    return [dict(id=str(j), ids=torch.randint(1,96,(8,),generator=gen).tolist(),
                 target_ids=torch.randint(1,96,(12,),generator=gen).tolist()+[2],
                 positions=list(range(13))) for j in range(8)]


class RoutedFits(unittest.TestCase):
    def test_derivative_and_cached_decoding(self):
        for dtype in (torch.float32,torch.bfloat16):
            model, row = tiny(dtype), rows()[0]
            c = fit.capture_row(model, row)
            source = model.model.layers[-1].mlp.experts.down_proj
            clean = source.detach().clone()
            fac = fit.torch.randn(32,3)*.035, fit.torch.randn(3,32)*.035
            ids = torch.tensor([row["ids"]+row["target_ids"][:-1]])
            with fit.use_edit(model, "dgme16", {fit.SITE:fac}):
                native = model(ids,use_cache=False).logits[0,len(row["ids"])-1:]
                correction = F.linear(F.linear(c["x"],fac[1]),fac[0])*.5
                readout = c["skip"]+(c["routed"].float()+correction).to(dtype)
                predicted = model.get_output_embeddings()(model.model.norm(readout))
                tol = 1e-6 if dtype==torch.float32 else .005
                torch.testing.assert_close(native,predicted,rtol=0.,atol=tol)
                prefill = model(ids[:,:-1],use_cache=True)
                cached = model(ids[:,-1:],past_key_values=prefill.past_key_values,use_cache=True).logits
                torch.testing.assert_close(native[-1],cached[0,-1],rtol=0.,atol=tol)
            self.assertTrue(torch.equal(source,clean))

    def test_all_methods_and_resume(self):
        model = tiny()
        original = {key:value.clone() for key,value in model.state_dict().items()}
        data, tok = rows(), SimpleNamespace(eos_token_id=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in fit.DOSES:
                directory = root/arm
                def interrupt():
                    path = directory/("optimizer/continuation.pt" if arm=="attention_lora16" else "continuation.pt")
                    if path.exists():
                        raise TimeoutError("test preemption")
                if arm!="dgme16":
                    with self.assertRaises(TimeoutError):
                        fit.get_edit(model,tok,data,arm,1,directory,interrupt)
                state = fit.get_edit(model,tok,data,arm,1,directory,lambda:None)
                loaded = fit.get_edit(model,tok,data,arm,1,directory,lambda:None)
                for key in state:
                    for current,resumed in zip(state[key],loaded[key],strict=True):
                        self.assertTrue(torch.equal(current,resumed))
                with fit.use_edit(model,arm,state):
                    self.assertFalse(all(torch.equal(v,original[k]) for k,v in model.state_dict().items()))
                self.assertTrue(all(torch.equal(v,original[k]) for k,v in model.state_dict().items()))
                if arm!="dgme16":
                    clean = fit.get_edit(model,tok,data,arm,1,root/(arm+"-fresh"),lambda:None)
                    for key in state:
                        for x,y in zip(clean[key],state[key],strict=True):
                            self.assertTrue(torch.equal(x,y))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
