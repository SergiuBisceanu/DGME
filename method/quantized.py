"""Group-64 NF4 reconstruction and the separate FP32 output correction used on Qwen 35B."""
from contextlib import contextmanager
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import native
from .capture import site_identity

# NF4 code indices increase with the represented value; the first code occupies the high nibble.
LEVELS = (-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
          -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
          .07958029955625534, .16093020141124725, .24611230194568634, .33791524171829224,
          .44070982933044434, .5626170039176941, .7229568362236023, 1.)
GROUP = 64
CHUNK = 4 * 1024**2


def pack_groups(groups):
    """Pack a float matrix with one group of 64 consecutive weights per row."""
    if groups.ndim != 2 or groups.shape[1] != GROUP or not groups.is_floating_point():
        raise ValueError("expected floating-point rows of 64 weights")
    rows = groups.detach().float()
    scales = rows.abs().amax(dim=1)
    if not torch.isfinite(scales).all():
        raise ValueError("nonfinite NF4 source")
    levels = rows.new_tensor(LEVELS)
    normalized = rows / torch.where(scales > 0, scales, 1.)[:, None]
    indices = torch.bucketize(normalized, (levels[:-1] + levels[1:]) / 2).byte()
    return (indices[:, ::2] << 4) | indices[:, 1::2], scales


def unpack_groups(codes, scales):
    """Decode high/low nibbles, multiply by FP32 scales, then round to BF16."""
    if (codes.dtype != torch.uint8 or codes.ndim != 2 or codes.shape[1] != GROUP // 2
            or scales.dtype != torch.float32 or scales.shape != (len(codes),)
            or codes.device != scales.device or not torch.isfinite(scales).all() or (scales < 0).any()):
        raise ValueError("invalid group-64 NF4 codes or scales")
    indices = torch.stack((codes >> 4, codes & 15), dim=-1).reshape(-1, GROUP)
    levels = scales.new_tensor(LEVELS)
    return (levels[indices.long()] * scales[:, None]).bfloat16()


def _qwen_weights(model):
    """Follow the registered text, vocabulary and fused-expert module selection."""
    if not hasattr(model.model, "language_model") or model.model.language_model.config.model_type != "qwen3_5_moe_text":
        raise ValueError("expected a Qwen3.5-family shared-expert language model in its multimodal wrapper")
    layers = model.model.language_model.layers
    expected_banks = {id(layer.mlp.experts) for layer in layers}
    found_banks = set()
    for name, module in model.named_modules():
        if module.__class__.__name__ == "Qwen3_5MoeExperts":
            found_banks.add(id(module))
            yield module.gate_up_proj
            yield module.down_proj
        elif (name in {"model.language_model.embed_tokens", "lm_head"}
              or (name.startswith("model.language_model.") and isinstance(module, torch.nn.Linear))):
            yield module.weight
    if not expected_banks or found_banks != expected_banks:
        raise ValueError("the loaded routed-expert banks differ from the study architecture")


def load_qwen_nf4(checkpoint, *, device="cpu"):
    """Build a fresh BF16-resident reference from local weights, in bounded chunks.

    The return value runs ordinary PyTorch operators. Packed codes and scales
    are transient; this function reconstructs the experiment's weight values,
    not the original multi-file archive or a four-bit inference kernel.
    """
    from transformers import AutoModelForImageTextToText
    model, issues = AutoModelForImageTextToText.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm", output_loading_info=True
    )
    if any(issues.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("the Qwen source checkpoint did not load exactly")
    model.requires_grad_(False).eval()
    seen = set()
    for weight in _qwen_weights(model):
        if id(weight) in seen:  # A tied vocabulary head must be reconstructed just once.
            continue
        seen.add(id(weight))
        if (weight.ndim not in (2, 3) or weight.shape[-1] % GROUP
                or weight.dtype != torch.bfloat16 or not weight.is_contiguous()):
            raise ValueError("NF4 tensor must have contiguous BF16 rows aligned to groups of 64")
        flat = weight.view(-1)
        for start in range(0, flat.numel(), CHUNK):
            groups = flat[start:start + CHUNK].reshape(-1, GROUP)
            groups.copy_(unpack_groups(*pack_groups(groups)))
    return model.to(device)


@contextmanager
def output_sidecar(model, edit, *, dose=None):
    """Apply the FP32 factors on each call to the reconstructed projection."""
    with np.load(edit, allow_pickle=False) as data:
        with _output_sidecar(model, data, dose=dose):
            yield model


@contextmanager
def _output_sidecar(model, data, *, dose):
    """Install factors from an already opened archive."""
    _, site, _, _, _, _ = native._sites(model)
    if json.loads(str(data["binding"].item())).get("projection") != site_identity(model):
        raise ValueError("sidecar does not match the reconstructed projection")
    if dose is None:
        dose = float(data["deployment_dose"].item()) if "deployment_dose" in data else 0.5
    writer, reader = (torch.from_numpy(data[key]).to(site.weight.device) for key in ("left", "right"))
    if (not math.isfinite(dose) or writer.ndim != 2 or writer.shape[0] != site.out_features
            or reader.shape != (writer.shape[1], site.in_features)
            or writer.dtype != torch.float32 or reader.dtype != torch.float32
            or not torch.isfinite(writer).all() or not torch.isfinite(reader).all()):
        raise ValueError("invalid FP32 sidecar dimensions, factors or dose")
    scaled = dose * reader
    if not torch.isfinite(scaled).all():
        raise ValueError("scaled sidecar exceeds FP32 range")

    def add_edit(module, args, base):
        with torch.autocast(base.device.type, enabled=False):
            return (base.float() + F.linear(F.linear(args[0].float(), scaled), writer)).to(base.dtype)

    with native._eval(model), site.register_forward_hook(add_edit):
        yield model
