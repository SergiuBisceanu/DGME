"""Physical routed-expert deletion for the fixed mask in Table D1."""
import hashlib
import json

import torch
from torch import nn


def mask_hash(layers):
    blob = json.dumps(layers, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def removed_experts(layer, total):
    """Remove one original expert ID in every eight; each block uses its own fixed offset."""
    return [first + hashlib.sha256(f"dgme-prune-eighth-v1/{layer}/{first}".encode()).digest()[0] % 8
            for first in range(0, total, 8)]


def parameter_sizes(model):
    """Count unique model parameters and their resident weight bytes, excluding runtime buffers."""
    sizes = [(p.numel(), p.element_size()) for p in model.parameters()]
    return dict(parameters=sum(n for n, _ in sizes), weight_bytes=sum(n * size for n, size in sizes))


@torch.no_grad()
def compress(model):
    """In this worker's one loaded model, compact the router and both fused expert tensors layer by layer.

    Teacher rows must already have been cached. Source checkpoint files are read-only.
    The returned original expert IDs, recipe and pinned parent suffice to reconstruct the student.
    """
    text = model.model.language_model
    if text.config.model_type != "qwen3_5_moe_text" or model.training:
        raise ValueError("The fixed intervention requires an evaluation-mode Qwen3.5 MoE")
    total = text.config.num_experts
    remaining = total - total // 8
    top_k = text.config.num_experts_per_tok
    if total < 8 or total % 8 or not 1 <= top_k <= remaining:
        raise ValueError("Require groups of eight routed experts and enough survivors for native top-k")
    blocks = [layer.mlp for layer in text.layers]
    for block in blocks:
        gate, experts = block.gate, block.experts
        if (gate.num_experts != total or experts.num_experts != total or gate.top_k != top_k
                or set(dict(gate.named_parameters(recurse=False))) != {"weight"}
                or set(dict(experts.named_parameters(recurse=False))) != {"gate_up_proj", "down_proj"}):
            raise ValueError("Unsupported native router or fused expert layout")
        if any(t.device != gate.weight.device for t in (experts.gate_up_proj, experts.down_proj)):
            raise ValueError("the router and both expert banks must share a device")
        hidden, width = experts.hidden_dim, experts.intermediate_dim
        if (gate.weight.shape != (total, hidden) or experts.gate_up_proj.shape != (total, 2 * width, hidden)
                or experts.down_proj.shape != (total, hidden, width)):
            raise ValueError("Unexpected expert axis, router width or expert tensor size")
    if getattr(text.config, "_dgme_compacted", False):
        raise ValueError("this model already has the fixed pruning mask")
    before = parameter_sizes(model)
    layers = []
    removed_elements = removed_bytes = 0
    for layer_index, block in enumerate(blocks):
        dropped = removed_experts(layer_index, total)
        gone = set(dropped)
        keep = torch.tensor([i for i in range(total) if i not in gone], dtype=torch.long,
                            device=block.gate.weight.device)
        for owner, name in ((block.gate, "weight"), (block.experts, "gate_up_proj"), (block.experts, "down_proj")):
            old = getattr(owner, name)
            if old.device != keep.device:
                raise ValueError("The run requires a single-device model")
            compact = old.index_select(0, keep)
            size = old.numel() - compact.numel()
            removed_elements += size
            removed_bytes += size * old.element_size()
            setattr(owner, name, nn.Parameter(compact, requires_grad=False))
            del old, compact
        block.gate.num_experts = remaining
        block.experts.num_experts = remaining
        layers.append(dict(layer=layer_index, removed_original_ids=dropped))
    # AutoModel.from_config can copy its config. Update the outer save/reload
    # metadata as well as the actual text backbone's runtime metadata.
    text.config._dgme_compacted = True
    text.config.num_experts = remaining
    model.config.text_config.num_experts = remaining
    model.model.config.text_config.num_experts = remaining
    after = parameter_sizes(model)
    if (before["parameters"] - after["parameters"] != removed_elements
            or before["weight_bytes"] - after["weight_bytes"] != removed_bytes):
        raise RuntimeError("Physical parameter savings disagree with the removed slices")
    return dict(recipe="dgme-prune-eighth-v1", experts_before=total, experts_after=remaining,
                experts_per_token=top_k, layer_count=len(layers), layers=layers,
                removed_ids_sha256=mask_hash(layers),
                before=before, after=after, removed_parameters=removed_elements, removed_weight_bytes=removed_bytes)
