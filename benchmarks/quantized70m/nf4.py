"""Portable groupwise NF4 storage and a dense CPU reference decoder."""

import hashlib
from pathlib import Path
import numpy as np
from safetensors.torch import load_file, save_file
import torch

GROUP = 64
CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)
MIDPOINTS = ((CODEBOOK[1:] + CODEBOOK[:-1]) / 2).numpy()


def quantize(weight):
    flat = (
        weight.detach()
        .cpu()
        .contiguous()
        .view(-1)
        .numpy()
        .astype(np.float32, copy=False)
    )
    n = flat.size
    padded = ((n + GROUP - 1) // GROUP) * GROUP
    if n != padded:
        flat = np.pad(flat, (0, padded - n))
    groups = flat.reshape(-1, GROUP)
    codes = np.empty((len(groups), GROUP // 2), dtype=np.uint8)
    scales = np.empty(len(groups), dtype=np.float32)
    for i in range(0, len(groups), 16384):
        part = groups[i : i + 16384]
        norm = np.max(np.abs(part), axis=1)
        if not np.isfinite(norm).all():
            raise ValueError("Nonfinite matrix weight")
        j = np.searchsorted(
            MIDPOINTS, part / np.where(norm == 0, 1, norm)[:, None], side="left"
        ).astype(np.uint8)
        codes[i : i + len(part)] = (j[:, 0::2] << 4) | j[:, 1::2]
        scales[i : i + len(part)] = norm
    return torch.from_numpy(codes.reshape(-1)), torch.from_numpy(scales)


def decode(codes, scales, shape):
    if (
        codes.dtype != torch.uint8
        or scales.dtype != torch.float32
        or codes.numel() != scales.numel() * 32
    ):
        raise ValueError("Invalid NF4 buffers")
    # Use integer LUTs in moderate chunks to limit scratch use during embedding/head reconstruction.
    count = int(np.prod(shape))
    groups = codes.numpy().reshape(-1, GROUP // 2)
    result = np.empty((len(groups), GROUP), dtype=np.float32)
    scale = scales.numpy()
    lut = CODEBOOK.numpy()
    for i in range(0, len(groups), 16384):
        block = groups[i : i + 16384]
        s = scale[i : i + len(block), None]
        result[i : i + len(block), 0::2] = lut[block >> 4] * s
        result[i : i + len(block), 1::2] = lut[block & 15] * s
    return torch.from_numpy(result.reshape(-1)[:count].reshape(shape))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode_model(model, path):
    packed = {"__nf4_codebook": CODEBOOK}
    details = {}
    full = nibble = scaleb = other = 0
    for name, p in model.named_parameters():
        full += p.numel() * p.element_size()
        if p.ndim == 2:
            q, s = quantize(p)
            packed[name + ".codes"] = q
            packed[name + ".scales"] = s
            nibble += q.numel()
            scaleb += s.numel() * 4
            details[name] = dict(
                shape=list(p.shape), codes_bytes=q.numel(), scale_bytes=s.numel() * 4
            )
        elif p.ndim == 1:
            packed[name + ".float32"] = p.detach().cpu().contiguous()
            other += 4 * p.numel()
        else:
            raise ValueError("Unexpected parameter dimensions")
    save_file(
        packed,
        str(path),
        metadata={
            "method": "NF4",
            "group_size": str(GROUP),
            "nibbles": "high first",
            "scales": "FP32",
        },
    )
    payload = nibble + scaleb + other + 64
    return dict(
        matrices=details,
        matrix_count=len(details),
        fp32_parameter_bytes=full,
        packed_nibble_bytes=nibble,
        scale_bytes=scaleb,
        other_parameter_bytes=other,
        codebook_bytes=64,
        packed_payload_bytes=payload,
        safetensors_file_bytes=path.stat().st_size,
        safetensors_header_bytes=path.stat().st_size - payload,
        file_sha256=sha(path),
        expanded_cpu_reference_parameter_bytes=full,
    )


@torch.no_grad()
def load_reference(model, path):
    raw = load_file(str(path))
    expected = {"__nf4_codebook"}
    if not torch.equal(raw["__nf4_codebook"], CODEBOOK):
        raise ValueError("NF4 codebook changed")
    for n, p in model.named_parameters():
        if p.ndim == 2:
            a, b = n + ".codes", n + ".scales"
            p.copy_(decode(raw[a], raw[b], p.shape))
            expected.update((a, b))
        else:
            p.copy_(raw[n + ".float32"])
            expected.add(n + ".float32")
    if set(raw) != expected:
        raise ValueError("Packed model parameter set differs")
