"""Capture grafted-model features at donor-selected reference positions."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import native, selector
from .fit import save_npz


def site_identity(model):
    _, down, _, _, _, kind = native._sites(model)
    site = next(name for name, module in model.named_modules() if module is down)
    matrix = down.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
    return dict(site=site, normalization=kind, shape=list(down.weight.shape),
                dtype=str(down.weight.dtype), weight_sha256=hashlib.sha256(matrix).hexdigest())


@contextmanager
def edited_model(model, edit, *, dose=None):
    """Apply a projection-bound weight edit or NF4 output sidecar for this context."""
    with np.load(edit, allow_pickle=False) as data:
        binding = json.loads(str(data['binding'].item()))
        if binding.get("base_precision") == "nf4-group64-bf16-resident":
            from .quantized import _output_sidecar
            with _output_sidecar(model, data, dose=dose):
                yield model
            return
        if dose is None:
            if 'deployment_dose' in data:
                dose = float(data['deployment_dose'].item())
            else:
                # Binary readers prescribe the full margin correction. Older
                # binary NPZs predate the deployment_dose field.
                metrics = json.loads(str(data['metrics'].item())) if 'metrics' in data else {}
                dose = 1.0 if 'penalty' in metrics and 'reader_objective' not in metrics else 0.5
        if binding.get('projection') != site_identity(model):
            raise ValueError('the edit has no matching checkpoint projection binding')
        state = dict(schema='code-margin-v1', metrics={'normalization': binding['projection']['normalization']},
                     left=torch.from_numpy(data['left']), right=torch.from_numpy(data['right']))
    with native.merged(model, state, dose):
        yield model


def binary_features(model, prompts, answer_tokens):
    """Capture normalized inputs and the exact fixed two-token margin at each prompt.

    Prompts are native token-ID sequences ending immediately before the answer.
    Each model supplies its own pair of single native token IDs in answer order.
    """
    first, second = answer_tokens
    examples = ((prompt, [first], [0]) for prompt in prompts)
    cache = native.collect(model, examples, fixed_rival=second)
    d = cache["d"]
    if not torch.equal(d, d[:1].expand_as(d)):
        raise ArithmeticError("the fixed answer-token contrast changed across prompts")
    return dict(
        features=cache["x"].numpy(),
        margins=cache["m"].numpy(),
        contrast=d[0].numpy(),
        binding=json.dumps(dict(projection=site_identity(model))),
    )


def training_roster(protocol, draw):
    """Read source IDs and an optional per-source mask. Older protocols store only a position count."""
    record = protocol["draws"][draw]
    if isinstance(record, list):
        return record, None
    if not isinstance(record, dict) or not isinstance(record.get("source_ids"), list):
        raise ValueError("a draw must supply source_ids or be a list of IDs")
    positions = record.get("positions")
    if isinstance(positions, dict):
        if set(positions) != set(record["source_ids"]):
            raise ValueError("registered positions must cover the selected roster")
        return record["source_ids"], positions
    if positions is not None and (type(positions) is not int or positions < 0):
        raise ValueError("registered positions must map source IDs to masks or give a legacy total count")
    return record["source_ids"], None


def encoded_examples(
    data,
    selection,
    tokenizer,
    roster,
    *,
    chat,
    content_positions=None,
    registered_positions=None,
    prompt_suffix="",
    registered_mask_count=None,
):
    """Validate text, token alignment, EOS and source identity before capture."""
    if chat and prompt_suffix:
        raise ValueError("a literal prompt suffix applies only to plain-text capture")
    if data["split"] != "train" or selection["schema"] != "dgme-four-band-positions-v1":
        raise ValueError("expected training records and a four-band donor selection")
    records = {row["id"]: row for row in data["programs"]}
    if len(records) != len(data["programs"]) or set(records) != set(selection["programs"]):
        raise ValueError("training and donor source IDs differ or repeat")
    if content_positions is not None and (
        not isinstance(content_positions, int)
        or isinstance(content_positions, bool)
        or content_positions < 1
        or registered_positions is not None
    ):
        raise ValueError("choose either a positive content-position count or a registered mask")
    ids = list(records) if roster is None else roster
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(records):
        raise ValueError("empty training roster, duplicate ID or unknown source")
    mask_count = 0
    for key in ids:
        row = records[key]
        ref = selector.canonical_reference(row["target"])
        mask = selection["programs"][key]
        if mask["source_sha256"] != selector.digest(row["target"]):
            raise ValueError(f"reference changed for {key}")
        target = tokenizer.encode(ref, add_special_tokens=False) + [tokenizer.eos_token_id]
        if target != mask["recipient_target_ids_with_eos"]:
            raise ValueError(f"grafted-model reference or EOS tokenization changed for {key}")
        positions = mask["recipient_selected_positions_with_eos"]
        eos = len(target) - 1
        if (
            not positions
            or positions[-1] != eos
            or sorted(set(positions)) != positions
            or any(type(i) is not int or i < 0 for i in positions)
        ):
            raise ValueError(f"invalid transferred offsets or missing EOS for {key}")
        mask_count += len(positions)
        if registered_positions is not None:
            chosen = registered_positions[key]
            if (
                not chosen
                or any(type(i) is not int for i in chosen)
                or chosen[-1] != eos
                or sorted(set(chosen)) != chosen
                or not set(chosen) <= set(positions)
            ):
                raise ValueError(f"registered positions differ from the donor mask for {key}")
            positions = chosen
        elif content_positions is not None:
            content = [i for i in positions if 0 < i < eos]
            if not content:
                raise ValueError(f"no donor-selected noninitial content for {key}")
            indices = np.linspace(0, len(content) - 1, min(len(content), content_positions), dtype=int)
            positions = [content[i] for i in indices] + [eos]
        prefix = row["prompt"] + prompt_suffix
        if chat:
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": prefix}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        yield tokenizer.encode(prefix, add_special_tokens=False), target, positions
    if registered_mask_count is not None and mask_count != registered_mask_count:
        raise ValueError(f"registered position count is {registered_mask_count}, donor mask contains {mask_count}")


def _read_bound_json(path):
    """Parse and hash the same file snapshot."""
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def main(*, refresh=False):
    description = 'Refresh the strongest rival under a fitted edit.' if refresh else __doc__
    cli = argparse.ArgumentParser(description=description)
    if refresh:
        cli.add_argument('--base-edit', type=Path, required=True, help='ordinary projection-bound DGME NPZ')
        cli.add_argument('--step', type=float, default=0.125, help='fraction of the deployed edit norm')
        cli.add_argument('--base-dose', type=float, default=0.5)
    cli.add_argument('--model', type=Path, required=True, help='local Hugging Face checkpoint directory')
    cli.add_argument('--programs', type=Path, required=True)
    cli.add_argument('--selection', type=Path, required=True)
    cli.add_argument('--protocol', type=Path, help='optional registered JSON containing draws')
    cli.add_argument('--draw', help='training roster name in --protocol')
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--dtype', choices=['bfloat16','float32'], default='bfloat16')
    cli.add_argument('--nf4', action='store_true', help='reconstruct the Qwen MoE study NF4 base in BF16')
    cli.add_argument('--prompt-format', choices=['chat','plain','python-prefix'], default='chat')
    cli.add_argument('--content-positions',type=int,help='evenly spaced noninitial donor positions per program, plus EOS')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if bool(args.protocol) != bool(args.draw):
        cli.error('specify --protocol and --draw together')
    inputs = [args.programs, args.selection, args.protocol]
    if refresh:
        inputs.append(args.base_edit)
    if any(path is not None and path.resolve() == args.out.resolve() for path in inputs):
        cli.error('choose an output path distinct from all input files')
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    # Bind the archive to the exact inputs used, even if a roster or selection
    # is replaced while a large checkpoint loads.
    data, training_hash = _read_bound_json(args.programs)
    masks, selection_hash = _read_bound_json(args.selection)
    roster, positions, protocol_hash = None, None, None
    registered_mask_count = None
    if args.protocol:
        protocol, protocol_hash = _read_bound_json(args.protocol)
        roster, positions = training_roster(protocol, args.draw)
        draw_record = protocol["draws"][args.draw]
        if isinstance(draw_record, dict) and type(draw_record.get("positions")) is int:
            registered_mask_count = draw_record["positions"]
    if training_hash != masks['input_sha256']:
        raise ValueError('training data differs from the selector input')
    tok_hash = hashlib.sha256((args.model/'tokenizer.json').read_bytes()).hexdigest()
    if tok_hash != masks['recipient_tokenizer_sha256']:
        raise ValueError('grafted-model tokenizer differs from the one used for donor alignment')
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    multimodal = getattr(cfg, 'text_config', None) is not None
    if multimodal:
        from transformers import AutoModelForImageTextToText as loader
    else:
        loader = AutoModelForCausalLM
    kwargs = dict(local_files_only=True, use_safetensors=True, dtype=getattr(torch,args.dtype),
                  attn_implementation='sdpa', output_loading_info=True)
    text = cfg.text_config if multimodal else cfg
    if text.model_type == 'qwen3_5_moe_text':
        kwargs['experts_implementation'] = 'grouped_mm'
    if args.nf4:
        if args.dtype != 'bfloat16':
            cli.error('NF4 uses BF16 resident inference')
        from .quantized import load_qwen_nf4
        model = load_qwen_nf4(args.model, device=args.device)
    else:
        model, info = loader.from_pretrained(args.model, **kwargs)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError('checkpoint did not load exactly')
        model.requires_grad_(False).eval().to(args.device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    examples = encoded_examples(data, masks, tok, roster, chat=args.prompt_format=='chat',
                                content_positions=args.content_positions, registered_positions=positions,
                                registered_mask_count=registered_mask_count,
                                prompt_suffix='\n\n```python\n' if args.prompt_format=='python-prefix' else '')
    metadata = dict(projection=site_identity(model), training_sha256=masks['input_sha256'],
                    selection_sha256=selection_hash,
                    prompt_format=args.prompt_format, roster=roster, content_positions=args.content_positions,
                    protocol_sha256=protocol_hash, torch=str(torch.__version__),
                    transformers=transformers.__version__)
    if args.nf4:
        metadata["base_precision"] = "nf4-group64-bf16-resident"
    if refresh:
        from .rival import refresh_edit
        stats = refresh_edit(model, examples, args.base_edit, args.out, metadata,
                             fraction=args.step, base_dose=args.base_dose, sidecar=args.nf4)
        print(json.dumps(stats, indent=2, allow_nan=False))
        return
    cache = native.collect(model, examples)
    save_npz(args.out, **{key:cache[key].numpy() for key in ('x','d','m','example','position')},
             binding=json.dumps(metadata, allow_nan=False), token_roster_sha256=cache['token_roster_sha256'])
    print(f"Captured {len(cache['m'])} positions from {cache['n_examples']} programs.")


def refresh_main():
    main(refresh=True)


if __name__ == '__main__':
    main()
