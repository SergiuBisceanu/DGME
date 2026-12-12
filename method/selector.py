"""Transfer a donor's low-margin code positions between native tokenizers.

CLI inputs are a training/development JSON object with split and programs.
Each program has id, prompt, target and optional wrapper_verification. The
receipt must come from the trusted training grader via verify_renderings().
It binds the exact two complete texts and grader digest. Only the optional
policy uses it. Target token IDs are appended to prompt IDs as in DGME fitting.
"""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import re


def digest(text):
    return hashlib.sha256(text.encode("utf-8", errors="strict")).hexdigest()


def canonical_reference(raw):
    if not isinstance(raw, str) or not raw:
        raise ValueError("Expected a nonempty UTF-8 reference")
    digest(raw)  # Reject lone surrogates. No case folding or Unicode normalization.
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def whole_fence(text):
    separator = "" if text.endswith("\n") else "\n"
    return "```python\n" + text + separator + "```"


def verify_renderings(reference, grader, grader_sha256):
    """Call the trusted training grader on both complete renderings."""
    plain = canonical_reference(reference)
    fenced = whole_fence(plain)
    receipt = {"plain_sha256": digest(plain), "fenced_sha256": digest(fenced),
               "grader_sha256": grader_sha256, "plain_pass": grader(plain),
               "fenced_pass": grader(fenced)}
    validate_receipt(plain, receipt)
    return receipt


def validate_receipt(text, receipt):
    fields = {"plain_sha256", "fenced_sha256", "grader_sha256", "plain_pass", "fenced_pass"}
    if not isinstance(receipt, dict) or set(receipt) != fields:
        raise ValueError("Invalid wrapper grader receipt")
    if receipt["plain_sha256"] != digest(text) or receipt["fenced_sha256"] != digest(whole_fence(text)):
        raise ValueError("Grader receipt does not match these exact complete renderings")
    if not isinstance(receipt["grader_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", receipt["grader_sha256"]):
        raise ValueError("Expected grader and case-set binding SHA-256")
    if type(receipt["plain_pass"]) is not bool or type(receipt["fenced_pass"]) is not bool:
        raise ValueError("Expected strict boolean pass flags from the grader")


def validate_encoding(reference, ids, offsets):
    if not ids or len(ids) != len(offsets) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected a nonempty token ID and offset pair for every target token")
    previous_start = previous_end = 0
    for pair in offsets:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(x) is not int for x in pair)):
            raise ValueError("Expected pairs of integer character offsets")
        start, end = pair
        # A Unicode scalar split into byte tokens can yield overlapping spans.
        if not (previous_start <= start <= previous_end <= end <= len(reference) and start < end):
            raise ValueError("Offsets have a gap, reverse, empty span or out-of-range character")
        previous_start, previous_end = start, end
    if previous_end != len(reference):
        raise ValueError("Target offsets do not cover the reference")


class CodeTokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.native = Tokenizer.from_str(raw.decode("utf-8"))
        config = json.loads(raw)
        # Pythia's ByteLevel postprocessor trims leading spaces, including
        # complete indentation tokens. Build an offsets-only view once.
        def untrim(processor):
            if not isinstance(processor, dict):
                return False
            changed = processor.get("type") == "ByteLevel" and processor.get("trim_offsets") is True
            if changed:
                processor["trim_offsets"] = False
            for child in processor.get("processors", []):
                if untrim(child):
                    changed = True
            return changed
        if untrim(config.get("post_processor")):
            self.alignment = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        else:
            self.alignment = self.native

    def encode(self, text):
        native = self.native.encode(text, add_special_tokens=False)
        aligned = native if self.alignment is self.native else self.alignment.encode(text, add_special_tokens=False)
        if native.ids != aligned.ids or self.native.decode(native.ids, skip_special_tokens=False) != text:
            raise ValueError("Native target token IDs do not reconstruct this exact reference")
        validate_encoding(text, native.ids, aligned.offsets)
        return native.ids, aligned.offsets


def transfer(reference, donor_ids, donor_offsets, margins, recipient_ids, recipient_offsets, eos_id):
    """Pure selector on codepoint offsets of exactly the supplied reference."""
    if canonical_reference(reference) != reference:
        raise ValueError("Normalize line endings before deriving donor gaps and offsets")
    validate_encoding(reference, donor_ids, donor_offsets)
    validate_encoding(reference, recipient_ids, recipient_offsets)
    if (len(margins) != len(donor_ids) or
            any(type(gap) not in (int, float) or not math.isfinite(gap) for gap in margins)):
        raise ValueError("Expected one finite gold-minus-best-other gap per donor target token")
    if type(eos_id) is not int or eos_id < 0 or eos_id in recipient_ids:
        raise ValueError("EOS must be a distinct nonnegative native token ID")
    base, extra = divmod(len(donor_ids), 4)
    chosen, bands = [], []
    start = 0
    for number in range(4):
        size = base + int(number < extra)
        end = start + size
        ordered = sorted(range(start, end), key=lambda i: (margins[i], i))
        selected = sorted(ordered[:(size + 1) // 2])
        chosen.extend(selected)
        bands.append({"first": start, "stop": end, "size": size, "selected": selected})
        start = end
    spans = []
    for i in chosen:
        left, right = donor_offsets[i]
        if spans and left <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], right)
        else:
            spans.append([left, right])
    ends = [right for _, right in spans]
    recipient_selected = []
    for i, (left, right) in enumerate(recipient_offsets):
        j = bisect_right(ends, left)
        if j < len(spans) and spans[j][0] < right:
            recipient_selected.append(i)
    eos_position = len(recipient_ids)
    return {"bands": bands, "donor_selected_positions": chosen, "selected_character_spans": spans,
            "donor_ids": list(donor_ids), "donor_offsets": donor_offsets,
            "donor_gold_minus_best_other": list(margins),
            "recipient_target_ids_with_eos": list(recipient_ids) + [eos_id],
            "recipient_offsets_excluding_eos": recipient_offsets, "eos_position": eos_position,
            "recipient_text_positions_before_policy": recipient_selected,
            "recipient_selected_positions_with_eos": recipient_selected + [eos_position]}


def select_reference(raw, donor, recipient, scored_donor_ids, margins, eos_id, *,
                     drop_equivalent_wrapper=False, wrapper_verification=None):
    if type(drop_equivalent_wrapper) is not bool:
        raise ValueError("Expected a boolean wrapper policy flag")
    text = canonical_reference(raw)
    donor_ids, donor_offsets = donor.encode(text)
    scored = list(scored_donor_ids)
    if scored != donor_ids or any(type(i) is not int for i in scored):
        raise ValueError("Margin token IDs differ from the native donor target sequence")
    recipient_ids, recipient_offsets = recipient.encode(text)
    result = transfer(text, donor_ids, donor_offsets, margins, recipient_ids, recipient_offsets, eos_id)
    marker = {"requested": drop_equivalent_wrapper, "dropped_position": None, "reason": "policy_off"}
    if wrapper_verification is not None:
        validate_receipt(text, wrapper_verification)
    if drop_equivalent_wrapper:
        marker["reason"] = "missing_grader_verification"
        if wrapper_verification is not None:
            first = recipient_ids[0]
            fenced_ids, _ = recipient.encode(whole_fence(text))
            marker.update(verification=dict(wrapper_verification), plain_first_id=first,
                          fenced_first_id=fenced_ids[0])
            if not (wrapper_verification["plain_pass"] and wrapper_verification["fenced_pass"]):
                marker["reason"] = "both_renderings_must_pass"
            elif first == fenced_ids[0]:
                marker["reason"] = "same_native_first_token"
            elif 0 not in result["recipient_text_positions_before_policy"]:
                marker["reason"] = "first_position_already_unselected"
            else:
                result["recipient_selected_positions_with_eos"].remove(0)
                marker.update(reason="two_passing_renderings_different_first_token", dropped_position=0)
    result.update(source_sha256=digest(raw), aligned_source_sha256=digest(text),
                  line_endings_normalized=(text != raw), wrapper_policy=marker)
    result["counts"] = {
        "reference_characters": len(text), "reference_utf8_bytes": len(text.encode("utf-8")),
        "donor_text_tokens": len(donor_ids), "donor_selected": len(result["donor_selected_positions"]),
        "characters_in_union": sum(b-a for a, b in result["selected_character_spans"]),
        "recipient_text_tokens": len(recipient_ids),
        "recipient_before_policy_without_eos": len(result["recipient_text_positions_before_policy"]),
        "recipient_selected_including_eos": len(result["recipient_selected_positions_with_eos"]),
    }
    return result


def donor_gaps(model, tokenizer, prompt, ids):
    import torch
    prefix = tokenizer.native.encode(prompt + "\n", add_special_tokens=False).ids
    if not prefix or len(prefix) + len(ids) > model.config.max_position_embeddings:
        raise ValueError("Empty donor prompt or complete program exceeds donor context")
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([prefix + ids]), use_cache=False).logits[0, len(prefix)-1:-1].float()
        rows = torch.arange(len(ids))
        gold = logits[rows, ids].clone()
        logits[rows, ids] = -torch.inf
        return (gold - logits.amax(dim=1)).tolist()


def donor_checkpoint_digests(folder):
    index = folder / "model.safetensors.index.json"
    files = [folder / "config.json"]
    if (folder / "model.safetensors").is_file():
        files.append(folder / "model.safetensors")
    else:
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if not shards or any(Path(s).name != s for s in shards):
            raise ValueError("Expected local flat safetensors shards")
        files.extend([index, *(folder / s for s in sorted(shards))])
    out = {}
    for path in files:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        out[path.name] = hasher.hexdigest()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--donor-model", type=Path, required=True)
    parser.add_argument("--recipient-tokenizer", type=Path, required=True)
    parser.add_argument("--recipient-eos-id", type=int, required=True)
    parser.add_argument("--drop-equivalent-wrapper", action="store_true")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM
    import tokenizers
    import torch
    import transformers
    payload = args.programs.read_bytes()
    data = json.loads(payload)
    if data["split"] not in ("train", "development") or not data["programs"]:
        raise ValueError("Use a nonempty training or development roster")
    donor = CodeTokenizer(args.donor_model / "tokenizer.json")
    recipient = CodeTokenizer(args.recipient_tokenizer)
    if recipient.native.id_to_token(args.recipient_eos_id) is None:
        raise ValueError("EOS ID is outside the recipient vocabulary")
    torch.set_num_threads(4)
    weights = donor_checkpoint_digests(args.donor_model)
    model = AutoModelForCausalLM.from_pretrained(args.donor_model, local_files_only=True,
                                                 use_safetensors=True).float().eval()
    programs = {}
    for row in data["programs"]:
        key = row["id"]
        if not isinstance(key, str) or not key or key in programs:
            raise ValueError("Expected unique program IDs")
        ids, _ = donor.encode(canonical_reference(row["target"]))
        margins = donor_gaps(model, donor, row["prompt"], ids)
        programs[key] = select_reference(row["target"], donor, recipient, ids, margins, args.recipient_eos_id,
                                         drop_equivalent_wrapper=args.drop_equivalent_wrapper,
                                         wrapper_verification=row.get("wrapper_verification"))
    print(json.dumps({"schema": "dgme-four-band-positions-v1", "input_sha256": hashlib.sha256(payload).hexdigest(),
                      "donor_tokenizer_sha256": donor.sha256, "recipient_tokenizer_sha256": recipient.sha256,
                      "donor_checkpoint_sha256": weights, "versions": {"torch": torch.__version__,
                      "transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
                      "programs": programs}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
