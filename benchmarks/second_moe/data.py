"""Align fixed donor character spans with this recipient's native reference tokens."""
from bisect import bisect_right


def render_prefix(tokenizer, prompt):
    message = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError("Empty native chat prefix")
    return ids


def prepare_training_rows(tokenizer, training, ids):
    """Return each full reference for CE and its native donor-selected positions for DGME."""
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected distinct source IDs")
    rows = []
    for key in ids:
        source = training[key]
        text = source["reference"]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens = list(encoded["input_ids"])
        offsets = encoded["offset_mapping"]
        if not tokens or len(tokens) != len(offsets) or tokenizer.eos_token_id in tokens:
            raise ValueError(f"{key}: invalid native content sequence")
        if tokenizer.decode(tokens, clean_up_tokenization_spaces=False,
                            skip_special_tokens=False) != text:
            raise ValueError(f"{key}: target round trip differs")
        ends = [b for a, b in source["spans"]]
        positions = []
        last_a = last_b = 0
        for i, (a, b) in enumerate(offsets):
            if not (last_a <= a <= last_b <= b <= len(text) and a < b):
                raise ValueError(f"{key}: offset gap, reversal or empty interval")
            last_a, last_b = a, b
            span = bisect_right(ends, a)
            if span < len(ends) and source["spans"][span][0] < b:
                positions.append(i)
        if last_b != len(text) or tokenizer.eos_token_id is None:
            raise ValueError(f"{key}: incomplete native target")
        if source["drop_initial"] and 0 in positions:
            fenced = "```python\n" + text + ("" if text.endswith("\n") else "\n") + "```"
            if tokenizer.encode(fenced, add_special_tokens=False)[0] != tokens[0]:
                positions.remove(0)
        rows.append(dict(id=key, ids=render_prefix(tokenizer, source["prompt"]),
                         target_ids=tokens+[tokenizer.eos_token_id], positions=positions+[len(tokens)]))
    return rows
