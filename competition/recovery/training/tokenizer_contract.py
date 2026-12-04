"""Validate Lightning action supervision and training/inference token boundaries."""

import statistics

ASSISTANT_MARKER = "<|im_start|>assistant\n"
NONTHINKING_PREFIX = ASSISTANT_MARKER + "<think></think>"


def token_summary(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "p95_nearest_rank": ordered[(95 * len(ordered) + 99) // 100 - 1],
        "sum": sum(values),
    }


def validate_tokenizer_rows(rows: list[dict], tokenizer, max_length: int, assistant_marker: str) -> dict:
    """Raise on changed Lightning rendering, ambiguous masks or overlength rows; never normalize or truncate."""
    if not rows or type(max_length) is not int or max_length < 1:
        raise ValueError("Provide nonempty rows and a positive integer max_length")
    if assistant_marker != ASSISTANT_MARKER or tokenizer.eos_token != "<|im_end|>":
        raise ValueError("The pinned Lightning contract requires its ChatML assistant marker and terminator")
    marker_ids = tokenizer.encode(assistant_marker, add_special_tokens=False)
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    lengths, prefixes, suffixes = [], [], []
    for number, row in enumerate(rows):
        messages = row["prompt"]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        forced = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        generation = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if rendered != forced or not generation.endswith(NONTHINKING_PREFIX):
            raise ValueError(f"Row {number}: pinned Lightning nonthinking rendering changed")
        if not rendered.startswith(generation):
            raise ValueError(f"Row {number}: training render and inference prefix differ")
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        prefix_ids = tokenizer.encode(generation, add_special_tokens=False)
        if tokens[: len(prefix_ids)] != prefix_ids:
            raise ValueError(f"Row {number}: matching text does not preserve the inference token prefix")
        starts = [i for i in range(len(tokens)) if tokens[i : i + len(marker_ids)] == marker_ids]
        if len(starts) != 1:
            raise ValueError(f"Row {number}: expected exactly one assistant supervision marker")
        suffix_ids = tokens[starts[0] :]
        expected = NONTHINKING_PREFIX + messages[-1]["content"] + "<|im_end|>\n"
        if tokenizer.decode(suffix_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != expected:
            raise ValueError(f"Row {number}: assistant supervision suffix differs from the declared action")
        if suffix_ids.count(eos_id) != 1:
            raise ValueError(f"Row {number}: expected one assistant terminator")
        if len(tokens) > max_length:
            raise ValueError(
                f"Row {number}: {len(tokens)} tokens exceeds max_length={max_length}; refuse silent drops"
            )
        lengths.append(len(tokens))
        prefixes.append(len(prefix_ids))
        suffixes.append(len(tokens) - len(prefix_ids))
    return {
        "rows": len(rows),
        "rendered_tokens": token_summary(lengths),
        "inference_prefix_tokens": token_summary(prefixes),
        "json_action_and_terminator_tokens": token_summary(suffixes),
        "nonthinking_render_matches": True,
        "string_and_token_prefix_match": True,
        "unique_assistant_supervision_marker": True,
        "exact_assistant_suffix_and_terminator": True,
        "all_rows_within_max_length": True,
    }
