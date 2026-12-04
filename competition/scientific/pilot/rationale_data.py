"""Add concise mathematical reasoning to the verified scientific SFT targets."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from competition.recovery.training.prepare_bundle import MODEL
from competition.recovery.training.tokenizer_contract import ASSISTANT_MARKER, token_summary
from competition.scientific.pilot.expanded_data import build_rows as build_expanded_rows
from competition.scientific.pilot.preference_data import SOURCE_SHA256, json_line, load_pinned_tokenizer
from competition.scientific.pilot.train_data import build_rows as build_pilot_rows
from competition.scientific.training.check_adapter import REVISION

DATA_SHA256 = "8088f45cec5a933c723f6c1a7320c4dd910e1c4db55f856745faef9aa2bdc9db"
OPEN_THINK = "<think>\n"
CLOSE_THINK = "</think>"
TURN_END = "<|im_end|>\n"

# Each tuple describes the two supplied defects and the mathematics of the verified implementation.
EXPLANATIONS = {
    "euclidean_magnitude": (
        "Squaring a large input can overflow before the square root.",
        "The fractional power is applied after the square has already overflowed.",
        "Hypot evaluates the same Euclidean magnitude with scaled intermediates and preserves the slope u divided by the magnitude.",
    ),
    "small_sqrt_increment": (
        "For small u the computed root can round to one, losing the whole displacement.",
        "Subtracting one from a rounded root loses the small increment.",
        "Multiplying numerator and denominator by the conjugate gives u divided by sqrt(1+u)+1, which retains the increment and its derivative.",
    ),
    "logistic_density": (
        "For large positive u the sigmoid rounds to one, so the complementary factor becomes zero.",
        "Subtracting two nearly equal probabilities loses the logistic tail.",
        "The density is the square of one half divided by cosh(u/2). Taking the reciprocal before squaring preserves small tail values and differentiable slopes.",
    ),
    "gaussian_survival": (
        "Erf can round to one in the positive tail, making its complement zero.",
        "Subtracting a rounded CDF from one erases the positive tail.",
        "Half of erfc computes the same tail directly and retains its derivative.",
    ),
    "hill_response": (
        "At large u the quotient backward subtracts nearly equal terms and can erase the small slope.",
        "The product backward cancels reciprocal terms when u is large.",
        "Use u/(1+u) for small inputs and the equivalent reciprocal complement for large inputs. The two forms preserve the slope 1/(1+u)^2.",
    ),
    "gamma_log_normalizer": (
        "Exponentiating lgamma can overflow even when the logarithm itself is representable.",
        "The exp then log round trip can create an infinite intermediate.",
        "Lgamma directly gives the requested log Gamma and supplies the digamma derivative.",
    ),
    "sinc_removable_point": (
        "Masking the result at zero leaves a hidden zero division in the backward graph.",
        "The direct quotient is undefined at zero and loses derivative precision nearby.",
        "The sinc series gives the finite value and slope near zero. Substitute a nonzero denominator on inactive quotient lanes before selecting the series.",
    ),
    "cauchy_penalty": (
        "The square can overflow for large inputs, and adding one can round away small squares.",
        "Log1p preserves small squares, but it receives infinity if the square already overflowed.",
        "Use log1p(u squared) near zero. For large magnitude use twice log(abs(u)) plus log1p of the squared reciprocal, with safe inputs for both branches.",
    ),
    "cubic_divided_difference": (
        "The secant quotient is undefined at one and cancellation harms nearby values.",
        "A constant at one gives the wrong slope and the inactive quotient still divides by zero.",
        "Factoring the numerator gives u squared plus u plus one, the continuous expression with slope 2u+1.",
    ),
    "centered_population_variance": (
        "The raw second moment and squared mean can be nearly equal, so their subtraction loses the variance.",
        "Correction one divides by n-1, while the contract uses population divisor n.",
        "Shift by one observed value, center the resulting differences, and average their squares. The shift leaves population variance and gradients invariant.",
    ),
    "geometric_mean": (
        "A product can underflow or overflow before the root even when the mean is finite.",
        "Taking a logarithm after the product cannot recover information already lost.",
        "Average the individual logarithms before exponentiating, which gives the same geometric mean and keeps the gradient path.",
    ),
    "scaled_bessel_normalizer": (
        "Unscaled I0 can overflow before the exponentially decaying factor is applied.",
        "Logging I0 after it is evaluated cannot recover an overflowed value.",
        "The exponentially scaled i0e evaluates the product directly for positive u. At zero use value one and right slope minus one.",
    ),
    "chebyshev_closed_interval": (
        "Autograd through acos meets a singular endpoint derivative even though the Chebyshev polynomial has finite slope.",
        "Clamping changes the stated polynomial near its endpoints and flattens its slope.",
        "Evaluate T5 as u times the polynomial in u squared. This algebraic form retains the correct value and derivative through both endpoints.",
    ),
    "common_mode_measurement_sum": (
        "Adding the small reading to the first large reading can round it away before the opposite reading arrives.",
        "Adding the small reading to the third large reading first can round it away before cancellation.",
        "The opposite outer readings have magnitudes within a factor of two, so their cancellation is exact. Add the middle reading after that pair.",
    ),
    "periodic_signal_roughness": (
        "The adjacent-slice differences omit the edge from the last sample to the first.",
        "A periodic signal has one predecessor per sample, so n-1 is the wrong divisor.",
        "Subtract the one-position circular roll and average all squared differences. Each sample receives gradient from both neighboring edges.",
    ),
    "repeated_region_accumulation": (
        "Keeping only the last reading for a region discards the preceding contributions.",
        "Averaging readings alters the region totals and scales their gradients incorrectly.",
        "Scatter-add accumulates each sensor into its assigned region. The backward gathers each region's upstream weight for every contributing sensor.",
    ),
    "gibbs_weighted_observable": (
        "A large common shift can overflow or underflow the exponentials before the ratio is formed.",
        "Clipping large logits flattens their differences, altering both the weights and their slopes.",
        "Softmax removes a common offset while preserving the weight ratios. The weighted observable then retains its gradient with respect to the logits.",
    ),
}


def source_rows() -> list[dict]:
    rows = build_pilot_rows() + build_expanded_rows()
    if hashlib.sha256(b"".join(map(json_line, rows))).hexdigest() != SOURCE_SHA256:
        raise ValueError("The verified SFT source corpus changed")
    if {row["family"] for row in rows} != EXPLANATIONS.keys():
        raise ValueError("Rationale explanations do not match the verified training families")
    return rows


def build_rows() -> list[dict]:
    """Keep the source rows verbatim except for adding an assistant reasoning field."""
    rows = []
    for row in source_rows():
        _, _, variant = row["id"].rsplit("-", 2)
        first, second, method = EXPLANATIONS[row["family"]]
        if row["kind"] == "preservation" and variant == "keep":
            reasoning = f"The given implementation is already correct. {method}"
        elif row["kind"] == "repair" and variant in ("0", "1"):
            reasoning = f"{(first, second)[int(variant)]} {method}"
        else:
            raise ValueError(f"Unexpected verified row category for {row['id']}")
        assistant = {**row["prompt"][-1], "reasoning_content": reasoning}
        rows.append({**row, "prompt": [*row["prompt"][:-1], assistant]})
    if hashlib.sha256(b"".join(map(json_line, rows))).hexdigest() != DATA_SHA256:
        raise ValueError("The authored rationale corpus changed")
    return rows


def validate_tokenizer(rows: list[dict], tokenizer, max_length: int = 1024, max_reasoning_tokens: int = 96) -> dict:
    """Verify the reasoning-enabled prompt, exact terminal code, EOS and both token budgets."""
    original = source_rows()
    if len(rows) != len(original) or max_length < 1 or max_reasoning_tokens < 1:
        raise ValueError("Provide every original row and positive token limits")
    if tokenizer.eos_token != "<|im_end|>":
        raise ValueError("Expected the pinned Nemotron assistant terminator")
    reasoning_lengths, total_lengths, prefix_lengths = [], [], []
    for row, prior in zip(rows, original, strict=True):
        messages = row["prompt"]
        reasoning = messages[-1]["reasoning_content"]
        code = messages[-1]["content"]
        stripped_assistant = {key: value for key, value in messages[-1].items() if key != "reasoning_content"}
        if {**row, "prompt": [*messages[:-1], stripped_assistant]} != prior:
            raise ValueError(f"Source prompt or terminal code changed in {row['id']}")
        if not reasoning.strip() or reasoning != reasoning.strip() or reasoning.strip() == code:
            raise ValueError(f"Empty, padded, or non-explanatory reasoning in {row['id']}")
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        if not prefix.endswith(ASSISTANT_MARKER + OPEN_THINK):
            raise ValueError(f"Unexpected reasoning generation prefix in {row['id']}")
        before_close = prefix + reasoning
        before_code = before_close + CLOSE_THINK
        if rendered != before_code + code + TURN_END:
            raise ValueError(f"Chat template changed the rationale or terminal code in {row['id']}")
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
        rationale_ids = tokenizer.encode(before_close, add_special_tokens=False)
        code_prefix_ids = tokenizer.encode(before_code, add_special_tokens=False)
        if any(ids[: len(part)] != part for part in (prompt_ids, rationale_ids, code_prefix_ids)):
            raise ValueError(f"Reasoning or code crosses a token boundary in {row['id']}")
        measured_reasoning = ids[len(prompt_ids) : len(rationale_ids)]
        decoded_reasoning = tokenizer.decode(
            measured_reasoning, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        code_suffix = ids[len(code_prefix_ids) :]
        decoded_code = tokenizer.decode(code_suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if (
            decoded_reasoning != reasoning
            or decoded_code != code + TURN_END
            or ids[len(prompt_ids) :].count(tokenizer.eos_token_id) != 1
        ):
            raise ValueError(f"Missing or corrupted reasoning, terminal code or EOS in {row['id']}")
        if not 0 < len(measured_reasoning) <= max_reasoning_tokens or len(ids) > max_length:
            raise ValueError(f"Reasoning or complete row exceeds its fixed cap in {row['id']}")
        prefix_lengths.append(len(prompt_ids))
        reasoning_lengths.append(len(measured_reasoning))
        total_lengths.append(len(ids))
    return {
        "model": MODEL,
        "model_revision": REVISION,
        "max_reasoning_tokens": max_reasoning_tokens,
        "max_length": max_length,
        "reasoning_tokens": token_summary(reasoning_lengths),
        "reasoning_prompt_tokens": token_summary(prefix_lengths),
        "rendered_tokens": token_summary(total_lengths),
        "exact_reasoning_and_terminal_code": True,
        "stable_reasoning_and_code_boundaries": True,
        "one_assistant_eos": True,
        "unchanged_source_fields_and_code": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the JSONL corpus to a new file")
    parser.add_argument(
        "--tokenizer-dir", type=Path, help="Verify token boundaries with the exact local pinned snapshot"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    rows = build_rows()
    raw = b"".join(map(json_line, rows))
    report = {
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "source_data_sha256": SOURCE_SHA256,
        "rows": len(rows),
        "families": sorted(EXPLANATIONS),
        "preservation_rows": sum(row["kind"] == "preservation" for row in rows),
    }
    if args.tokenizer_dir is not None:
        report["tokenizer"] = validate_tokenizer(rows, load_pinned_tokenizer(args.tokenizer_dir), args.max_length)
    if args.out is not None:
        with args.out.open("xb") as output:
            output.write(raw)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
