"""Development tasks for wrapped angular residuals and their derivatives."""

import math
import struct

import mpmath

_CONTRACT = """Implement `solution(heading, reference)` using PyTorch. The two inputs are
one-dimensional tensors of equal shape and dtype, either float32 or float64.
Return the signed angular difference in radians, with one value per pair and
the same dtype. Mathematically, each answer is the unique value in (-pi, pi)
congruent to the exact real difference `heading - reference` modulo 2*pi.
Inputs are finite and each exact difference is separated from the branch cut by
at least 0.001 radians. The implementation must preserve PyTorch autograd in
both inputs. Headings may contain many full turns and need not be normalized.
"""

_DEFECTIVE = """import torch

def solution(heading, reference):
    delta = heading - reference
    return torch.atan2(torch.sin(delta), torch.cos(delta))
"""

_CORRECT = """import torch

def solution(heading, reference):
    sin_heading, cos_heading = torch.sin(heading), torch.cos(heading)
    sin_reference, cos_reference = torch.sin(reference), torch.cos(reference)
    sine = sin_heading * cos_reference - cos_heading * sin_reference
    cosine = cos_heading * cos_reference + sin_heading * sin_reference
    return torch.atan2(sine, cosine)
"""

_GROUPS = (
    ((0.5, -4.25, 12.25, -20.5), (-0.125, 0.75, -3.125, 7.25)),
    ((-2.125, 3.0625, 1.125, -0.625), (1.125, -3.0625, 1.125, -0.625)),
)

_EXTREMES = {
    "float32": (
        ((1e10, -1e10, 1e18, -1e18), (0.125, -1.25, 4.5, -0.75)),
        ((3e38, -3e38, 2e38, -2e38), (-3e38, 3e38, -2e38, 2e38)),
        ((1e8, 1e8 + 8, -1e8, -1e8 - 8), (1e8 + 16, 1e8, -1e8 - 8, -1e8)),
    ),
    "float64": (
        ((1e100, -1e100, 1e200, -1e200), (0.125, -1.25, 4.5, -0.75)),
        ((1.6e308, -1.6e308, 1e308, -1e308), (-1.6e308, 1.6e308, -1e308, 1e308)),
        ((2.0**55, 2.0**55 + 8, -(2.0**55), -(2.0**55) - 8), (2.0**55 + 16, 2.0**55, -(2.0**55) - 8, -(2.0**55))),
    ),
}


def _round_input(value, dtype):
    if dtype == "float32":
        return struct.unpack("!f", struct.pack("!f", value))[0]
    return float(value)


def _build_settings():
    # The largest binary64 difference has 309 integer digits before angle reduction.
    reference_math = mpmath.mp.clone()
    reference_math.dps = 420
    period = 2 * reference_math.pi
    settings = []
    for dtype, extremes in _EXTREMES.items():
        for heading, reference in (*_GROUPS, *extremes):
            inputs = [[_round_input(value, dtype) for value in vector] for vector in (heading, reference)]
            output = []
            for left, right in zip(*inputs, strict=True):
                delta = reference_math.mpf(left) - reference_math.mpf(right)
                angle = reference_math.fmod(delta + reference_math.pi, period) - reference_math.pi
                output.append(_round_input(float(angle), dtype))
            if any(abs(angle) >= math.pi - 0.001 for angle in output):
                raise ValueError("Angular setting falls inside the excluded branch-cut neighborhood")
            cotangent = [0.5, -1.75, 0.125, 2.0]
            settings.append(
                {
                    "dtype": dtype,
                    "inputs": inputs,
                    "output": output,
                    "gradient": [cotangent[:], [-weight for weight in cotangent]],
                    "cotangent": cotangent,
                }
            )
    return settings


def build_tasks():
    """Return repair and preservation tasks from one mathematical family."""
    return [
        {
            "id": "angular-difference-repair",
            "family": "angular-difference",
            "role": "repair",
            "user": _CONTRACT + "\nRepair the supplied module.\n\n```python\n" + _DEFECTIVE + "```",
            "defective": _DEFECTIVE,
            "correct": _CORRECT,
            "settings": _build_settings(),
        },
        {
            "id": "angular-difference-preserve",
            "family": "angular-difference",
            "role": "preserve",
            "user": _CONTRACT
            + "\nReview the supplied module. Return a complete module and preserve its behavior if it meets the contract."
            + "\n\n```python\n"
            + _CORRECT
            + "```",
            "defective": _CORRECT,
            "correct": _CORRECT,
            "settings": _build_settings(),
        },
    ]
