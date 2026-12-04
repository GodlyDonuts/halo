"""Generate a train-only challenger split of verified scientific PyTorch repairs."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from competition.scientific.pilot.train_data import KERNELS as PILOT_KERNELS
from competition.scientific.pilot.train_data import SCALES, SYSTEM, VARIANT_CONTEXT, build_function


@dataclass(frozen=True)
class Family:
    name: str
    task: str
    inputs: str
    outputs: str
    cases: tuple[tuple[float, ...], ...]
    faults: tuple[str, str]
    repair: str
    output_form: str = "scalar"


FAMILIES = (
    Family(
        "scaled_bessel_normalizer",
        "Compute exp(-u) times the modified Bessel function I0(u), the scaled circular-distribution normalizer. "
        "At zero use the right derivative of this expression.",
        "a scalar or arbitrary-shaped tensor with 0 <= u <= 500",
        "a tensor with the shape of x",
        ((0,), (0.125,), (4,), (100,), (500,), (0, 1e-6, 0.125, 4, 23, 100, 500)),
        (
            "return torch.special.i0(u) * torch.exp(-u)",
            "return (torch.special.i0(u).log() - u).exp()",
        ),
        "return torch.where(u == 0, 1 - u, torch.special.i0e(u))",
        "elementwise",
    ),
    Family(
        "chebyshev_closed_interval",
        "Evaluate the fifth Chebyshev basis function T5(u) for a polynomial approximation. "
        "The endpoint derivatives are the derivatives of the polynomial.",
        "a scalar or arbitrary-shaped tensor with -1 <= u <= 1",
        "a tensor with the shape of x",
        ((-1,), (1,), (-0.999999, -0.75, -0.5, -0.125, 0, 0.25, 0.5, 0.75, 0.999999)),
        (
            "return torch.cos(5 * torch.acos(u))",
            "a = torch.acos(u.clamp(-0.9999, 0.9999))\nreturn torch.cos(5 * a)",
        ),
        "q = u.square()\nreturn u * (q * (16 * q - 20) + 5)",
        "elementwise",
    ),
    Family(
        "common_mode_measurement_sum",
        "Recover the sum of three signed measurements. The first and third measurements nearly cancel; "
        "the middle measurement may be too small to survive addition to either one alone.",
        "a length-three vector with abs(u[i]) <= 1e20, opposite-sign outer entries, "
        "outer magnitudes within a factor of two, and middle magnitude no larger than either outer magnitude",
        "a scalar",
        ((1e20, 1, -1e20), (-1e20, -2, 1e20), (128, 0.125, -120), (0.5, 0.125, -0.75)),
        (
            "return (u[0] + u[1]) + u[2]",
            "return u[0] + (u[1] + u[2])",
        ),
        "return (u[0] + u[2]) + u[1]",
    ),
    Family(
        "periodic_signal_roughness",
        "Compute the mean squared difference between each periodic signal sample and its predecessor. "
        "The last sample precedes the first sample, and the denominator is the full sample count.",
        "a vector of length 2 through 128 with abs(u[i]) <= 1e12",
        "a scalar",
        ((1, 3), (4, 4, 4), (1, 0, -3, 1), (0, 1, -2, 3, 1), (1048576, 1048576.125, 1048575, 1048576)),
        (
            "return (u[1:] - u[:-1]).square().mean()",
            "d = u - torch.roll(u, 1)\nreturn d.square().sum() / (u.numel() - 1)",
        ),
        "return (u - torch.roll(u, 1)).square().mean()",
    ),
    Family(
        "repeated_region_accumulation",
        "Aggregate six sensor contributions into three region totals by summing all contributions assigned "
        "to each region. The fixed region assignments are [0, 2, 0, 1, 2, 0] in sensor order.",
        "a length-six vector of quantized sensor readings with each u[i] a multiple of 0.125 and abs(u[i]) <= 2**19",
        "a length-three vector",
        (
            (1, 0.5, 3, -2, 0.25, 4),
            (-20, 13, -8, 11, -4, 18),
            (1048576 / 2, -32, -1048576 / 2, 0.5, 64, 1),
            (0, 0, 0, 0, 0, 0),
        ),
        (
            "return torch.stack((u[5], u[3], u[4]))",
            "return torch.stack(((u[0] + u[2] + u[5]) / 3, u[3], (u[1] + u[4]) / 2))",
        ),
        (
            "regions = torch.tensor([0, 2, 0, 1, 2, 0], device=u.device)\n"
            "return u.new_zeros(3).scatter_add(0, regions, u)"
        ),
        "regions",
    ),
    Family(
        "gibbs_weighted_observable",
        "Compute the thermal expectation of the fixed observable [-2, 1, 4, -3] under state weights "
        "proportional to exp(u). The expectation and its derivatives must survive a large common shift of u.",
        "a length-four vector with abs(u[i]) <= 1000 and max(u) - min(u) <= 8",
        "a scalar",
        (
            (-1, 0, 2, 3),
            (0, 0, 0, 0),
            (980, 981, 983, 984),
            (-984, -983, -981, -980),
            (990, 998, 991, 992),
        ),
        (
            "v = u.new_tensor([-2, 1, 4, -3])\np = u.exp()\nreturn (v * p).sum() / p.sum()",
            "v = u.new_tensor([-2, 1, 4, -3])\np = u.clamp(-80, 80).softmax(dim=0)\nreturn (v * p).sum()",
        ),
        "v = u.new_tensor([-2, 1, 4, -3])\nreturn (v * u.softmax(dim=0)).sum()",
    ),
)


def build_row(family: Family, scale: float, suffix: str, body: str, style: int) -> dict:
    source = build_function(body, scale)
    target = build_function(family.repair, scale)
    user = (
        f"{family.task} Write the operation in terms of u = {scale} * x. "
        f"The input x is {family.inputs}. The input uses float32 or float64. Return {family.outputs} "
        "in the same dtype and device, with correct first derivatives with respect to x. "
        f"{VARIANT_CONTEXT[style]} If the implementation is already correct, keep it. "
        "The name torch is available. Supply one def solution(x).\n\n"
        f"{source}"
    )
    return {
        "id": f"{family.name}-{suffix}",
        "family": family.name,
        "kind": "preservation" if body == family.repair else "repair",
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": target},
        ],
        "provenance": "original application-inspired numerical kernel; authored source and independent reference",
    }


def build_rows() -> list[dict]:
    if {family.name for family in FAMILIES} & {family.name for family in PILOT_KERNELS}:
        raise ValueError("A challenger family conflicts with the frozen pilot")
    rows = []
    for family in FAMILIES:
        for index, scale in enumerate(SCALES):
            for variant, body in enumerate(family.faults):
                rows.append(build_row(family, scale, f"{index}-{variant}", body, variant))
            if index in (1, 3):
                rows.append(build_row(family, scale, f"{index}-keep", family.repair, index // 2))
    return rows


def oracle(mp, family: Family, u: list):
    """Return high-precision values and Jacobian rows before input scaling."""
    name = family.name
    if name in ("scaled_bessel_normalizer", "chebyshev_closed_interval"):
        if name == "scaled_bessel_normalizer":
            y = [mp.exp(-v) * mp.besseli(0, v) for v in u]
            slopes = [mp.exp(-v) * (mp.besseli(1, v) - mp.besseli(0, v)) for v in u]
        else:
            y = [mp.chebyt(5, v) for v in u]
            slopes = [5 * mp.chebyu(4, v) for v in u]
        return y, [[slope if i == j else 0 for j in range(len(u))] for i, slope in enumerate(slopes)]
    if name == "common_mode_measurement_sum":
        return [mp.fsum(u)], [[1, 1, 1]]
    if name == "periodic_signal_roughness":
        n = len(u)
        y = mp.fsum((u[j] - u[j - 1]) ** 2 for j in range(n)) / n
        slopes = [2 * (2 * v - u[j - 1] - u[(j + 1) % n]) / n for j, v in enumerate(u)]
        return [y], [slopes]
    if name == "repeated_region_accumulation":
        assignments = (0, 2, 0, 1, 2, 0)
        y = [mp.fsum(v for v, code in zip(u, assignments, strict=True) if code == region) for region in range(3)]
        return y, [[int(code == region) for code in assignments] for region in range(3)]
    if name == "gibbs_weighted_observable":
        values = (-2, 1, 4, -3)
        weights = [mp.exp(v) for v in u]
        total = mp.fsum(weights)
        mean = mp.fsum(v * w for v, w in zip(values, weights, strict=True)) / total
        return [mean], [[w * (v - mean) / total for v, w in zip(values, weights, strict=True)]]
    raise ValueError(f"Missing independent oracle for {name}")


def check_case(torch, mp, family: Family, function, x, scale: float, expected, jacobian) -> None:
    y = function(x)
    expected_shape = {"scalar": (), "elementwise": x.shape, "regions": (3,)}[family.output_form]
    if y.shape != expected_shape or y.dtype != x.dtype or y.device != x.device:
        raise AssertionError("Wrong output shape, dtype, or device")
    rtol = 3e-4 if x.dtype == torch.float32 else 2e-6
    expected_y = x.new_tensor([float(v) for v in expected]).reshape(expected_shape)
    torch.testing.assert_close(y, expected_y, rtol=rtol, atol=0.0)
    probe = (-0.75, 0.5, 1.25, -1.5, 0.875)
    for weights, retain in (([1] * y.numel(), True), ([probe[i % len(probe)] for i in range(y.numel())], False)):
        upstream = x.new_tensor(weights).reshape(expected_shape)
        actual = torch.autograd.grad(y, x, upstream, retain_graph=retain)[0]
        expected_vjp = [
            scale * mp.fsum(w * slope for w, slope in zip(weights, column, strict=True))
            for column in zip(*jacobian, strict=True)
        ]
        torch.testing.assert_close(
            actual, x.new_tensor([float(v) for v in expected_vjp]).reshape(x.shape), rtol=rtol, atol=0.0
        )


def verify_rows() -> dict:
    """Verify each target and require rejection for both defective implementations at each scale."""
    import mpmath as mp  # noqa: PLC0415 - author verification only
    import torch  # noqa: PLC0415 - author verification only

    torch.set_num_threads(1)
    reports = {}
    with mp.workdps(100):
        for family in FAMILIES:
            correct = rejected_count = 0
            for scale in SCALES:
                functions = {}
                for body in (family.repair, *family.faults):
                    namespace = {"torch": torch}
                    exec(compile(build_function(body, scale), f"<authored {family.name}>", "exec"), namespace)
                    functions[body] = namespace["solution"]
                rejected = set()
                for dtype in (torch.float32, torch.float64):
                    for case in family.cases:
                        x = torch.tensor([v / scale for v in case], dtype=dtype)
                        rounded = [mp.mpf(v) * scale for v in x.tolist()]
                        expected, jacobian = oracle(mp, family, rounded)
                        if family.output_form == "elementwise" and len(case) == 1:
                            x = x.squeeze(0)
                        x.requires_grad_()
                        try:
                            check_case(torch, mp, family, functions[family.repair], x, scale, expected, jacobian)
                        except (AssertionError, RuntimeError) as error:
                            raise ValueError(f"Bad target {family.name}, {dtype=}, {scale=}, {case=}") from error
                        correct += 1
                        for body in family.faults:
                            try:
                                check_case(torch, mp, family, functions[body], x, scale, expected, jacobian)
                            except (AssertionError, RuntimeError):
                                rejected.add(body)
                if rejected != set(family.faults):
                    raise ValueError(f"Weak negative controls in {family.name}, {scale=}")
                rejected_count += len(rejected)
            reports[family.name] = {"target_checks": correct, "faulty_sources_rejected": rejected_count}
    return {
        "torch": torch.__version__,
        "mpmath": mp.__version__,
        "target_checks": sum(family["target_checks"] for family in reports.values()),
        "faulty_sources_rejected": sum(family["faulty_sources_rejected"] for family in reports.values()),
        "verification_by_family": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not (args.out or args.verify):
        parser.error("Supply --out, --verify, or both")
    rows = build_rows()
    raw = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)
    report = {
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(rows),
        "families": sorted({row["family"] for row in rows}),
        "preservation_rows": sum(row["kind"] == "preservation" for row in rows),
    }
    if args.verify:
        report.update(verify_rows())
    if args.out:
        with args.out.open("xb") as stream:
            stream.write(raw)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
