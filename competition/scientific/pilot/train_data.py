"""Generate and verify authored PyTorch numerical-repair SFT rows."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

SYSTEM = "Repair the PyTorch numerical kernel. Return only one Python function named solution, with no explanation or Markdown."
SCALES = (0.25, 0.5, 1.0, 2.0)
VARIANT_CONTEXT = (
    "A downstream optimizer differentiates this kernel, including with nonuniform upstream gradients.",
    "The same implementation must handle ordinary inputs and the extremes in the stated domain.",
)


@dataclass(frozen=True)
class Kernel:
    name: str
    contract: str
    dtype_domain: str
    stresses: tuple[float, ...]
    faulty: tuple[str, str]
    stable: str
    reduction: bool = False


KERNELS = (
    Kernel(
        "euclidean_magnitude",
        "distance to a fixed transverse offset, sqrt(u**2 + 1.25**2)",
        "abs(u) <= 1e20",
        (-1e20, -10, -1e-8, 0, 1e-8, 0.75, 30, 1e20),
        ("return torch.sqrt(u * u + 1.5625)", "return (u.square() + 1.25 ** 2) ** 0.5"),
        "return torch.hypot(u, torch.full_like(u, 1.25))",
    ),
    Kernel(
        "small_sqrt_increment",
        "square-root displacement, sqrt(1 + u) - 1",
        "0 <= u <= 1e12",
        (0, 1e-20, 1e-10, 1e-7, 0.01, 0.3, 3, 1e12),
        ("return torch.sqrt(1 + u) - 1", "root = (u + 1).pow(0.5)\nreturn root - 1"),
        "return u / (torch.sqrt(1 + u) + 1)",
    ),
    Kernel(
        "logistic_density",
        "standard logistic density, sigmoid(u) * (1 - sigmoid(u))",
        "abs(u) <= 60",
        (-60, -30, -15, -0.5, -1e-12, 0, 1e-12, 0.5, 15, 30, 60),
        (
            "p = torch.sigmoid(u)\nreturn p * (1 - p)",
            "p = 1 / (1 + torch.exp(-u))\nreturn p - p.square()",
        ),
        "return (0.5 / torch.cosh(0.5 * u)).square()",
    ),
    Kernel(
        "gaussian_survival",
        "upper Gaussian tail in erf coordinates, (1 - erf(u)) / 2",
        "-8 <= u <= 8",
        (-8, -4, -1, 0, 0.75, 3, 4, 6, 8),
        (
            "return 0.5 * (1 - torch.erf(u))",
            "cdf = (1 + torch.erf(u)) / 2\nreturn 1 - cdf",
        ),
        "return 0.5 * torch.erfc(u)",
    ),
    Kernel(
        "hill_response",
        "one-site saturation response, u / (1 + u)",
        "0 <= u <= 1e15",
        (0, 1e-20, 1e-8, 0.5, 1.0, 2, 1e5, 1e9, 1e15),
        ("return u / (1 + u)", "reciprocal = torch.reciprocal(1 + u)\nreturn u * reciprocal"),
        "d = 1 + u\nreturn torch.where(u <= 1, u / d, 1 - d.reciprocal())",
    ),
    Kernel(
        "gamma_log_normalizer",
        "logarithm of the Gamma normalization constant, log(Gamma(u))",
        "0.125 <= u <= 1500",
        (0.125, 0.8, 1, 1.5, 2, 5, 34, 100, 1500),
        (
            "return torch.exp(torch.lgamma(u)).log()",
            "return torch.log(torch.lgamma(u).exp())",
        ),
        "return torch.lgamma(u)",
    ),
    Kernel(
        "sinc_removable_point",
        "sine kernel sin(u) / u continued with value 1 and slope 0 at u = 0",
        "abs(u) <= 4",
        (-4, -1.5, -0.1001, -0.1, -0.0999, -1e-7, -1e-12, 0, 1e-12, 1e-7, 0.0999, 0.1, 0.1001, 1.5, 4),
        (
            "return torch.where(u == 0, torch.ones_like(u), torch.sin(u) / u)",
            "return torch.sin(u) / u",
        ),
        (
            "small = u.abs() < 0.1\n"
            "v = torch.where(small, torch.ones_like(u), u)\n"
            "q = u.square()\n"
            "near = 1 - q * (1 / 6 - q * (1 / 120 - q / 5040))\n"
            "return torch.where(small, near, torch.sin(v) / v)"
        ),
    ),
    Kernel(
        "cauchy_penalty",
        "unit-scale robust Cauchy penalty, log(1 + u**2)",
        "abs(u) <= 1e20",
        (-1e20, -5, -0.99, -1e-10, 0, 1e-10, 0.25, 1, 1e20),
        (
            "return torch.log(1 + u.square())",
            "return torch.log1p(u.square())",
        ),
        (
            "large = u.abs() > 1\n"
            "inside = torch.where(large, torch.zeros_like(u), u)\n"
            "outside = torch.where(large, u.abs(), torch.ones_like(u))\n"
            "return torch.where(large, 2 * outside.log() + torch.log1p(outside.reciprocal().square()), "
            "torch.log1p(inside.square()))"
        ),
    ),
    Kernel(
        "cubic_divided_difference",
        "secant slope (u**3 - 1) / (u - 1) of the cubic, continued through u = 1",
        "-8 <= u <= 8",
        (-8, -1.1, -0.5, 0, 0.999999, 1, 1.000001, 1.5, 8),
        (
            "return (u.pow(3) - 1) / (u - 1)",
            "cube = u * u * u\nreturn torch.where(u == 1, torch.full_like(u, 3), (cube - 1) / (u - 1))",
        ),
        "return u * (u + 1) + 1",
    ),
    Kernel(
        "centered_population_variance",
        "population variance of the vector u with divisor equal to the vector length",
        "a nonempty vector with abs(u) <= 2**21",
        (),
        (
            "return u.square().mean() - u.mean().square()",
            "return u.var(correction=1)",
        ),
        ("delta = u - u[0]\ncentered = delta - delta.mean()\nreturn centered.square().mean()"),
        reduction=True,
    ),
    Kernel(
        "geometric_mean",
        "geometric mean of the vector u",
        "a nonempty vector with 1e-18 <= u <= 1e18",
        (),
        (
            "return u.prod().pow(1 / u.numel())",
            "return torch.exp(torch.log(u.prod()) / u.numel())",
        ),
        "return u.log().mean().exp()",
        reduction=True,
    ),
)


def build_function(body: str, scale: float) -> str:
    scale_source = "u = x" if scale == 1 else f"u = x * {scale}"
    return "\n".join(("def solution(x):", f"    {scale_source}", *("    " + line for line in body.splitlines())))


def build_rows() -> list[dict]:
    """Return deterministic examples with stable source and distinct training families."""
    rows = []
    for kernel in KERNELS:
        for scale_index, scale in enumerate(SCALES):
            target = build_function(kernel.stable, scale)
            for variant, body in enumerate(kernel.faulty):
                rows.append(build_row(kernel, scale, f"{scale_index}-{variant}", body, target, variant))
            if scale_index in (1, 3):
                rows.append(build_row(kernel, scale, f"{scale_index}-keep", kernel.stable, target, scale_index // 2))
    return rows


def build_row(kernel: Kernel, scale: float, suffix: str, body: str, target: str, style: int) -> dict:
    input_shape = "a nonempty one-dimensional tensor" if kernel.reduction else "a scalar or arbitrary-shaped tensor"
    result_shape = "a scalar" if kernel.reduction else "the shape of x"
    source = build_function(body, scale)
    user = (
        f"Implement {kernel.contract}, where u = {scale} * x and the allowed domain is {kernel.dtype_domain}. "
        f"The input x is {input_shape} of dtype float32 or float64. Return {result_shape} "
        "in the same dtype and device, with mathematically correct first derivatives with respect to x. "
        f"{VARIANT_CONTEXT[style]} If the implementation is already correct, keep it. "
        "The name torch is available. Supply one def solution(x).\n\n"
        f"{source}"
    )
    return {
        "id": f"{kernel.name}-{suffix}",
        "family": kernel.name,
        "kind": "preservation" if source == target else "repair",
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": target},
        ],
        "provenance": "original synthetic PyTorch kernel with an analytic specification and authored target",
    }


def oracle(mp, name: str, values: list, scale: float, reduction: bool):
    scaled = [v * scale for v in values]
    if not reduction:
        expressions = {
            "euclidean_magnitude": lambda u: mp.sqrt(u**2 + mp.mpf("1.5625")),
            "small_sqrt_increment": lambda u: mp.sqrt(1 + u) - 1,
            "logistic_density": lambda u: mp.exp(u) / (1 + mp.exp(u)) ** 2,
            "gaussian_survival": lambda u: (1 - mp.erf(u)) / 2,
            "hill_response": lambda u: u / (1 + u),
            "gamma_log_normalizer": lambda u: mp.log(mp.gamma(u)),
            "sinc_removable_point": mp.sinc,
            "cauchy_penalty": lambda u: mp.log(1 + u**2),
            "cubic_divided_difference": lambda u: (u**3 - 1) / (u - 1) if u != 1 else mp.mpf(3),
        }
        expression = expressions[name]
        return [expression(u) for u in scaled], [scale * mp.diff(expression, u) for u in scaled]
    if name == "centered_population_variance":
        mean = mp.fsum(scaled) / len(scaled)
        n = len(scaled)
        return [mp.fsum((v - mean) ** 2 for v in scaled) / n], [2 * scale * (v - mean) / n for v in scaled]
    mean = mp.root(mp.fprod(scaled), len(scaled))
    return [mean], [scale * mean / (len(scaled) * v) for v in scaled]


def input_cases(kernel: Kernel) -> list[tuple[float, ...]]:
    if kernel.name == "centered_population_variance":
        return [(3, 3, 3), (1, 2, 4), (1048576, 1048576.125, 1048576.5, 1048577)]
    if kernel.name == "geometric_mean":
        return [(1.5,), (1, 2, 4), (1e-18, 1e-18, 1e-17, 1e-16), (1e16, 1e17, 1e18), (1e-18, 1, 1e18)]
    return [kernel.stresses, *[(point,) for point in kernel.stresses]]


def check_function(torch, function, kernel: Kernel, x, expected_values, expected_grads):
    y = function(x)
    assert y.shape == (torch.Size() if kernel.reduction else x.shape), "wrong forward shape"
    assert y.dtype == x.dtype and y.device == x.device, "wrong forward dtype or device"
    rtol = 3e-4 if x.dtype == torch.float32 else 2e-6
    atol = 0.0
    torch.testing.assert_close(y, expected_values, rtol=rtol, atol=atol)
    grad = torch.autograd.grad(y, x, torch.ones_like(y), retain_graph=True)[0]
    torch.testing.assert_close(grad, expected_grads, rtol=rtol, atol=atol)
    weight = torch.tensor(-0.625, dtype=x.dtype)
    if y.ndim:
        weight = torch.linspace(-0.625, 1.5, y.numel(), dtype=x.dtype).reshape(y.shape)
    vjp = torch.autograd.grad(y, x, weight)[0]
    torch.testing.assert_close(vjp, expected_grads * weight, rtol=rtol, atol=atol)


def verify_rows() -> dict:
    """Check every authored target and require one rejection for each faulty source."""
    import mpmath as mp  # noqa: PLC0415 - only needed for author verification
    import torch  # noqa: PLC0415 - only needed for author verification

    correct_checks = 0
    rejected_sources = 0
    with mp.workdps(100):
        for kernel in KERNELS:
            for scale in SCALES:
                programs = {}
                for body in (kernel.stable, *kernel.faulty):
                    source = build_function(body, scale)
                    namespace = {"torch": torch}
                    exec(compile(source, f"<authored {kernel.name}>", "exec"), namespace)
                    programs[body] = namespace["solution"]
                rejected = set()
                for dtype in (torch.float32, torch.float64):
                    for data in input_cases(kernel):
                        x = torch.tensor([v / scale for v in data], dtype=dtype)
                        raw = [mp.mpf(v) for v in x.tolist()]
                        values, grads = oracle(mp, kernel.name, raw, scale, kernel.reduction)
                        expected_y = torch.tensor([float(v) for v in values], dtype=dtype)
                        expected_grad = torch.tensor([float(v) for v in grads], dtype=dtype)
                        if kernel.reduction:
                            expected_y = expected_y.squeeze(0)
                        elif len(data) == 1:
                            x = x.squeeze(0)
                            expected_y = expected_y.squeeze(0)
                            expected_grad = expected_grad.squeeze(0)
                        x.requires_grad_()
                        try:
                            check_function(torch, programs[kernel.stable], kernel, x, expected_y, expected_grad)
                        except (AssertionError, RuntimeError) as error:
                            raise ValueError(f"Invalid target {kernel.name}, {scale=}, {dtype=}, {data=}") from error
                        correct_checks += 1
                        for body in kernel.faulty:
                            try:
                                check_function(torch, programs[body], kernel, x, expected_y, expected_grad)
                            except (AssertionError, RuntimeError):
                                rejected.add(body)
                if rejected != set(kernel.faulty):
                    raise ValueError(f"Weak verifier for {kernel.name}, {scale=}: {set(kernel.faulty) - rejected}")
                rejected_sources += len(rejected)

    return {
        "torch": torch.__version__,
        "mpmath": mp.__version__,
        "target_checks": correct_checks,
        "faulty_sources_rejected": rejected_sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not (args.out or args.verify):
        parser.error("Supply --out, --verify, or both")
    rows = build_rows()
    data = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)
    report = {
        "rows": len(rows),
        "families": sorted({row["family"] for row in rows}),
        "preservation_rows": sum(row["kind"] == "preservation" for row in rows),
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    if args.verify:
        report.update(verify_rows())
    if args.out:
        with args.out.open("xb") as output:
            output.write(data)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
