"""Development tasks with independent decimal values and analytic VJPs."""

import struct
from decimal import Decimal, localcontext


def round_input(value, dtype):
    if dtype == "float32":
        return struct.unpack("f", struct.pack("f", value))[0]
    return float(value)


def log_sub_exp(x, y):
    ratio = (y - x).exp()
    return x + (1 - ratio).ln(), (1 / (1 - ratio), -ratio / (1 - ratio))


def asinh_difference(x, y):
    def asinh(z):
        magnitude = abs(z)
        return (magnitude + (1 + magnitude * magnitude).sqrt()).ln().copy_sign(z)

    return asinh(x) - asinh(y), (1 / (1 + x * x).sqrt(), -1 / (1 + y * y).sqrt())


def build_setting(dtype, pairs, reference):
    values = [[round_input(el, dtype) for el in pair] for pair in pairs]
    cotangent = [0.5, -1.25, 2.0, -0.75]
    with localcontext() as context:
        context.prec = 100
        results = [reference(*(Decimal.from_float(el) for el in pair)) for pair in values]
    return {
        "dtype": dtype,
        "inputs": [list(column) for column in zip(*values, strict=True)],
        "output": [float(result) for result, _ in results],
        "gradient": [
            [float(gradient[index]) * w for (_, gradient), w in zip(results, cotangent, strict=True)]
            for index in range(2)
        ],
        "cotangent": cotangent,
    }


def build_pair(family, specification, defective, correct, panels, reference):
    settings = [
        build_setting(dtype, inputs, reference)
        for dtype, panels_for_dtype in panels.items()
        for inputs in panels_for_dtype
    ]
    tasks = []
    for role, source in (("repair", defective), ("preserve", correct)):
        user = (
            "Return one short Python function named solution. torch is already imported. Use straight-line "
            "tensor operations and ordinary PyTorch autograd. Preserve input dtype and vector shape. "
            "The forward values and gradients with respect to both inputs must remain accurate on the stated domain. "
            "Keep the function if it already satisfies the contract.\n\n"
            f"{specification}\n\n{source}"
        )
        tasks.append(
            {
                "id": f"{family}-{role}",
                "family": family,
                "role": role,
                "user": user,
                "defective": source,
                "correct": correct,
                "settings": settings,
            }
        )
    return tasks


def build_tasks():
    log_panels = {
        "float32": [
            [(100.0, 99.5), (-100.0, -101.0), (3.0, 2.999999), (-2.0, -20.0)],
            [(0.0, -1e-8), (15.0, 14.99999), (-17.0, -18.0), (2.0, 1.75)],
        ],
        "float64": [
            [(730.0, 729.5), (-745.0, -745.25), (5.0, 4.99999999999), (-2.0, -30.0)],
            [(0.0, -1e-16), (1050.0, 1049.9999), (-1200.0, -1203.0), (2.0, -1.0)],
        ],
    }
    log_tasks = build_pair(
        "log-exponential-difference",
        "For finite x > y with x-y <= 40, compute the real logarithm of exp(x) minus exp(y).",
        "def solution(x, y):\n    return torch.log(torch.exp(x) - torch.exp(y))",
        "def solution(x, y):\n"
        "    delta = y - x\n"
        "    close = torch.log(-torch.expm1(torch.clamp_min(delta, -0.7)))\n"
        "    far = torch.log1p(-torch.exp(torch.clamp_max(delta, -0.7)))\n"
        "    return x + torch.where(delta > -0.7, close, far)",
        log_panels,
        log_sub_exp,
    )
    asinh_panels = {
        "float32": [
            [(0.0, 2.0), (1e20, 0.0), (-1e30, 5e28), (1e-7, -3e-7)],
            [(-3.0, -1.0), (1e34, -1e32), (-1e32, -3e32), (-1e20, -2.0)],
        ],
        "float64": [
            [(0.0, 2.0), (1e160, 0.0), (-1e200, 5e198), (1e-11, -3e-11)],
            [(-3.0, -1.0), (1e300, -1e298), (-1e298, -3e298), (-1e160, -2.0)],
        ],
    }
    asinh_tasks = build_pair(
        "asinh-residual",
        "Compute asinh(x) - asinh(y), a residual used after inverse-hyperbolic-sine scaling. "
        "Inputs can be zero or have either sign. For two same-sign inputs with both magnitudes above one, "
        "the larger magnitude is at least twice the smaller. The required maximum magnitude is 1e34 "
        "for float32 and 1e300 for float64.",
        "def solution(x, y):\n    return torch.asinh(x) - torch.asinh(y)",
        "def solution(x, y):\n"
        "    x_large = torch.abs(x) > 1\n"
        "    y_large = torch.abs(y) > 1\n"
        "    abs_x = torch.where(x_large, torch.abs(x), 1.0)\n"
        "    abs_y = torch.where(y_large, torch.abs(y), 1.0)\n"
        "    x_tail = torch.log(abs_x) + torch.log1p(torch.sqrt(1 + (1 / abs_x) ** 2))\n"
        "    y_tail = torch.log(abs_y) + torch.log1p(torch.sqrt(1 + (1 / abs_y) ** 2))\n"
        "    x_value = torch.where(x_large, torch.sign(x) * x_tail, torch.asinh(torch.where(x_large, 0.0, x)))\n"
        "    y_value = torch.where(y_large, torch.sign(y) * y_tail, torch.asinh(torch.where(y_large, 0.0, y)))\n"
        "    return x_value - y_value",
        asinh_panels,
        asinh_difference,
    )
    return log_tasks + asinh_tasks
