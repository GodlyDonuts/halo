"""Score straight-line PyTorch kernels against frozen forward and VJP targets."""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import torch

from competition.scientific.pilot import angular, development

TORCH_CALLS = frozenset(
    [
        "abs",
        "acos",
        "acosh",
        "add",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "clamp",
        "clamp_max",
        "clamp_min",
        "cos",
        "cosh",
        "div",
        "exp",
        "exp2",
        "expm1",
        "hypot",
        "log",
        "log10",
        "log1p",
        "log2",
        "logaddexp",
        "logaddexp2",
        "maximum",
        "minimum",
        "mul",
        "neg",
        "ones_like",
        "pow",
        "reciprocal",
        "remainder",
        "rsqrt",
        "sign",
        "sin",
        "sinh",
        "sqrt",
        "square",
        "sub",
        "tan",
        "tanh",
        "true_divide",
        "where",
        "zeros_like",
    ]
)
TENSOR_CALLS = TORCH_CALLS | frozenset({"to", "type_as", "float", "double"})
NODES = (
    ast.Module,
    ast.Import,
    ast.alias,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.Return,
    ast.Name,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Attribute,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Load,
    ast.Store,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Invert,
    ast.BitAnd,
    ast.BitOr,
    ast.And,
    ast.Or,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)
TORCH_CONSTANTS = frozenset({"pi", "float32", "float64"})
BUILTINS = {"__import__": __import__}


def build_dev_tasks():
    return development.build_tasks() + angular.build_tasks()


def candidate_function(content, arity):
    """Accept one bounded, straight-line definition with restricted calls."""
    match = re.fullmatch(r"\s*```python[ \t]*\n(.*?)\n```\s*", content, re.DOTALL)
    source = match[1] if match else content
    if len(source) > 8192:
        raise ValueError("Kernel exceeds the source cap")
    module = ast.parse(source.strip())
    if len(module.body) == 2 and isinstance(module.body[0], ast.Import):
        if [(el.name, el.asname) for el in module.body[0].names] != [("torch", None)]:
            raise ValueError("Only an unaliased import torch is allowed")
        module.body.pop(0)
    if len(module.body) != 1 or not isinstance(function := module.body[0], ast.FunctionDef):
        raise ValueError("Return exactly one function")
    args = function.args
    if (
        function.name != "solution"
        or len(args.args) != arity
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or function.decorator_list
        or function.returns
        or getattr(function, "type_params", ())
        or any(arg.annotation for arg in args.args)
    ):
        raise ValueError("Function signature does not match the required unannotated tensor arguments")
    if (
        len(function.body) > 28
        or not isinstance(function.body[-1], ast.Return)
        or any(not isinstance(statement, ast.Assign) for statement in function.body[:-1])
    ):
        raise ValueError("Use at most 27 tensor assignments then one return")
    nodes = list(ast.walk(module))
    if len(nodes) > 550:
        raise ValueError("Kernel exceeds the expression cap")
    call_targets = {node.func for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if not isinstance(node, NODES):
            raise ValueError(f"Unsupported expression {type(node).__name__}")
        if isinstance(node, ast.Name) and (
            node.id.startswith("_") or (isinstance(node.ctx, ast.Store) and node.id in ("torch", *BUILTINS))
        ):
            raise ValueError("Restricted name")
        if isinstance(node, ast.arg) and (node.arg.startswith("_") or node.arg in ("torch", *BUILTINS)):
            raise ValueError("Restricted argument")
        if isinstance(node, ast.Assign) and any(
            not isinstance(target, (ast.Name, ast.Tuple, ast.List)) for target in node.targets
        ):
            raise ValueError("Assignments must use local names")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Attribute)):
            raise ValueError("Only listed Torch operations and tensor methods may be called")
        if isinstance(node, ast.Attribute):
            is_torch = isinstance(node.value, ast.Name) and node.value.id == "torch"
            allowed = (
                (TORCH_CALLS if is_torch else TENSOR_CALLS)
                if node in call_targets
                else (TORCH_CONSTANTS if is_torch else {"dtype", "shape", "ndim"})
            )
            if node.attr not in allowed:
                raise ValueError(f"Operation {node.attr} is outside the kernel contract")
        if isinstance(node, ast.Constant) and (
            type(node.value) not in (bool, int, float, type(None))
            or (type(node.value) is int and abs(node.value) > 10**9)
        ):
            raise ValueError("Kernel literals must be bounded integers, floats or booleans")
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and not (
                isinstance(node.right, ast.Constant)
                and type(node.right.value) in (int, float)
                and abs(node.right.value) <= 8
            )
        ):
            raise ValueError("Power requires a small literal exponent")
        if isinstance(node, ast.keyword) and node.arg not in {"dim", "min", "max", "dtype", "keepdim"}:
            raise ValueError("Unsupported tensor keyword")
    environment = {"torch": torch, "__builtins__": BUILTINS}
    exec(compile(module, "<candidate>", "exec", dont_inherit=True), environment)
    return environment["solution"]


def close(actual, expected, dtype):
    if not isinstance(actual, torch.Tensor) or actual.shape != expected.shape or actual.dtype != dtype:
        return False
    rtol, atol_at_zero = (8e-5, 5e-7) if dtype == torch.float32 else (3e-10, 1e-12)
    difference = (actual.detach() - expected).abs()
    acceptance = torch.where(expected == 0, atol_at_zero, expected.abs() * rtol)
    return bool(torch.isfinite(actual).all() and (difference <= acceptance).all())


def score_candidate(content, task):
    try:
        solution = candidate_function(content, len(task["settings"][0]["inputs"]))
    except (ValueError, SyntaxError, TypeError) as error:
        return {"valid": False, "pass": False, "error": str(error), "settings": []}
    rows = []
    for raw in task["settings"]:
        dtype = getattr(torch, raw["dtype"])
        inputs = tuple(torch.tensor(value, dtype=dtype, requires_grad=True) for value in raw["inputs"])
        sample = {"dtype": raw["dtype"], "forward": False, "vjp": False}
        try:
            result = solution(*inputs)
            sample["forward"] = close(result, torch.tensor(raw["output"], dtype=dtype), dtype)
            if isinstance(result, torch.Tensor) and result.shape == (len(raw["cotangent"]),):
                gradients = torch.autograd.grad(result, inputs, torch.tensor(raw["cotangent"], dtype=dtype))
                sample["vjp"] = all(
                    close(grad, torch.tensor(want, dtype=dtype), dtype)
                    for grad, want in zip(gradients, raw["gradient"], strict=True)
                )
        except (ArithmeticError, RuntimeError, TypeError, ValueError, NameError, AttributeError, IndexError) as error:
            sample["error"] = str(error)
        sample["pass"] = sample["forward"] and sample["vjp"]
        rows.append(sample)
    return {"valid": True, "pass": all(row["pass"] for row in rows), "settings": rows}


def verify_controls(tasks):
    report = {}
    for task in tasks:
        correct = score_candidate(task["correct"], task)
        source = score_candidate(task["defective"], task)
        if not correct["pass"] or not source["valid"] or source["pass"] != (task["role"] == "preserve"):
            raise ValueError(f"Invalid scorer controls for {task['id']}: {correct}, {source}")
        report[task["id"]] = {"correct": correct, "supplied": source}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    tasks = build_dev_tasks()
    report = verify_controls(tasks)
    args.freeze.mkdir()
    (args.freeze / "development.json").write_text(json.dumps(tasks, indent=2, allow_nan=False) + "\n")
    (args.freeze / "controls.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for task_id, record in report.items():
        status = ", ".join(
            f"{name}={sum(row['pass'] for row in result['settings'])}/{len(result['settings'])}"
            for name, result in record.items()
        )
        sys.stdout.write(f"{task_id} {status}\n")


if __name__ == "__main__":
    main()
