"""Author and independently verify tensor-contraction SFT examples."""

import argparse
import hashlib
import itertools
import json
import math
import string
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SYSTEM = (
    "Return only one explicit torch.einsum equation, with -> and inputs in the listed order. "
    "Assign distinct indices to independent coordinates even when they have the same physical name or extent. "
    "An index links only coordinates that the operation pairs. Repeating an index within one input takes its diagonal. "
    "Check which indices are summed and put the surviving indices in the requested output order. "
    "Do not add transposes, scalar factors, code fences, or commentary."
)
LAYOUTS_PER_FAMILY = 20
DATA_SHA256 = "0cedaf0fb5474347774828cbabd0bc85395db5fadc5ac2c2716f08f665145895"


@dataclass(frozen=True)
class Workload:
    family: str
    operands: tuple[tuple[str, str], ...]
    output: str
    names: str
    operation: str
    reference: Callable
    equal_extents: tuple[str, ...] = ()

    def labels(self):
        axes = sorted(set("".join(group for _, group in self.operands)))
        return dict(zip(axes, self.names.split("|"), strict=True))

    def extent_groups(self):
        tied = {axis: group[0] for group in self.equal_extents for axis in group}
        return {axis: tied.get(axis, axis) for axis in self.labels()}


def indexed(extents, output, summed, term):
    active = itertools.product(*(range(extents[axis]) for axis in output))
    reduced = tuple(itertools.product(*(range(extents[axis]) for axis in summed)))
    return [math.fsum(float(term(*position, *inside)) for inside in reduced) for position in active]


def _volume_resample(sizes, data):
    u, xr, yr, zr = data
    return indexed(sizes, "nabc", "xyz", lambda n, a, b, c, x, y, z: u[n, x, y, z] * xr[a, x] * yr[b, y] * zr[c, z])


def _monthly_activity(sizes, data):
    memberships, metrics = data
    return indexed(sizes, "krm", "e", lambda k, r, m, e: memberships[e, r, m] * metrics[e, k, m])


def _coupled_self_noise(sizes, data):
    first, second, coupling = data
    return indexed(sizes, "", "ij", lambda i, j: first[i, i] * second[j, j] * coupling[i, j])


def _calibrated_dual_mode_trace(sizes, data):
    samples, response = data
    return indexed(sizes, "bp", "qik", lambda b, p, q, i, k: samples[b, q, i, q, k] * response[p, k])


def _recirculation_flux(sizes, data):
    first, second, third = data
    return indexed(sizes, "", "ijk", lambda i, j, k: first[i, j] * second[j, k] * third[k, i])


def _wave_mixing(sizes, data):
    first, second, mixer, coherence = data
    return indexed(
        sizes,
        "l",
        "pqnm",
        lambda channel, p, q, n, m: first[p, n] * second[q, m] * mixer[channel, p, q] * coherence[n, m],
    )


def _wall_exchange(sizes, data):
    inflow, outflow, transfer, probabilities = data
    return indexed(
        sizes,
        "bt",
        "ijw",
        lambda b, t, i, j, w: inflow[b, t, i] * outflow[b, t, j] * transfer[w, i, j] * probabilities[b, w],
    )


def _ensemble_alignment(sizes, data):
    first, second, modal, regional = data
    return indexed(
        sizes, "", "aijst", lambda a, i, j, s, t: first[i, a, s] * second[j, a, t] * modal[s, t] * regional[i, j]
    )


def _harmonic_window_power(sizes, data):
    first, second, window = data
    return indexed(
        sizes, "qlb", "m", lambda q, degree, b, m: first[degree, b, m] * second[degree, b, m] * window[q, m]
    )


def _paired_cumulant(sizes, data):
    cumulant, horizontal, vertical = data
    return indexed(sizes, "cd", "ab", lambda c, d, a, b: cumulant[a, a, b, b] * horizontal[a, c] * vertical[b, d])


def _joint_charge_readout(sizes, data):
    run_response, charge, readings = data
    return indexed(
        sizes, "ac", "rkpq", lambda a, c, r, k, p, q: run_response[r, a, c, k] * charge[p, q] * readings[k, r, p, q]
    )


def _tensor_network_boundary(sizes, data):
    left, bridge_left, bridge_right, right = data
    return indexed(
        sizes,
        "ij",
        "absct",
        lambda i, j, a, b, s, c, t: left[i, a, s] * bridge_left[a, s, b] * bridge_right[b, t, c] * right[t, c, j],
    )


def _paired_patch_score(sizes, data):
    left, right, left_transfer, right_transfer, encounter = data
    return indexed(
        sizes,
        "nt",
        "pqrs",
        lambda n, t, p, q, r, s: (
            left[p, n] * right[q, n] * left_transfer[t, p, r] * right_transfer[t, q, s] * encounter[t, r, s]
        ),
    )


def _clock_closure_channels(sizes, data):
    meeting, first_link, second_link, third_link, gains = data
    return indexed(
        sizes,
        "d",
        "abc",
        lambda d, a, b, c: meeting[a, b, c] * first_link[a, b] * second_link[b, c] * third_link[c, a] * gains[d],
    )


WORKLOADS = (
    Workload(
        "separable-volume-resampling",
        (("volume", "nxyz"), ("radial", "ax"), ("vertical", "by"), ("depth", "cz")),
        "nabc",
        "radial output bin|vertical output bin|depth output bin|realization|radial source coordinate|vertical source coordinate|depth source coordinate",
        "For each realization apply a separable response along the three source coordinates. Sum over all source coordinates after weighting each by the response of its own output bin. Keep the full volume of output bins for each realization.",
        _volume_resample,
        ("xyz",),
    ),
    Workload(
        "monthly-regional-exposure",
        (("membership", "erm"), ("measurement", "ekm")),
        "krm",
        "participant|activity metric|month|region",
        "Within each month, accumulate each activity metric for each region by weighting the participant's measurement by the participant's matching regional membership weight for that same month. There is no cross-month mixing or normalization.",
        _monthly_activity,
    ),
    Workload(
        "coupled-detector-self-noise",
        (("first_noise", "ii"), ("second_noise", "jj"), ("coupling", "ij")),
        "",
        "first detector bank coordinate|second detector bank coordinate",
        "Keep the diagonal noise power from each bank. Score the product of those two self powers with the coupling of the corresponding detectors across the banks. Reduce the scores over all independent cross-bank detector pairs.",
        _coupled_self_noise,
        ("ij",),
    ),
    Workload(
        "same-mode-quadrant-readout",
        (("signal", "bqiqk"), ("response", "pk")),
        "bp",
        "sweep|quadrant bin|wavelength bin|readout channel|time mode",
        "Keep samples whose two time-mode coordinates agree. Weight each wavelength bin with the response for the selected readout channel. Accumulate time modes, quadrants and wavelengths independently for every sweep and readout channel.",
        _calibrated_dual_mode_trace,
        ("iq",),
    ),
    Workload(
        "directed-recirculation-flux",
        (("forward", "ij"), ("middle", "jk"), ("return_link", "ki")),
        "",
        "upstream gate|middle gate|return gate",
        "Measure total flow around a three-stage directed closed circuit. A path chooses one gate at each stage, multiplies the weights of its forward, middle and return edges, then closes at the original upstream gate. Sum over all closed circuits.",
        _recirculation_flux,
        ("ijk",),
    ),
    Workload(
        "coherent-wave-mixing",
        (("first_wave", "pn"), ("second_wave", "qm"), ("converter", "lpq"), ("coherence", "nm")),
        "l",
        "generated frequency channel|second wave node|first wave node|first wave coefficient|second wave coefficient",
        "For each generated channel multiply the two input wave amplitudes, the converter entry for their ordered coefficient pair, and the coherence weight for their ordered node pair. Sum both wave coefficients and both nodes.",
        _wave_mixing,
        ("mn", "pq"),
    ),
    Workload(
        "wall-regime-exchange",
        (("inflow", "bti"), ("outflow", "btj"), ("transfer", "wij"), ("regime_weight", "bw")),
        "bt",
        "experiment|inlet mode|outlet mode|snapshot|wall regime",
        "For every experiment and snapshot, evaluate the full inlet-outlet exchange under each wall regime. The transfer row selects an inlet mode and its column selects an independent outlet mode. Weight the regime by the experiment's regime coefficient and sum regimes and both modes.",
        _wall_exchange,
        ("ij",),
    ),
    Workload(
        "regional-ensemble-alignment",
        (("trial", "ias"), ("baseline", "jat"), ("modal_weight", "st"), ("regional_weight", "ij")),
        "",
        "measurement site|trial region|reference region|trial latent mode|reference latent mode",
        "At a matching site align all independent trial-region and baseline-region pairs and all ordered trial-mode and baseline-mode pairs. Multiply the matching regional and modal coefficients by the two local amplitudes. Return the total scalar across all sites, modes and regions.",
        _ensemble_alignment,
        ("ij", "st"),
    ),
    Workload(
        "harmonic-window-power",
        (("first_coeff", "lbm"), ("second_coeff", "lbm"), ("window", "qm")),
        "qlb",
        "field realization|harmonic degree|harmonic order|analysis window",
        "Compute the cross power by multiplying the two coefficient entries at exactly the same realization, degree and order. Apply the chosen window's weight for that order. Sum orders and keep the window, degree and realization axes.",
        _harmonic_window_power,
        ("lm",),
    ),
    Workload(
        "paired-component-cumulant",
        (("cumulant", "aabb"), ("horizontal", "ac"), ("vertical", "bd")),
        "cd",
        "horizontal physical component|vertical physical component|horizontal readout|vertical readout",
        "From the fourth-order cumulant keep entries where the two horizontal components agree and the two vertical components agree. The horizontal and vertical selections remain independent. Convert them to their corresponding readouts and sum the original component choices.",
        _paired_cumulant,
        ("ab", "cd"),
    ),
    Workload(
        "joint-charge-readout",
        (("run_response", "rack"), ("charge", "pq"), ("readings", "krpq")),
        "ac",
        "primary exposure channel|auxiliary exposure channel|energy bin|row charge mode|column charge mode|run",
        "For each ordered pair of exposure channels combine all runs and energy bins with the response. Weight each ordered pair of charge modes in the matching reading by its charge matrix entry before summing. Row and column charge modes are separate coordinates.",
        _joint_charge_readout,
        ("pq", "ac"),
    ),
    Workload(
        "tensor-network-boundary-map",
        (("left", "ias"), ("bridge_left", "asb"), ("bridge_right", "btc"), ("right", "tcj")),
        "ij",
        "left bond|central bond|right bond|input boundary state|output boundary state|left shared spin|right shared spin",
        "Join the left boundary factor to its bridge across both its bond and spin. Couple the bridges through the central bond. Join the right bridge to its boundary factor across its own spin and right bond. Sum all internal coordinates and retain the two boundary states.",
        _tensor_network_boundary,
        ("abc", "st", "ij"),
    ),
    Workload(
        "paired-patch-encounter",
        (
            ("first_observation", "pn"),
            ("second_observation", "qn"),
            ("first_transfer", "tpr"),
            ("second_transfer", "tqs"),
            ("encounter", "trs"),
        ),
        "nt",
        "paired record|first patch|second patch|first habitat class|second habitat class|season",
        "For a paired record and season, transfer each observation through its own season-specific patch-to-habitat coefficients. Weight every ordered pair of resulting habitat classes by the encounter coefficient for the same season. Sum both patches and both habitat classes.",
        _paired_patch_score,
        ("pq", "rs"),
    ),
    Workload(
        "clock-closure-readout",
        (("meeting", "abc"), ("link_ab", "ab"), ("link_bc", "bc"), ("link_ca", "ca"), ("gains", "d")),
        "d",
        "first clock group|second clock group|third clock group|calibration report channel",
        "For each triple of clock choices multiply the shared meeting weight by the three directed link weights closing the circuit. Sum the full set of triples and apply each report channel's gain to the resulting scalar.",
        _clock_closure_channels,
        ("abc",),
    ),
)


def order_by_hash(values, key):
    return tuple(
        value
        for _, value in sorted(
            enumerate(values),
            key=lambda item: hashlib.sha256(f"{key}:{item[0]}".encode()).digest(),
        )
    )


def layouts(workload):
    observed = set()
    layout_count = math.factorial(len(workload.operands)) * math.factorial(len(workload.output))
    for _, axes in workload.operands:
        layout_count *= math.factorial(len(axes)) // math.prod(math.factorial(axes.count(a)) for a in set(axes))
    expected = min(layout_count, LAYOUTS_PER_FAMILY)
    for candidate in range(1000):
        key = f"{workload.family}:{candidate}"
        operands = tuple(
            (name, "".join(order_by_hash(group, f"{key}:{name}")))
            for name, group in order_by_hash(workload.operands, f"{key}:operands")
        )
        output = "".join(order_by_hash(workload.output, f"{key}:output"))
        if (operands, output) in observed:
            continue
        observed.add((operands, output))
        yield operands, output
        if len(observed) == expected:
            return
    raise ValueError(f"Too few distinct axis layouts for {workload.family}")


def equation(operands, output):
    letters = "".join(axes for _, axes in operands)
    assignment = dict(zip(dict.fromkeys(letters), string.ascii_lowercase, strict=False))
    inputs = ["".join(assignment[axis] for axis in axes) for _, axes in operands]
    return ",".join(inputs) + "->" + "".join(assignment[axis] for axis in output)


def tensor_row(workload, index, operands, output):
    axis_names = workload.labels()
    groups = workload.extent_groups()
    lines = []
    for name, axes in operands:
        shape = ", ".join(groups[axis].upper() for axis in axes)
        semantics = "; ".join(axis_names[axis] for axis in axes)
        lines.append(f"- {name} shape ({shape}), axis order [{semantics}]")
    axes = "; ".join(axis_names[axis] for axis in output)
    final = f"Output axis order [{axes}]." if output else "Return one scalar with no output axes."
    user = "\n".join(["Operands in call order:", *lines, "", workload.operation, final])
    return {
        "id": f"{workload.family}-{index:02}",
        "family": workload.family,
        "kind": "contraction",
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": equation(operands, output)},
        ],
    }


def build_rows() -> list[dict]:
    """Return the authored training layouts with real equation targets."""
    rows = [
        tensor_row(workload, index, operands, output)
        for workload in WORKLOADS
        for index, (operands, output) in enumerate(layouts(workload))
    ]
    if hashlib.sha256(jsonl_bytes(rows)).hexdigest() != DATA_SHA256:
        raise ValueError("The frozen tensor contraction training corpus changed")
    return rows


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)


def permute(tensor, original, requested):
    used = set()
    indices = []
    for axis in requested:
        index = next(i for i, candidate in enumerate(original) if candidate == axis and i not in used)
        indices.append(index)
        used.add(index)
    return tensor.permute(*indices) if indices else tensor


def fixture(torch, workload, repeat):
    key = f"{workload.family}:fixture:{repeat}"
    generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]))
    extent_groups = workload.extent_groups()
    extents = {
        axis: 3 if repeat == 0 else 2 + hashlib.sha256(f"{key}:{group}".encode()).digest()[0] % 2
        for axis, group in extent_groups.items()
    }
    dtype = (torch.float32, torch.float64)[repeat]
    operands = {
        name: torch.randint(-4, 5, tuple(extents[a] for a in axes), generator=generator).to(dtype) / 4
        for name, axes in workload.operands
    }
    arrays = [operands[name].numpy() for name, _ in workload.operands]
    expected = torch.tensor(workload.reference(extents, arrays), dtype=dtype).reshape(
        tuple(extents[a] for a in workload.output)
    )
    return operands, expected


def verify_rows() -> dict:
    """Check every written equation against two independent indexed-loop CPU settings."""
    import torch  # noqa: PLC0415 - author verification only

    torch.set_num_threads(1)
    total = 0
    negatives = {}
    for workload in WORKLOADS:
        originals = dict(workload.operands)
        canonical = equation(workload.operands, workload.output)
        for repeat in range(2):
            data, expected = fixture(torch, workload, repeat)
            if repeat == 0:
                for operand, (name, axes) in enumerate(workload.operands):
                    flipped = axes[::-1]
                    if axes == flipped:
                        continue
                    controls = list(workload.operands)
                    controls[operand] = (name, flipped)
                    wrong = equation(controls, workload.output)
                    if wrong == canonical:
                        continue
                    candidate = torch.einsum(wrong, *(data[name] for name, _ in workload.operands))
                    if not torch.equal(candidate, expected):
                        negatives[workload.family] = wrong
                        break
            for index, (operands, output) in enumerate(layouts(workload)):
                row = tensor_row(workload, index, operands, output)
                target = row["prompt"][-1]["content"]
                views = [permute(data[name], originals[name], axes) for name, axes in operands]
                reference = permute(expected, workload.output, output)
                actual = torch.einsum(target, *views)
                torch.testing.assert_close(actual, reference, atol=0, rtol=0, msg=f"{row['id']} repeat {repeat}")
                total += 1
    if len(negatives) != len(WORKLOADS):
        missing = {workload.family for workload in WORKLOADS} - negatives.keys()
        raise ValueError(f"Axis-order fixture did not reject a negative control in {missing}")
    return {"torch": torch.__version__, "reference_checks": total, "shape_preserving_controls_rejected": negatives}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    raw = jsonl_bytes(rows)
    report = {
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(rows),
        "families": len(WORKLOADS),
        "rows_by_family": {
            workload.family: sum(row["family"] == workload.family for row in rows) for workload in WORKLOADS
        },
    }
    if args.verify:
        report.update(verify_rows())
    if args.out is not None:
        with args.out.open("xb") as stream:
            stream.write(raw)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
