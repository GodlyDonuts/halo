"""Redacted excerpt of the actual Modal launcher. Benchmark bodies are omitted."""

import os
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
BUNDLE = Path("/opt/halo-capacity")
SNAPSHOT = (
    Path("/project-cache/cache/hf-warm/hub/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/snapshots")
    / REVISION
)
app = modal.App("<experiment app>")
image = modal.Image.from_registry(IMAGE)
if local_source := os.environ.get("HALO_RANK32_MODAL_SOURCE"):
    image = image.add_local_dir(local_source, remote_path=str(BUNDLE))
model_cache = modal.Volume.from_name("<read-only model volume>").with_mount_options(read_only=True)
artifacts = modal.Volume.from_name("<writable artifact volume>")

RUN_OPTIONS = {
    "image": image,
    "gpu": "H200",
    "cpu": 4,
    "memory": 65536,
    "retries": 0,
    "max_containers": 1,
    "volumes": {"/project-cache": model_cache, "/artifacts": artifacts},
}

# run_capacity_pairs and search_stock_capacity are defined in the original benchmark.
@app.function(**RUN_OPTIONS, timeout=900)
def capacity_pair(run_id, sequence, batch_size, compound=False):
    return run_capacity_pairs(run_id, sequence, batch_size, compound, 1, 900)


@app.function(**RUN_OPTIONS, timeout=1380)
def capacity_repeats(run_id, sequence, batch_size, compound=False):
    return run_capacity_pairs(run_id, sequence, batch_size, compound, 3, 1380)

@app.local_entrypoint()
def main(
    run_id: str,
    sequence: int = 32768,
    batch_size: int = 1,
    compound: bool = False,
    repeats: int = 1,
    stock_search: bool = False,
):
    if local_source is None:
        raise RuntimeError("Set HALO_RANK32_MODAL_SOURCE to the verified bundle path")
    if repeats not in (1, 3):
        raise ValueError("Use one screening pair or three interleaved pairs")
    if stock_search:
        handle = search_stock_capacity.spawn(run_id, sequence, batch_size)
    else:
        function = capacity_pair if repeats == 1 else capacity_repeats
        handle = function.spawn(run_id, sequence, batch_size, compound)
    print(handle.object_id)  # noqa: T201
