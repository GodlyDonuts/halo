"""Fixed native-LoRA training allocations; importing this module never contacts a provider."""

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROFILE = "native-ep8"
EP1_SMOKE_PROFILE = "native-ep1-smoke"
NATIVE_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    gpu_count: int
    smoke_config: str
    sft_config: str | None
    hf_flavor: str
    modal_gpu: str
    cpu_cores: int = 16
    memory_gib: int = 256

    def config_name(self, mode: str) -> str:
        if mode == "smoke":
            return self.smoke_config
        if mode == "sft" and self.sft_config is not None:
            return self.sft_config
        raise ValueError(f"{self.name} supports only a bounded smoke; use native-ep8 for the existing SFT profile")

    def timeout_seconds(self, mode: str) -> int:
        self.config_name(mode)
        return 45 * 60 if mode == "smoke" else 2 * 3600

    def training_seconds(self, mode: str) -> int:
        self.config_name(mode)
        return 2100 if mode == "smoke" else 6000

    def torchrun_command(self, source: Path, resolved_config: Path) -> list[str]:
        return [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={self.gpu_count}",
            str(source / "scripts/training/sft.py"),
            str(resolved_config),
        ]


PROFILES = {
    DEFAULT_PROFILE: TrainingProfile(
        DEFAULT_PROFILE, 8, "lightning_smoke.yaml", "lightning_sft.yaml", "h200x8", "H200:8"
    ),
    EP1_SMOKE_PROFILE: TrainingProfile(EP1_SMOKE_PROFILE, 1, "lightning_ep1_smoke.yaml", None, "h200", "H200:1"),
}


def get_profile(name: str) -> TrainingProfile:
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(f"Unknown training profile: {name!r}; choose {', '.join(PROFILES)}")
    return PROFILES[name]


def select_profile(manifest: dict, requested: str | None = None, *, mode: str | None = None) -> TrainingProfile:
    """Bind allocation to the prepared bundle; older unlabelled bundles retain the EP8 default."""
    recorded = manifest.get("training_profile", DEFAULT_PROFILE)
    profile = get_profile(recorded)
    if requested is not None and requested != profile.name:
        raise ValueError(
            f"Requested profile {requested!r} differs from bundle profile {profile.name!r}; prepare a new bundle"
        )
    if "training_gpu_count" in manifest:
        count = manifest["training_gpu_count"]
        if type(count) is not int or count != profile.gpu_count:
            raise ValueError("Bundle GPU count differs from its fixed training profile")
    if mode is not None:
        profile.config_name(mode)
    return profile


def validate_profile_config(config: dict, profile: TrainingProfile, mode: str) -> None:
    """Reject a mismatched rank count or a recipe that would change the native folded-export contract."""
    profile.config_name(mode)
    if type(config.get("expert_parallel_size")) is not int or config["expert_parallel_size"] != profile.gpu_count:
        raise ValueError("Recipe expert_parallel_size must equal the profile's fixed H200/process count")
    if config.get("use_peft") is not True or config.get("merge_expert_lora_on_save") is not True:
        raise ValueError("Native profiles require PEFT and merge_expert_lora_on_save")
    if config.get("lora_target_modules") != list(NATIVE_TARGETS):
        raise ValueError("Native profiles must keep all eight attention, Mamba and routed-expert targets")
    if profile.name == EP1_SMOKE_PROFILE:
        required = {
            "use_grouped_gemm": True,
            "gradient_checkpointing": True,
            "enable_efficiency_metrics": True,
            "max_steps": 8,
            "max_length": 4096,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
        }
        for key, value in required.items():
            if type(config.get(key)) is not type(value) or config[key] != value:
                raise ValueError(f"{profile.name} requires {key}={value!r}")
        if config.get("gradient_checkpointing_kwargs") != {"use_reentrant": True}:
            raise ValueError("The EP1 smoke requires explicit reentrant gradient checkpointing")


def validate_hardware(profile: TrainingProfile, hardware: str, topology: str = "") -> None:
    """EP8 still requires the complete NVLink domain; EP1 must expose exactly one H200."""
    rows = [line for line in hardware.splitlines() if line.strip()]
    if len(rows) != profile.gpu_count or any("H200" not in line for line in rows):
        raise ValueError(f"{profile.name} requires exactly {profile.gpu_count} H200 GPU(s)")
    if profile.gpu_count == 1:
        return
    links = [line.split()[1:9] for line in topology.splitlines() if re.match(r"^GPU\d+\s", line)]
    if len(links) != 8 or any(len(row) != 8 or any(v != "X" and not v.startswith("NV") for v in row) for row in links):
        raise ValueError("Expected eight GPUs in one NVLink domain")
