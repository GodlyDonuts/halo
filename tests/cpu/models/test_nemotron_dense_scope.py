"""Only native eight-way Lightning SFT may use the rank-local adapter and scan paths."""

from types import SimpleNamespace

import pytest

from halo.models.families import nemotron_dense_scope as scope


def _config(monkeypatch):
    for f in scope.REQUIRED:
        monkeypatch.setenv(f, "1")
    for f in scope.INCOMPATIBLE:
        monkeypatch.delenv(f, raising=False)
    for f in ("HALO_NEMOTRON_QAT_HEAD", "HALO_NEMOTRON_FP8_MAMBA"):
        monkeypatch.delenv(f, raising=False)
    p = SimpleNamespace(
        world_size=8,
        gpus_per_node=8,
        nvlink_domain_size=8,
        ep_size=8,
        ep_group_size=8,
        data_parallel_size=8,
        tp_size=1,
        cp_size=1,
        pp_size=1,
        expert_tp_size=1,
        lowp=SimpleNamespace(native=False),
    )
    args = SimpleNamespace(
        do_eval=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        max_length=8192,
        per_device_train_batch_size=1,
    )
    return p, args


def test_ep8_full_row_roster(monkeypatch):
    p, args = _config(monkeypatch)
    expected = {(b, 1 << i) for i in range(10, 16) for b in range(1, 49) if b * (1 << i) <= 49152}
    assert len(expected) == 94
    assert len(scope.ep8_scan_shapes()) == 94 and set(scope.ep8_scan_shapes()) == expected
    for batch, length in expected:
        args.max_length = length
        args.per_device_train_batch_size = batch
        scope.require_layout(p, args, 8)
    for length in (1024, 2048, 4096, 8192, 16384, 32768):
        args.max_length = length
        args.per_device_train_batch_size = 49152 // length + 1
        with pytest.raises(ValueError, match="reentrant"):
            scope.require_layout(p, args, 8)


@pytest.mark.parametrize(
    "name",
    [
        "ep_size",
        "gpus_per_node",
        "world_size",
        "nvlink_domain_size",
        "ep_group_size",
        "data_parallel_size",
        "tp_size",
        "expert_tp_size",
        "cp_size",
        "pp_size",
    ],
)
def test_ep8_rejects_other_topology(monkeypatch, name):
    p, args = _config(monkeypatch)
    setattr(p, name, 2)
    with pytest.raises(ValueError, match="reentrant"):
        scope.require_layout(p, args, 8)


def test_ep8_separates_quantized_experts(monkeypatch):
    p, args = _config(monkeypatch)
    for flag in (*scope.REQUIRED, *scope.INCOMPATIBLE):
        with monkeypatch.context() as m:
            m.setenv(flag, "0" if flag in scope.REQUIRED else "1")
            with pytest.raises(ValueError, match=flag):
                scope.require_layout(p, args, 8)
    for world in (1, 2, 4, 16):
        with pytest.raises(ValueError, match="reentrant"):
            scope.require_layout(p, args, world)
    for enabled in (False, True):
        monkeypatch.setattr(scope, "EP8_DENSE", enabled)
        assert [n for n in (1, 2, 4, 8, 16) if scope.local_mixer(n)] == ([1, 8] if enabled else [1])


def test_one_hundred_twenty_eight_experts_across_eight_ranks():
    def shard():
        return SimpleNamespace(
            ep_size=8,
            expert_tp_size=1,
            top_k=6,
            _use_grouped_mm=True,
            _uses_relu_squared=True,
            up_proj=SimpleNamespace(shape=(16, 2688, 1856), requires_grad=False),
            down_proj=SimpleNamespace(shape=(16, 1856, 2688), requires_grad=False),
        )

    for _ in range(8):
        layers = [shard() for _ in range(23)]
        scope.require_experts(layers)
        with pytest.raises(RuntimeError, match="sixteen"):
            scope.require_experts(layers[:-1])
        layers[15].up_proj.shape = (128, 2688, 1856)
        with pytest.raises(RuntimeError, match="sixteen"):
            scope.require_experts(layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
