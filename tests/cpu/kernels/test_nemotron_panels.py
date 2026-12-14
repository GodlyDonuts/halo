"""Exercise the four independent Lightning contraction schedules."""

import pytest

from halo.kernels.nemotron_fp8 import _panels


@pytest.mark.parametrize("value", [1, 123, 1011, 2543, 32145])
def test_panels_reject_invalid_span(value):
    with pytest.raises(ValueError, match="four digits"):
        _panels(value)


def test_panels_order_and_default():
    assert _panels(0) == _panels(1111) == (1, 1, 1, 1)
    assert _panels(4312) == (4, 3, 1, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
