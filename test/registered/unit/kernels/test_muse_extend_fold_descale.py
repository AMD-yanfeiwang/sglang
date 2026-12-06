"""The Q descale of the folded Muse extend kernel makes the score scale a power of two."""

import math

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

pytest.importorskip("triton")

from sglang.kernels.ops.attention.muse_extend_gfx1250 import (  # noqa: E402
    LOG2E,
    fold_q_descale,
)


def test_fold_q_descale_gives_a_power_of_two_scale():
    gen = torch.Generator().manual_seed(0)
    for i in range(2000):
        qd = 10 ** (torch.rand(1, generator=gen) * 8 - 6)
        kd = 10 ** (torch.rand(1, generator=gen) * 4 - 2)
        scale = (0.125, 1.0, 0.0625, 0.3)[i % 4]
        folded = fold_q_descale(qd, kd, scale)
        # raised by less than a factor of two
        assert 1.0 - 1e-6 <= (folded / qd).item() < 2.0 + 1e-6
        # the kernel's own fp32 product is a power of two up to rounding
        c = ((folded * kd) * torch.tensor(scale * LOG2E, dtype=torch.float32)).item()
        assert abs(c / 2.0 ** round(math.log2(c)) - 1.0) < 4e-7
