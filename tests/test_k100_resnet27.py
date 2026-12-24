"""CPU checks for the K100 ResNet-20 replay controls."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from orion.core.level_dag import LevelDAG
from orion.nn.operations import Bootstrap


def test_cheddar_level_13_requires_checked_schedule():
    params = Mock()
    params.get_backend.return_value = "cheddar"
    params.get_boot_num_stc_levels.return_value = 3
    params.get_slots.return_value = 16384
    scheme = SimpleNamespace(params=params)
    layer = SimpleNamespace(scheme=scheme, depth=1, fhe_output_shape=torch.Size([8]))
    dag = SimpleNamespace(nodes={"prev": {"module": layer, "op": "call_module"}})
    graph = LevelDAG(16, dag)

    def cost(target):
        return graph.estimate_bootstrap_latency("prev@l=2", f"next@l={target}")

    assert cost(12)[1] == 1
    assert cost(13) == (float("inf"), 0)
    scheme._cheddar_checked_level_13 = True
    assert cost(13)[1] == 1
    assert cost(14) == (float("inf"), 0)


@pytest.mark.parametrize("factor", [1, 5])
def test_centering_with_folded_relu_scale(factor):
    boot = Bootstrap(-2.0, 4.0, 1)
    boot.scheme = SimpleNamespace(params=SimpleNamespace(get_debug_status=lambda: False))
    boot.he()
    boot.constant = -1.0
    boot.input_center_divisor = factor
    boot.postscale = 16
    boot.prescale_ptxt = factor / boot.postscale

    class Input(float):
        def __add__(self, other):
            return Input(float(self) + other)

        def __mul__(self, other):
            return Input(float(self) * other)

        def bootstrap(self):
            assert self == pytest.approx((3 - 1) / 16)
            return float(self)

    assert boot(Input(3 / factor)) == pytest.approx(3)
