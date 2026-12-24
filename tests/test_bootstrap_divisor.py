"""Exercise the bootstrap input range without creating a GPU context."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import orion
from orion.core.auto_bootstrap import BootstrapPlacer


@pytest.mark.parametrize("divisor", [0, -1, True, 1.5, "4"])
def test_invalid_divisor_is_rejected_before_compilation(divisor):
    with pytest.raises(ValueError, match="positive integer"):
        orion.compile(None, bootstrap_divisor=divisor)


@pytest.mark.parametrize("bounds,initial", [((1.0, 1.5), 1), ((-2.0, 4.0), 6)])
@pytest.mark.parametrize("divisor", [1, 4, 8])
def test_bootstrap_round_trip_preserves_center_and_physical_padding(bounds, initial, divisor):
    encoder = Mock()
    encoder.get_moduli_chain.return_value = [101, 103]
    scheme = SimpleNamespace(encoder=encoder)
    net = SimpleNamespace(scheme=scheme, margin=2)
    layer = SimpleNamespace(level=3, depth=2, output_min=bounds[0], output_max=bounds[1],
                            fhe_output_shape=torch.Size([3]), physical_slots=8)
    options = {} if divisor == 1 else {"bootstrap_divisor": divisor}
    placed = BootstrapPlacer(net, None, **options)._create_bootstrapper(layer)
    args, kwargs = encoder.encode.call_args
    assert kwargs == {"level": 1, "scale": 103, "target_slots": 8}
    assert placed.constant == -sum(bounds) / 2
    assert placed.postscale == initial * divisor
    assert type(placed.postscale) is int
    assert placed.prescale * placed.postscale == pytest.approx(1)
    torch.testing.assert_close(args[0], torch.tensor([1 / (initial * divisor)] * 3 + [0.] * 5))
