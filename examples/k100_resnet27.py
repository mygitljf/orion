"""Reproduce the 27-bootstrap experiment for the fused K100 ResNet-20."""

import math

import torch

import orion
from orion.nn import ReLU


@torch.no_grad()
def fold_scales(net):
    """Fold each fitted ReLU input scale into the preceding branches."""
    def scale(conv, bn, divisor, compensation=1):
        if conv.bias is not None or torch.any(bn.running_mean != 0):
            raise ValueError("the experiment requires the fused ResNet-20 checkpoint")
        conv.weight.mul_(compensation / divisor)
        bn.bias.div_(divisor)
        for layer in (conv, bn):
            layer.output_min /= divisor
            layer.output_max /= divisor

    scale(net.conv1, net.bn1, net.act.postscale)
    previous = net.act
    for blocks in net.layers:
        for block in blocks:
            divisor = block.act2.postscale
            if len(block.shortcut):
                scale(*block.shortcut, divisor)
                compensation = 1
            else:
                # The identity branch must arrive scaled. Restore its factor
                # in the first convolution of the other branch.
                compensation = divisor
                last = previous.sign.acts[-1]
                last.coeffs = last.coeffs.double() / divisor
                for layer in (last, previous.mult2):
                    layer.output_min /= divisor
                    layer.output_max /= divisor
            scale(block.conv1, block.bn1, block.act1.postscale, compensation)
            scale(block.conv2, block.bn2, divisor)
            block.add.output_min /= divisor
            block.add.output_max /= divisor
            previous = block.act2

    for layer in net.modules():
        if isinstance(layer, ReLU):
            layer.mult1.depth = 0
            layer.prescale = 1


def set_residual_masks(net):
    """Move the integer ReLU output factor into the fitted bootstrap masks."""
    masks = []
    for name, layer in net.named_modules():
        if not isinstance(layer, ReLU) or not hasattr(layer.mult2, "bootstrapper"):
            continue
        boot = layer.mult2.bootstrapper
        factor = layer.postscale
        layer.postscale = 1
        boot.constant = -(boot.input_max + boot.input_min) / 2
        amplitude = (boot.input_max - boot.input_min) * boot.margin / 2
        boot.postscale = max(1, math.ceil(16 * amplitude))
        boot.prescale = factor / boot.postscale
        boot.compile()
        boot.input_center_divisor = factor
        masks.append((name, factor, boot.postscale))
    if len(masks) != 8:
        raise RuntimeError(f"expected eight residual masks, got {len(masks)}")
    print("MASKS", 16, masks, flush=True)


def compile_resnet27(net):
    """Use the measured L13 return level and check it on every bootstrap."""
    fold_scales(net)
    backend = net.scheme.backend
    original_bootstrap = backend.Bootstrap
    count = 0

    def checked_bootstrap(*args, **kwargs):
        nonlocal count
        value = original_bootstrap(*args, **kwargs)
        actual = backend.GetCiphertextLevel(value)
        if actual != 13:
            raise RuntimeError(f"expected bootstrap output level 13, got {actual}")
        count += 1
        return value

    def check_count():
        nonlocal count
        if count != 27:
            raise RuntimeError(f"expected 27 bootstraps, got {count}")
        print("ACTUAL_BOOTS", count, flush=True)
        count = 0

    backend.Bootstrap = checked_bootstrap
    # Only this measured word32 schedule skips the correction level.
    net.scheme._cheddar_checked_level_13 = True
    try:
        level = orion.compile(net, bootstrap_divisor=8)
    finally:
        del net.scheme._cheddar_checked_level_13
    if level != 15:
        raise RuntimeError(f"expected input level 15, got {level}")
    set_residual_masks(net)
    return level, check_count
