"""Single-image CIFAR-10 ResNet-20 with the fused Cheddar checkpoint."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import orion
from orion.backend.cheddar import _cheddar_native32 as hip
from orion.models import ResNet20


def read_image(batch, index):
    if index < 0:
        raise ValueError("negative image index")
    with batch.open("rb") as f:
        f.seek(index * 3073)
        data = bytearray(f.read(3073))
    if len(data) != 3073 or data[0] > 9:
        raise ValueError("invalid CIFAR-10 binary record")
    image = torch.frombuffer(data, dtype=torch.uint8, offset=1).float().reshape(1, 3, 32, 32)
    # Match the preprocessing used to evaluate the fused Cheddar checkpoint.
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    return (image / 255 - mean) / std, data[0]


@torch.no_grad()
def load_net(checkpoint):
    net = ResNet20()
    net.eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["net"]

    def load_conv(conv, bn, prefix):
        # The checkpoint already folds BatchNorm. Let Orion fuse the bias
        # back into the convolution with an identity normalization.
        weight = weights[prefix + "_reparam.weight"]
        bias = weights[prefix + "_reparam.bias"]
        if weight.shape != conv.weight.shape or bias.shape != bn.bias.shape:
            raise ValueError(f"unexpected parameter dimensions for {prefix}")
        conv.weight.copy_(weight)
        bn.running_mean.zero_()
        bn.running_var.fill_(1 - bn.eps)
        bn.weight.fill_(1)
        bn.bias.copy_(bias)

    load_conv(net.conv1, net.bn1, "conv1")
    for stage, blocks in enumerate(net.layers, 1):
        for i, block in enumerate(blocks):
            prefix = f"layer{stage}.{i}."
            load_conv(block.conv1, block.bn1, prefix + "conv1")
            load_conv(block.conv2, block.bn2, prefix + "conv2")
            if len(block.shortcut):
                load_conv(*block.shortcut, prefix + "shortcut")
    net.linear.load_state_dict({k: weights["linear." + k] for k in ("weight", "bias")})
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--index", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--bootstrap-divisor", type=int, default=1,
                        help="extra integer input divisor undone after each bootstrap")
    parser.add_argument("--experimental-27", action="store_true",
                        help="replay the 27-bootstrap full-key K100 experiment")
    args = parser.parse_args()
    if args.experimental_27 and (args.bootstrap_divisor != 8 or
                                 os.getenv("ORION_CHEDDAR_BOOT_MIN_KS") != "0"):
        parser.error("use bash tools/k100.sh run-27 for the full-key experiment")
    if args.bootstrap_divisor < 1:
        parser.error("--bootstrap-divisor must be a positive integer")
    if args.repeat < 1 or os.getenv("ORION_CHEDDAR_WORD32") != "1":
        parser.error("use --repeat >= 1 and ORION_CHEDDAR_WORD32=1")
    torch.manual_seed(42)
    start = perf_counter()
    device = hip.DeviceInfo()
    print("HIP", device, flush=True)
    if device["visible"] != 1 or not device["arch"].startswith("gfx928"):
        raise RuntimeError("select one K100 using ROCR_VISIBLE_DEVICES")
    config = Path(__file__).resolve().parents[1] / "configs/resnet_cheddar32.yml"
    scheme = orion.init_scheme(str(config))
    hip.Synchronize()
    init = perf_counter()
    net = load_net(args.checkpoint)
    image, label = read_image(args.batch, args.index)
    with torch.no_grad():
        reference = net(image).double().flatten()
    print("PyTorch", args.index, label, reference.argmax().item(), reference.tolist(), flush=True)
    loaded = perf_counter()
    orion.fit(net, image)
    hip.Synchronize()
    fitted = perf_counter()
    if args.experimental_27:
        from k100_resnet27 import compile_resnet27
        level, check_count = compile_resnet27(net)
    else:
        level = orion.compile(net, bootstrap_divisor=args.bootstrap_divisor)
    net.he()
    hip.Synchronize()
    compiled = perf_counter()
    print("SETUP", json.dumps(dict(init_s=init-start, model_s=loaded-init,
          fit_s=fitted-loaded, compile_s=compiled-fitted, total_s=compiled-start,
          input_level=level, bootstrap_divisor=args.bootstrap_divisor,
          key_mib=scheme.backend.GetKeyMemoryMB())), flush=True)
    for iteration in range(1, args.repeat + 1):
        begin = perf_counter()
        encrypted = orion.encrypt(orion.encode(image, level))
        hip.Synchronize()
        ready = perf_counter()
        result = net(encrypted)
        hip.Synchronize()
        forward = perf_counter()
        if args.experimental_27:
            check_count()
        actual = result.decrypt().decode().double().flatten()
        hip.Synchronize()
        end = perf_counter()
        if actual.shape != reference.shape or actual.numel() != 10:
            raise RuntimeError("unexpected logits shape")
        err = (reference - actual).abs()
        if not torch.isfinite(err).all():
            raise RuntimeError("non-finite logits")
        print("RESULT", json.dumps(dict(iteration=iteration, index=args.index, label=label,
              reference_class=reference.argmax().item(), fhe_class=actual.argmax().item(),
              mae=err.mean().item(), max_abs=err.max().item(), logits=actual.tolist(),
              encrypt_s=ready-begin, forward_s=forward-ready, decrypt_s=end-forward,
              online_s=end-begin, elapsed_s=end-start)), flush=True)
        if actual.argmax() != reference.argmax():
            raise RuntimeError("prediction mismatch")
        del encrypted, result


if __name__ == "__main__":
    main()
