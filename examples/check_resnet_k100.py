"""Compare a K100 log with independent CPU inference using the fused weights."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from orion.backend.cheddar import CheddarLibrary
from orion.nn import ReLU
from run_resnet_k100 import read_image


def reference(weights, image, activation):
    def conv(x, name, stride=1):
        w = weights[name + "_reparam.weight"]
        return F.conv2d(x, w, weights[name + "_reparam.bias"], stride, w.shape[-1] // 2)

    x = activation(conv(image, "conv1"))
    for stage in range(1, 4):
        for i in range(3):
            prefix = f"layer{stage}.{i}."
            stride = 2 if i == 0 and stage > 1 else 1
            residual = conv(x, prefix + "shortcut", 2) if stride == 2 else x
            x = activation(conv(x, prefix + "conv1", stride))
            x = activation(conv(x, prefix + "conv2") + residual)
    return F.linear(x.mean((2, 3)), weights["linear.weight"], weights["linear.bias"]).flatten()


def references(checkpoint, batch, index):
    image, label = read_image(batch, index)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["net"]
    config = Path(__file__).resolve().parents[1] / "configs/resnet_cheddar32.yml"
    margin = yaml.safe_load(config.read_text())["orion"]["margin"]
    scales = []

    def exact_relu(x):
        scales.append(max(1, math.ceil(x.abs().max().item() * margin)))
        return F.relu(x)

    exact = reference(weights, image, exact_relu).double()
    # Mirror Orion's fitted coefficients and scaling, but evaluate the three
    # Chebyshev series directly on CPU without compiling or reading ciphertexts.
    relu = ReLU()
    coeffs = CheddarLibrary().GenerateMinimaxSignCoeffs(
        relu.degrees, relu.prec, relu.logalpha, relu.logerr, False)
    stages = torch.tensor(coeffs).split([d + 1 for d in relu.degrees])
    scale_it = iter(scales)

    def polynomial_relu(x):
        z = (x / next(scale_it)).numpy()
        for stage in stages:
            z = np.polynomial.chebyshev.chebval(z, stage.double().numpy())
        return x * torch.from_numpy(z)

    high_precision = {k: v.double() for k, v in weights.items()}
    poly = reference(high_precision, image.double(), polynomial_relu)
    return label, exact, poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--index", type=int, default=30)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    label, exact, poly = references(args.checkpoint, args.batch, args.index)
    print("CPU exact", exact.tolist())
    print("CPU polynomial", poly.tolist())
    print("Polynomial vs ReLU max_abs", (poly - exact).abs().max().item())
    results = [json.loads(line[7:]) for line in args.log.read_text().splitlines()
               if line.startswith("RESULT ")]
    if not results:
        raise ValueError("no completed encrypted forwards")
    for row in results:
        if row["index"] != args.index or row["label"] != label:
            raise ValueError("sample mismatch")
        y = torch.tensor(row["logits"], dtype=torch.float64)
        if y.shape != exact.shape or not torch.isfinite(y).all():
            raise ValueError("invalid logits")
        err = (y - poly).abs()
        print("CHECK", json.dumps(dict(iteration=row["iteration"], label=label,
              exact=exact.argmax().item(), polynomial=poly.argmax().item(), fhe=y.argmax().item(),
              max_abs_vs_relu=(y - exact).abs().max().item(),
              mae_vs_poly=err.mean().item(), max_abs_vs_poly=err.max().item(),
              within_1e_3=bool(err.max() <= 1e-3))))
        if not (exact.argmax() == poly.argmax() == y.argmax()):
            raise ValueError("prediction mismatch")


if __name__ == "__main__":
    main()
