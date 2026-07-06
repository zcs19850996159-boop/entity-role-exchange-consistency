from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_ok(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ok: list[bool] = []
    support: list[bool] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            ok.append(bool(row["swap_triplet_ok"]))
            support.append(bool(row["gold_positive"]))
    return np.asarray(ok, dtype=bool), np.asarray(support, dtype=bool)


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    if values.size == 0:
        return math.nan, math.nan, math.nan
    means = np.empty(n_boot, dtype=float)
    for idx in range(n_boot):
        sample = rng.integers(0, values.size, size=values.size)
        means[idx] = float(np.mean(values[sample]))
    return float(np.mean(values)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_sign_test(base: np.ndarray, method: np.ndarray) -> float:
    improved = int(np.sum((~base) & method))
    worsened = int(np.sum(base & (~method)))
    trials = improved + worsened
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, k) for k in range(0, min(improved, worsened) + 1)) / (2**trials)
    return float(min(1.0, 2.0 * tail))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Swap+ CIs and paired sign tests from prediction JSONL.")
    parser.add_argument("--plain", required=True, help="Plain PubMedBERT prediction JSONL.")
    parser.add_argument("--methods", nargs="+", required=True, help="Method prediction JSONL files.")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    plain_ok, plain_support = load_ok(Path(args.plain))
    base = plain_ok[plain_support]
    base_mean, base_lo, base_hi = bootstrap_ci(base.astype(float), args.n_boot, args.seed)
    print(f"plain\tSwap+={base_mean:.4f}\t95% CI=[{base_lo:.4f}, {base_hi:.4f}]")

    for method_path in args.methods:
        ok, support = load_ok(Path(method_path))
        if ok.shape != plain_ok.shape:
            raise ValueError(f"Prediction length mismatch for {method_path}.")
        common = plain_support & support
        values = ok[common].astype(float)
        mean, lo, hi = bootstrap_ci(values, args.n_boot, args.seed)
        p_value = paired_sign_test(plain_ok[common], ok[common])
        print(f"{Path(method_path).stem}\tSwap+={mean:.4f}\t95% CI=[{lo:.4f}, {hi:.4f}]\tp={p_value:.3g}")


if __name__ == "__main__":
    main()
