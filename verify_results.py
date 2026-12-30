"""Recompute published metrics from saved head parameters and recorded logits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study import CONDITIONS, INPUT, LABELS, SEEDS, load_observations


def independent_metrics(logits: np.ndarray, target: np.ndarray) -> dict[str, float]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    correct = probs.argmax(axis=1) == target
    confidence = probs.max(axis=1)
    ece = 0.
    for index in range(10):
        chosen = np.minimum((confidence * 10).astype(int), 9) == index
        if chosen.any():
            ece += float(chosen.mean() * abs(correct[chosen].mean() - confidence[chosen].mean()))
    return {"accuracy": float(correct.mean()),
            "nll": float(-np.log(probs[np.arange(len(target)), target]).mean()),
            "brier": float(np.mean(np.sum((probs - np.eye(4)[target]) ** 2, axis=1))),
            "ece_10": ece}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text())
    val, test = load_observations(INPUT)
    if [r["seed"] for r in result["runs"]] != list(SEEDS):
        raise ValueError("Unexpected calibration split seeds")
    for run in result["runs"]:
        order = np.random.default_rng(run["seed"]).permutation(len(val))
        if run["fit_ids"] != [val[i]["id"] for i in order[:96]]:
            raise ValueError("Incorrect calibration-fit IDs")
        if run["selection_ids"] != [val[i]["id"] for i in order[96:]]:
            raise ValueError("Incorrect calibration-selection IDs")
        state = {key: np.asarray(value, dtype=np.float64) for key, value in run["adaptive_state"].items()}
        temperature = run["global_temperature"]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid global temperature")
        for condition, label in zip(CONDITIONS, LABELS, strict=True):
            records = test[condition]
            logits = np.asarray([r["logits"] for r in records])
            target = np.asarray([r["gold_label"] for r in records])
            features = np.sort(logits - logits.mean(axis=1, keepdims=True), axis=1)
            hidden = np.tanh(features @ state["network.0.weight"].T + state["network.0.bias"])
            log_t = (hidden @ state["network.2.weight"].T + state["network.2.bias"]).ravel()
            adaptive_t = np.exp(np.clip(log_t, -3, 4))
            for name, scaled in (("uncalibrated", logits), ("global", logits / temperature),
                                 ("adaptive", logits / adaptive_t[:, None])):
                expected = independent_metrics(scaled, target)
                for metric, value in expected.items():
                    recorded = run["conditions"][label][name][metric]
                    if not np.isclose(value, recorded, atol=1e-10, rtol=0):
                        raise ValueError(f"{run['seed']} {label} {name} {metric}: {value} != {recorded}")
                if not np.array_equal(logits.argmax(axis=1), scaled.argmax(axis=1)):
                    raise ValueError("Temperature changed a class prediction")
    print("Independently verified five splits, 60 metric sets, and prediction preservation.")


if __name__ == "__main__":
    main()
