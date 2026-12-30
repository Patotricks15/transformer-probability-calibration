"""Fit two PyTorch calibration heads on previously recorded ARC logits."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from calibrated_transformer import AdaptiveTemperature, GlobalTemperature

INPUT = Path(__file__).parent / "inputs" / "arc_observations.jsonl"
INPUT_SHA256 = "402df97313b7ac9249cfb6575408bb62d5703df37209ff2791d155decf0109f7"
SEEDS = (11, 23, 37, 53, 71)
CONDITIONS = ((False, False), (False, True), (True, False), (True, True))
LABELS = ("original", "order reversed", "labels reversed", "both reversed")
METHODS = ("uncalibrated", "global", "adaptive")


def load_observations(path: Path) -> tuple[list[dict], dict[tuple[bool, bool], list[dict]]]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError(f"Unexpected observations SHA-256: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    val = [r for r in rows if r["split"] == "validation"]
    test = {condition: [r for r in rows if r["split"] == "test"
                        and (r["label_swap"], r["position_swap"]) == condition]
            for condition in CONDITIONS}
    if len(rows) != 1152 or len(val) != 128 or any(len(rows_) != 256 for rows_ in test.values()):
        raise ValueError("Unexpected validation or test sample size")
    if any((r["label_swap"], r["position_swap"]) != (False, False) for r in val):
        raise ValueError("Unexpected calibration condition")
    val_ids = [r["id"] for r in val]
    ids = [r["id"] for r in test[CONDITIONS[0]]]
    if len(set(val_ids)) != 128 or len(set(ids)) != 256 or set(ids) & set(val_ids):
        raise ValueError("Duplicate or overlapping question IDs")
    for condition, group in test.items():
        if [r["id"] for r in group] != ids:
            raise ValueError(f"Test pairs do not match for {condition}")
    for row in rows:
        if (len(row["logits"]) != 4 or not np.isfinite(row["logits"]).all()
                or sorted(row["label_to_original"]) != list(range(4))
                or row["gold_label"] not in range(4)):
            raise ValueError("Invalid recorded logits or answer mapping")
    original_gold = [r["label_to_original"][r["gold_label"]] for r in test[CONDITIONS[0]]]
    for group in test.values():
        if [r["label_to_original"][r["gold_label"]] for r in group] != original_gold:
            raise ValueError("Gold answers disagree across paired conditions")
    return val, test


def arrays(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.tensor([r["logits"] for r in rows], dtype=torch.float64),
            torch.tensor([r["gold_label"] for r in rows], dtype=torch.long))


def fit_global(logits: torch.Tensor, target: torch.Tensor) -> GlobalTemperature:
    head = GlobalTemperature().double()
    optimizer = torch.optim.LBFGS(head.parameters(), lr=0.25, max_iter=100,
                                 tolerance_grad=1e-10, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(logits / head(logits)[:, None], target)
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(head.log_temperature):
        raise ValueError("Nonfinite global temperature")
    return head.eval()


def fit_adaptive(logits: torch.Tensor, target: torch.Tensor, selection_logits: torch.Tensor,
                 selection_target: torch.Tensor, global_head: GlobalTemperature, seed: int
                 ) -> tuple[AdaptiveTemperature, dict]:
    base = float(global_head.log_temperature.detach().clamp(-3, 4))
    best_loss = float("inf")
    best_state = None
    best_config = {}
    for penalty in (0.01, 0.1, 1.0):
        torch.manual_seed(seed)
        head = AdaptiveTemperature(base).double()
        optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
        for step in range(201):
            if step % 10 == 0:
                with torch.no_grad():
                    selection_loss = float(nn.functional.cross_entropy(
                        selection_logits / head(selection_logits)[:, None], selection_target))
                if not np.isfinite(selection_loss):
                    raise ValueError("Nonfinite selection loss")
                if selection_loss < best_loss:
                    best_loss = selection_loss
                    best_state = copy.deepcopy(head.state_dict())
                    best_config = {"penalty": penalty, "step": step, "selection_nll": selection_loss}
            if step == 200:
                break
            optimizer.zero_grad()
            log_temperatures = head(logits).log()
            nll = nn.functional.cross_entropy(logits / log_temperatures.exp()[:, None], target)
            loss = nll + penalty * (log_temperatures - base).square().mean()
            loss.backward()
            optimizer.step()
    if best_state is None:
        raise RuntimeError("No adaptive calibration candidate selected")
    result = AdaptiveTemperature(base).double()
    result.load_state_dict(best_state)
    return result.eval(), best_config


def probabilities(logits: torch.Tensor, head: nn.Module | None) -> np.ndarray:
    with torch.no_grad():
        scaled = logits if head is None else logits / head(logits)[:, None]
        result = scaled.softmax(dim=1).numpy()
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1.0):
        raise ValueError("Invalid probabilities")
    return result


def metrics(probs: np.ndarray, target: np.ndarray) -> dict:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == target
    indices = np.minimum((confidence * 10).astype(int), 9)
    bins = []
    for index in range(10):
        mask = indices == index
        bins.append({"count": int(mask.sum()),
                     "confidence": float(confidence[mask].mean()) if mask.any() else None,
                     "accuracy": float(correct[mask].mean()) if mask.any() else None})
    nll = -np.log(np.clip(probs[np.arange(len(target)), target], 1e-15, 1))
    ece = sum(b["count"] / len(target) * abs(b["accuracy"] - b["confidence"])
              for b in bins if b["count"])
    return {"accuracy": float(correct.mean()), "nll": float(nll.mean()),
            "brier": float(np.mean(np.sum((probs - np.eye(4)[target]) ** 2, axis=1))),
            "ece_10": float(ece), "mean_confidence": float(confidence.mean()), "bins": bins}


def nll_interval(a: np.ndarray, b: np.ndarray, target: np.ndarray) -> list[float]:
    rows = np.arange(len(target))
    differences = (-np.log(np.clip(a[rows, target], 1e-15, 1))
                   + np.log(np.clip(b[rows, target], 1e-15, 1)))
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, len(target), size=(5000, len(target)))
    return np.quantile(differences[ids].mean(axis=1), [0.025, 0.975]).tolist()


def plot(runs: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(4)
    for offset, method, color in zip((-0.24, 0, 0.24), METHODS, ("tab:blue", "tab:orange", "tab:green"), strict=True):
        for index, condition in enumerate(LABELS):
            vals = [run["conditions"][condition][method]["nll"] for run in runs]
            axes[0].scatter(np.full(len(vals), index + offset), vals, alpha=.55, s=22, color=color)
            axes[0].plot(index + offset, np.mean(vals), marker="_", color="black", markersize=12)
        axes[0].plot([], [], marker="o", linestyle="", label=method, color=color)
    axes[0].set(xticks=x, xticklabels=LABELS, ylabel="Test NLL",
                title="NLL: split means and individual calibration splits")
    axes[0].tick_params(axis="x", labelrotation=15)
    axes[0].legend()
    for method in METHODS:
        bins = runs[0]["conditions"]["original"][method]["bins"]
        nonempty = [b for b in bins if b["count"]]
        axes[1].plot([b["confidence"] for b in nonempty], [b["accuracy"] for b in nonempty],
                     marker="o", label=method)
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence",
                ylabel="Accuracy", title="Original condition: first split")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "calibration.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for index, method in enumerate(METHODS):
        vals = [run["conditions"]["original"][method]["ece_10"] for run in runs]
        axes[0].scatter(np.full(len(vals), index), vals, alpha=.6)
        axes[0].plot(index, np.mean(vals), "_", color="black", markersize=14)
    axes[0].set(xticks=range(3), xticklabels=METHODS, ylabel="ECE (10 equal-width bins)",
                title="ECE across calibration splits")
    for method in ("global", "adaptive"):
        vals = [run["temperature_summary"][method] for run in runs]
        axes[1].scatter(np.full(len(vals), method), [v["mean"] for v in vals], label=method)
    axes[1].set(ylabel="Mean temperature on original test", title="Temperature by calibration split")
    fig.tight_layout()
    fig.savefig(output / "sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(args.threads)
    val, test = load_observations(args.input)
    x_val, y_val = arrays(val)
    runs = []
    for seed in SEEDS:
        permutation = np.random.default_rng(seed).permutation(len(val))
        fit_idx, selection_idx = permutation[:96], permutation[96:]
        global_head = fit_global(x_val[fit_idx], y_val[fit_idx])
        adaptive, selected = fit_adaptive(x_val[fit_idx], y_val[fit_idx], x_val[selection_idx],
                                          y_val[selection_idx], global_head, seed)
        run = {"seed": seed, "fit_ids": [val[i]["id"] for i in fit_idx],
               "selection_ids": [val[i]["id"] for i in selection_idx],
               "global_temperature": float(global_head(x_val[:1])[0].detach()),
               "adaptive_selection": selected, "conditions": {}, "temperature_summary": {},
               "adaptive_state": {key: value.detach().tolist() for key, value in adaptive.state_dict().items()}}
        for condition, label in zip(CONDITIONS, LABELS, strict=True):
            logits, target = arrays(test[condition])
            target_np = target.numpy()
            predictions = {method: probabilities(logits, head) for method, head in
                           (("uncalibrated", None), ("global", global_head), ("adaptive", adaptive))}
            if any(not np.array_equal(predictions["uncalibrated"].argmax(axis=1), p.argmax(axis=1))
                   for p in predictions.values()):
                raise ValueError("A temperature head changed the predicted class")
            run["conditions"][label] = {method: metrics(p, target_np) for method, p in predictions.items()}
            if seed == SEEDS[0]:
                run["conditions"][label]["adaptive_minus_global_nll_bootstrap_95"] = nll_interval(
                    predictions["adaptive"], predictions["global"], target_np)
                run["conditions"][label]["global_minus_raw_nll_bootstrap_95"] = nll_interval(
                    predictions["global"], predictions["uncalibrated"], target_np)
            if condition == (False, False):
                for method, head in (("global", global_head), ("adaptive", adaptive)):
                    with torch.no_grad():
                        temperatures = head(logits).numpy()
                    run["temperature_summary"][method] = {"min": float(temperatures.min()),
                                                          "mean": float(temperatures.mean()),
                                                          "max": float(temperatures.max())}
        runs.append(run)
        print(f"calibration split {seed}: global T={run['global_temperature']:.3f}, "
              f"adaptive step={selected['step']}", flush=True)
    output = {"design": {"model": "Qwen/Qwen2.5-0.5B-Instruct",
                         "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
                         "observation_sha256": INPUT_SHA256, "calibration_pool": 128,
                         "fit": 96, "selection": 32, "test": 256, "seeds": SEEDS,
                         "python": platform.python_version(), "torch": torch.__version__,
                         "numpy": np.__version__, "threads": args.threads},
              "runs": runs}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    plot(runs, args.output)


if __name__ == "__main__":
    main()
