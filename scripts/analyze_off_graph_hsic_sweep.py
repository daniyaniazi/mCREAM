"""Export held-out conditional U-to-concept leakage matrices for graph sweeps.

Each manifest model entry has name, config, checkpoint_glob, family
(topology/density), regularized (bool), and optional density/edge_count.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.analyze_u_information_sharing import (  # noqa: E402
    build_dataset, build_model, extract_split, read_config, resolve_path, sequential_loader,
)


def checkpoint_for(spec: dict, root: Path) -> Path:
    pattern = resolve_path(spec["checkpoint_glob"], root)
    matches = [Path(p) for p in glob.glob(str(pattern)) if Path(p).is_file()]
    if not matches:
        raise FileNotFoundError(f"No checkpoint matches {pattern}")
    return max(matches, key=lambda p: p.stat().st_mtime)


def rbf(values: torch.Tensor) -> torch.Tensor:
    values = values.reshape(len(values), -1)
    d2 = torch.cdist(values, values).square()
    positive = d2.detach()[d2.detach() > 0]
    bandwidth = positive.median() if positive.numel() else d2.new_tensor(1.)
    return torch.exp(-d2 / (2 * bandwidth.clamp_min(1e-6)))


def leakage_matrix(u: torch.Tensor, labels: torch.Tensor, dag: np.ndarray,
                   group_width: int, ridge: float, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return all-pair conditional kernel scores and the graph allowed mask.

    DAG files have target rows/source columns; outgoing neighbors of source k
    are therefore nonzero entries in column k. Conditioning always includes k.
    Diagonal scores are NaN because a group's own label is allowed.
    """
    n, k = labels.shape
    allowed = dag.T.astype(bool)
    np.fill_diagonal(allowed, True)
    totals = np.zeros((k, k), dtype=np.float64)
    counts = np.zeros((k, k), dtype=np.int64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch_u, batch_labels = u[start:stop], labels[start:stop]
        b = len(batch_labels)
        if b < 3:
            continue
        groups = batch_u[:, :k * group_width].reshape(b, k, group_width)
        eye = torch.eye(b, dtype=u.dtype, device=u.device)
        h = eye - torch.ones_like(eye) / b
        for source in range(k):
            allowed_idx = np.flatnonzero(allowed[source]).tolist()
            ka = h @ rbf(batch_labels[:, allowed_idx]) @ h
            residual = eye - ka @ torch.linalg.solve(ka + ridge * eye, eye)
            ku = h @ rbf(groups[:, source]) @ h
            rku = residual @ ku @ residual
            for target in np.flatnonzero(~allowed[source]):
                kc = h @ rbf(batch_labels[:, target:target + 1]) @ h
                rkc = residual @ kc @ residual
                totals[source, target] += float((torch.trace(rku @ rkc) / ((b - 1) ** 2)).cpu())
                counts[source, target] += 1
    scores = np.full((k, k), np.nan, dtype=np.float64)
    valid = counts > 0
    scores[valid] = totals[valid] / counts[valid]
    return scores, allowed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Sweep manifest YAML")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default=None, help="Override manifest device, e.g. cpu on a login node")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = resolve_path(manifest["output_dir"], root)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or manifest.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    specs = manifest["models"]
    configs = [read_config(resolve_path(s["config"], root)) for s in specs]
    dataset = build_dataset(configs[0], root)
    loader = sequential_loader(dataset.test_dataloader())
    names = list(getattr(dataset, "concept_names", []) or [])
    outputs, rows, summary = {}, [], []
    for spec, cfg in zip(specs, configs):
        checkpoint = checkpoint_for(spec, root)
        model = build_model(cfg, checkpoint, root, device)
        values = extract_split(model, loader, "test", device)
        labels = values["concept_targets"].float()
        dag = pd.read_csv(resolve_path(cfg["paths"]["DAG_file"], root), index_col=0)
        k = labels.shape[1]
        concept_names = names if len(names) == k else [str(x) for x in dag.index]
        hparams = cfg["hyperparameters_model2"]
        width = (hparams["num_exogenous"] - hparams.get("num_side_channel", 0)) // k
        ridge = float(cfg.get("off_graph_hsic", {}).get("ridge", 1e-3))
        scores, allowed = leakage_matrix(values["u"].to(device), labels.to(device),
                                         dag.iloc[:k, :k].values.astype(bool), width, ridge,
                                         int(manifest.get("hsic_batch_size", 256)))
        outputs[spec["name"]] = scores
        pd.DataFrame(scores, index=concept_names, columns=concept_names).to_csv(out / f"{spec['name']}_conditional_hsic_matrix.csv")
        np.save(out / f"{spec['name']}_conditional_hsic_matrix.npy", scores)
        for source in range(k):
            for target in range(k):
                rows.append({**{key: spec.get(key) for key in ("name", "family", "regularized", "density", "edge_count")},
                             "source_index": source, "source_concept": concept_names[source],
                             "target_index": target, "target_concept": concept_names[target],
                             "allowed": bool(allowed[source, target]),
                             "conditional_hsic": scores[source, target]})
        forbidden_vals = scores[np.isfinite(scores)]
        predictions = values["concept_scores"] >= 0.5
        targets = labels.cpu().numpy() >= 0.5
        concept_acc = float((predictions.cpu().numpy() == targets).mean())
        task_logits = values["task_logits"]
        task_target = values["task_targets"]
        if task_logits.shape[-1] == 1:
            task_acc = float(((task_logits.reshape(-1) >= 0) == (task_target.reshape(-1) > 0.5)).float().mean())
        else:
            task_acc = float((task_logits.argmax(-1) == task_target.reshape(-1).long()).float().mean())
        summary.append({**{key: spec.get(key) for key in ("name", "family", "regularized", "density", "edge_count")},
                        "checkpoint": str(checkpoint), "test_concept_accuracy": concept_acc,
                        "test_task_accuracy": task_acc,
                        "mean_forbidden_conditional_hsic": float(np.nanmean(forbidden_vals)) if len(forbidden_vals) else np.nan,
                        "max_forbidden_conditional_hsic": float(np.nanmax(forbidden_vals)) if len(forbidden_vals) else np.nan,
                        "lambda_weight": float(cfg.get("off_graph_hsic", {}).get("lambda_weight", 0.0)),
                        "ridge": ridge})
        print(f"Saved {spec['name']} leakage matrix from {checkpoint}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / "conditional_hsic_long.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "comparison_summary.csv", index=False)
    np.savez_compressed(out / "conditional_hsic_matrices.npz", **outputs)
    (out / "manifest.json").write_text(json.dumps({"analysis_config": str(args.config),
        "split": "official test split", "condition": "source concept plus all outgoing graph neighbors",
        "estimator": "mean of test minibatch estimates: RBF kernel, ridge residualization, trace(K_U_res K_C_res)/(B-1)^2",
        "hsic_batch_size": int(manifest.get("hsic_batch_size", 256)),
        "models": summary}, indent=2), encoding="utf-8")
    print(f"Saved reusable matrices, long table, and comparison summary to {out}")


if __name__ == "__main__":
    main()
