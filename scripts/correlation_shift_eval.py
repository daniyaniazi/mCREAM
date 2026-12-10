"""Evaluate fixed-backbone CREAM checkpoints on matched ID and decorrelated test sets."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

# Executing this file by path places scripts/ on sys.path, not the checkout root.
# Add the project root so imports from src/ and data/ work in Condor and shell jobs.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.fixed_feature_cache import CachedFeatureBackbone, CachedFeatureDataModule
from src.models import Template_CBM_MultiClass, UtoY_model
from src.saving_intermediate_utils import save_activation_percentiles
from src.utils import get_component_with_dicts


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(root: Path, value: str | Path) -> Path:
    value = Path(value)
    return value if value.is_absolute() else (root / value).resolve()


def dataframe_labels(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(np.int8)
    if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
        return torch.stack(value).detach().cpu().numpy().astype(np.int8)
    return np.asarray(value, dtype=np.int8)


def build_datamodule(config: dict[str, Any], dataset_key: str, root: Path):
    pl.seed_everything(int(config["seed"]), workers=True)
    dataset_name = config["dataset_name"]
    cls = get_component_with_dicts("dataset", dataset_name)
    params = dict(config.get("dataset_params", {}))
    # Match the construction in mcream_main.run_single_seed.
    if "FMNIST" in dataset_name:
        dm = cls(
            **params,
            seed=int(config["seed"]),
            full_concepts=(dataset_name == "Complete_Concept_FMNIST"),
        )
    else:
        dm = cls(**params)
    cache_dir = config.get("feature_cache_dir")
    if cache_dir:
        cache_dir = resolve(root, cache_dir)
        missing = [name for name in ("train.pt", "test.pt") if not (cache_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Feature cache is missing {missing} under {cache_dir}")
        # The fixed-backbone runs train and evaluate using cached features, not images.
        dm = CachedFeatureDataModule(dm, cache_dir)
    dm.setup(stage="fit")
    dm.setup(stage="test")
    return dm


def datamodule_split_dataset(dm, split: str):
    """Return the actual split dataset across the repo's dataset-module APIs."""
    candidates = (
        ("train_dataset", "Fashionmnist_train", "FashionMNIST_train")
        if split == "train" else
        ("test_data", "Fashionmnist_test", "FashionMNIST_test")
    )
    for attribute in candidates:
        if hasattr(dm, attribute):
            return getattr(dm, attribute)
    raise AttributeError(
        f"{type(dm).__name__} has no {split} dataset; checked {candidates}. "
        "Ensure setup(stage='fit'/'test') ran successfully."
    )


def unwrap_subset(ds):
    """Unwrap nested Subsets and return the base dataset plus composed row indices."""
    indices = None
    while isinstance(ds, Subset):
        local = np.asarray(ds.indices, dtype=np.int64)
        indices = local if indices is None else local[indices]
        ds = ds.dataset
    return ds, indices


def concept_labels(dm, dataset_key: str, split: str, names: list[str]) -> np.ndarray:
    ds = datamodule_split_dataset(dm, split)
    base, indices = unwrap_subset(ds)
    # Both raw concept datasets and CachedFeatureDataset expose labels as .concepts.
    if hasattr(base, "concepts"):
        raw = dataframe_labels(base.concepts)
        if indices is not None:
            raw = raw[indices]
        elif hasattr(base, "indices"):
            raw = raw[np.asarray(base.indices, dtype=np.int64)]
        return (raw[:, : len(names)] > 0).astype(np.int8)
    if dataset_key == "CelebA":
        columns = [base._attr_idx_map[name] for name in names]
        raw = base.attr[:, columns]
        raw = raw.detach().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
        if indices is not None:
            raw = raw[indices]
        return (raw > 0).astype(np.int8)
    raise AttributeError(f"Cannot read concept labels from {type(base).__name__} for {dataset_key}")


def concepts_for_model(model_config: dict[str, Any]) -> list[str]:
    dag = pd.read_csv(model_config["paths"]["DAG_file"], index_col=0)
    n = int(model_config["hyperparameters_model2"]["num_concepts"])
    return [str(name) for name in dag.index[:n]]


def joint_cell_counts(labels: np.ndarray, a_idx: int, b_idx: int) -> dict[tuple[int, int], int]:
    a = labels[:, a_idx].astype(bool)
    b = labels[:, b_idx].astype(bool)
    return {(av, bv): int(np.sum((a == bool(av)) & (b == bool(bv))))
            for av in (0, 1) for bv in (0, 1)}


def table_for(n: int, a1: int, b1: int, x11: int) -> dict[tuple[int, int], int]:
    return {
        (1, 1): x11,
        (1, 0): a1 - x11,
        (0, 1): b1 - x11,
        (0, 0): n - a1 - b1 + x11,
    }


def feasible_x_bounds(
    n: int, a1: int, b1: int, available: dict[tuple[int, int], int]
) -> tuple[int, int]:
    lower = max(0, a1 + b1 - n, a1 - available[(1, 0)], b1 - available[(0, 1)])
    upper = min(a1, b1, available[(1, 1)], available[(0, 0)] - n + a1 + b1)
    return lower, upper


def make_matched_tables(
    labels: np.ndarray,
    a_idx: int,
    b_idx: int,
    seed: int,
    min_n: int,
    shift_kind: str = "independence",
) -> tuple[dict[str, dict[tuple[int, int], int]], int]:
    """Find largest equal-size ID/independence subsets with identical marginals."""
    available = joint_cell_counts(labels, a_idx, b_idx)
    n_total = len(labels)
    p_a = float(labels[:, a_idx].mean())
    p_b = float(labels[:, b_idx].mean())
    p11 = available[(1, 1)] / n_total
    shift_rates = {
        "independence": None,
        "balanced_50_50": (0.5, 0.5),
        "ninety_ten": (0.9, 0.1),
    }
    if shift_kind not in shift_rates:
        raise ValueError(f"Unsupported shift.kind={shift_kind!r}; choose one of {list(shift_rates)}")
    shift_condition = "shift_independent" if shift_kind == "independence" else f"shift_{shift_kind}"

    for n in range(n_total, min_n - 1, -1):
        a1, b1 = int(round(n * p_a)), int(round(n * p_b))
        lo, hi = feasible_x_bounds(n, a1, b1, available)
        if lo > hi:
            continue
        # Choose the configured shifted joint count while keeping the same
        # integer marginal counts in ID and shift subsets.
        rates = shift_rates[shift_kind]
        if rates is None:
            x_shift = int(round(a1 * b1 / n))
        else:
            r1, r0 = rates
            x_from_a = a1 * r1
            x_from_not_a = b1 - (n - a1) * r0
            x_shift = int(round((x_from_a + x_from_not_a) / 2))
        if not lo <= x_shift <= hi:
            continue
        # ID target preserves the observed joint rate as closely as feasible.
        x_id = min(max(int(round(n * p11)), lo), hi)
        return {
            "id_matched": table_for(n, a1, b1, x_id),
            shift_condition: table_for(n, a1, b1, x_shift),
        }, n
    raise RuntimeError(
        f"No paired ID/{shift_kind} sample of at least {min_n} can be formed; "
        f"test cell counts are {available}"
    )


def sample_indices(
    labels: np.ndarray,
    a_idx: int,
    b_idx: int,
    table: dict[tuple[int, int], int],
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    a, b = labels[:, a_idx], labels[:, b_idx]
    selected: list[int] = []
    for cell, count in table.items():
        if count == 0:
            continue
        candidates = np.flatnonzero((a == cell[0]) & (b == cell[1]))
        if count > len(candidates):
            raise RuntimeError(f"Requested {count} examples from cell {cell}, found {len(candidates)}")
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    rng.shuffle(selected)
    return selected


def edge_statuses(dataset_cfg: dict[str, Any], pair: dict[str, Any], root: Path) -> dict[str, Any]:
    statuses = {}
    a, b = pair["proxy"], pair["target"]
    for variant in dataset_cfg["variants"]:
        config_path = resolve(root, dataset_cfg["model_config_template"].format(variant=variant))
        model_config = load_yaml(config_path)
        dag_path = resolve(root, model_config["paths"]["DAG_file"])
        dag = pd.read_csv(dag_path, index_col=0)
        statuses[variant] = {
            "proxy_to_target": bool(dag.loc[b, a]),
            "target_to_proxy": bool(dag.loc[a, b]),
            "model_config": str(config_path),
            "graph_file": str(dag_path),
        }
    return statuses


def find_checkpoint(config: dict[str, Any], config_path: Path, root: Path) -> Path:
    exp_dir = (
        resolve(root, config["paths"]["default_root_dir"])
        / config["dataset_name"]
        / config["mode"]
        / config["model_name"]
        / config_path.parent.name
        / config["experiment_name"]
    )
    checkpoints = sorted(exp_dir.rglob("*.ckpt")) if exp_dir.exists() else []
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {exp_dir}")
    preferred = [p for p in checkpoints if "best" in p.name.lower()]
    return preferred[0] if preferred else checkpoints[-1]


def load_model(config: dict[str, Any], config_path: Path, root: Path, device: torch.device):
    """Rebuild models using the same cached-feature path as the prior OOD evaluator."""
    checkpoint = find_checkpoint(config, config_path, root)
    dag = pd.read_csv(resolve(root, config["paths"]["DAG_file"]), index_col=0)
    causal_graph = torch.tensor(dag.to_numpy(dtype=bool), dtype=torch.bool)
    softmax_mask = None
    if "softmax_mask" in config["paths"]:
        with resolve(root, config["paths"]["softmax_mask"]).open(encoding="utf-8") as f:
            softmax_mask = json.load(f)

    if config.get("feature_cache_dir"):
        model1 = CachedFeatureBackbone()
    else:
        model_class = get_component_with_dicts("model", config["model_name"])
        backbone_path = resolve(root, config["paths"]["input_model_path"])
        loaded_backbone = model_class.load_from_checkpoint(
            checkpoint_path=backbone_path,
            dataset=config["dataset_name"],
            frozen=True,
        )
        model1 = loaded_backbone.concept_extractor

    hp2 = config["hyperparameters_model2"]
    hp = config.get("hyperparameters", {})
    model2_kwargs = dict(**hp2, causal_graph=causal_graph)
    if softmax_mask is not None:
        model2_kwargs["mutually_exclusive_concepts"] = softmax_mask
    model2 = UtoY_model(**model2_kwargs)
    model = Template_CBM_MultiClass(
        model1, model2,
        num_exogenous=hp2["num_exogenous"],
        num_classes=hp2["num_classes"],
        num_concepts=hp2["num_concepts"],
        num_side_channel=hp2.get("num_side_channel", 0),
        frozen_model1=True,
        concept_representation=hp2.get("concept_representation", "logits"),
        learning_rate=hp.get("learning_rate", 1e-4),
        lambda_weight=hp.get("lambda_weight", 1.0),
        u_ib_enabled=config.get("u_information_bottleneck", {}).get("enabled", False),
        u_ib_lambda=config.get("u_information_bottleneck", {}).get("lambda_weight", 0.0),
        u_ib_noise_std=config.get("u_information_bottleneck", {}).get("noise_std", 1.0),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_core = [key for key in missing if key.startswith(("u_to_CY.", "x_to_u."))]
    if missing_core:
        raise RuntimeError(f"Checkpoint {checkpoint} is missing model weights: {missing_core[:12]}")
    if unexpected:
        print(f"Note: ignoring {len(unexpected)} unrelated checkpoint keys for {checkpoint.name}")
    model.eval().to(device)
    return model, checkpoint


def task_correct(logits: torch.Tensor, truth: torch.Tensor, num_classes: int) -> torch.Tensor:
    if num_classes == 1:
        pred = (torch.sigmoid(logits.reshape(-1)) > 0.5).long()
        return pred == truth.reshape(-1).long()
    return logits.argmax(dim=1) == truth.reshape(-1).long()


@torch.no_grad()
def evaluate_indices(
    model,
    test_dataset,
    indices: list[int],
    batch_size: int,
    workers: int,
    device: torch.device,
    pair: dict[str, Any],
    concept_names: list[str],
) -> dict[str, float]:
    # Lightning's percentile pass can move a module as part of Trainer setup.
    # Use the model's actual parameter device for all batch tensors.
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = device
    loader = DataLoader(
        Subset(test_dataset, indices), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=(model_device.type == "cuda"),
    )
    proxy_idx = concept_names.index(pair["proxy"])
    target_idx = concept_names.index(pair["target"])
    num_classes = model.num_classes
    totals: dict[str, float] = {
        "n": 0, "task_correct": 0, "concept_correct": 0,
        "proxy_correct": 0, "target_correct": 0,
        "proxy_intervention_correct": 0, "target_intervention_correct": 0,
        "pair_intervention_correct": 0,
    }
    for x, concepts, y in loader:
        x = x.to(model_device, non_blocking=True)
        concepts = concepts.to(model_device, non_blocking=True).float()
        y = y.to(model_device, non_blocking=True)
        logits, predicted_concepts = model(x)
        bsz = len(y)
        totals["n"] += bsz
        totals["task_correct"] += task_correct(logits, y, num_classes).sum().item()
        correct = (predicted_concepts > 0.5) == (concepts > 0.5)
        totals["concept_correct"] += correct.sum().item()
        totals["proxy_correct"] += correct[:, proxy_idx].sum().item()
        totals["target_correct"] += correct[:, target_idx].sum().item()

        # Oracle/direct intervention: replace predicted concept(s) with the
        # ground-truth label(s) for these held-out test images, then recompute Y.
        # This is the repo's simple CREAM intervention (no C->C propagation).
        u = model.x_to_u(x)
        true_for_model = concepts
        if model.concept_representation not in ("hard", "group_hard"):
            true_for_model = model._convert_hard_interventions_to_soft(concepts)
        for key, selected in (("proxy", [proxy_idx]), ("target", [target_idx]),
                              ("pair", [proxy_idx, target_idx])):
            mask = torch.zeros_like(concepts, dtype=torch.bool)
            mask[:, selected] = True
            intervention_output = model.u_to_CY.forward_with_interventions(
                x=u, true_concepts=true_for_model, intervention_mask=mask
            )
            # This project's UtoY_model returns (task_logits, concepts). Use the
            # first result so the evaluator also tolerates compatible 3-value APIs.
            y_int = intervention_output[0]
            totals[f"{key}_intervention_correct"] += task_correct(y_int, y, num_classes).sum().item()

    n = max(int(totals["n"]), 1)
    return {
        "n": int(totals["n"]),
        "task_accuracy": totals["task_correct"] / n,
        "concept_accuracy": totals["concept_correct"] / (n * len(concept_names)),
        "proxy_concept_accuracy": totals["proxy_correct"] / n,
        "target_concept_accuracy": totals["target_correct"] / n,
        "proxy_intervention_task_accuracy": totals["proxy_intervention_correct"] / n,
        "target_intervention_task_accuracy": totals["target_intervention_correct"] / n,
        "pair_intervention_task_accuracy": totals["pair_intervention_correct"] / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run_cfg = load_yaml(resolve(root, args.config))
    output_dir = resolve(root, run_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(run_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    for dataset_key, dataset_cfg in run_cfg["datasets"].items():
        dataset_output_dir = output_dir / dataset_key
        dataset_output_dir.mkdir(parents=True, exist_ok=True)
        dataset_metadata_rows: list[dict[str, Any]] = []
        dataset_result_rows: list[dict[str, Any]] = []
        base_config_path = resolve(
            root, dataset_cfg["model_config_template"].format(variant=dataset_cfg["variants"][0])
        )
        base_config = load_yaml(base_config_path)
        dm = build_datamodule(base_config, dataset_key, root)
        train_labels_full = concept_labels(dm, dataset_key, "train", dataset_cfg["concept_names"])
        test_labels = concept_labels(dm, dataset_key, "test", dataset_cfg["concept_names"])
        concept_names = list(dataset_cfg["concept_names"])
        if len(concept_names) != int(base_config["hyperparameters_model2"]["num_concepts"]):
            raise ValueError(f"Configured concepts do not match model: {dataset_key}")

        pair_plans = {}
        for pair in dataset_cfg["pairs"]:
            a_idx, b_idx = concept_names.index(pair["proxy"]), concept_names.index(pair["target"])
            edges = edge_statuses(dataset_cfg, pair, root)
            try:
                tables, paired_n = make_matched_tables(
                    test_labels, a_idx, b_idx,
                    int(run_cfg["seed"]) + int(pair["seed_offset"]),
                    int(run_cfg["min_paired_samples"]),
                    str(run_cfg.get("shift", {}).get("kind", "independence")),
                )
            except RuntimeError as exc:
                # Preserve the audit result and continue other pairs. If a joint
                # label cell is absent, no subset of unchanged test examples can
                # realize a shift requiring that cell.
                unavailable = joint_cell_counts(test_labels, a_idx, b_idx)
                failed_metadata = {
                    "dataset": dataset_key, "pair": pair["key"],
                    "proxy": pair["proxy"], "target": pair["target"],
                    "train_correlation": float(np.corrcoef(train_labels_full[:, a_idx], train_labels_full[:, b_idx])[0, 1]),
                    "test_correlation": float(np.corrcoef(test_labels[:, a_idx], test_labels[:, b_idx])[0, 1]),
                    "train_n": len(train_labels_full), "test_n": len(test_labels),
                    "paired_n": 0,
                    "shift_kind": str(run_cfg.get("shift", {}).get("kind", "independence")),
                    "test_n11": unavailable[(1, 1)], "test_n10": unavailable[(1, 0)],
                    "test_n01": unavailable[(0, 1)], "test_n00": unavailable[(0, 0)],
                    "graph_edges_json": json.dumps(edges),
                    "status": "infeasible_from_existing_test_examples",
                    "feasibility_error": str(exc),
                }
                dataset_metadata_rows.append(failed_metadata)
                pd.DataFrame(dataset_metadata_rows).to_csv(dataset_output_dir / "pair_metadata.csv", index=False)
                print(f"Skipping {dataset_key}/{pair['key']}: {exc}")
                continue
            samples = {
                name: sample_indices(test_labels, a_idx, b_idx, table,
                                     int(run_cfg["seed"]) + int(pair["seed_offset"]) + offset)
                for (name, table), offset in zip(tables.items(), (101, 202))
            }
            shift_table = next(v for k, v in tables.items() if k.startswith("shift_"))
            shift_n_a1 = shift_table[(1, 1)] + shift_table[(1, 0)]
            shift_n_a0 = shift_table[(0, 1)] + shift_table[(0, 0)]
            metadata = {
                "dataset": dataset_key, "pair": pair["key"],
                "proxy": pair["proxy"], "target": pair["target"],
                "train_correlation": float(np.corrcoef(train_labels_full[:, a_idx], train_labels_full[:, b_idx])[0, 1]),
                "test_correlation": float(np.corrcoef(test_labels[:, a_idx], test_labels[:, b_idx])[0, 1]),
                "train_n": len(train_labels_full), "test_n": len(test_labels),
                "paired_n": paired_n,
                "status": "feasible",
                "feasibility_error": "",
                "shift_kind": str(run_cfg.get("shift", {}).get("kind", "independence")),
                "shift_p_target_given_proxy": shift_table[(1, 1)] / max(shift_n_a1, 1),
                "shift_p_target_given_not_proxy": shift_table[(0, 1)] / max(shift_n_a0, 1),
                "test_n11": int(joint_cell_counts(test_labels, a_idx, b_idx)[(1, 1)]),
                "test_n10": int(joint_cell_counts(test_labels, a_idx, b_idx)[(1, 0)]),
                "test_n01": int(joint_cell_counts(test_labels, a_idx, b_idx)[(0, 1)]),
                "test_n00": int(joint_cell_counts(test_labels, a_idx, b_idx)[(0, 0)]),
                "paired_proxy_positive": int(round(paired_n * float(test_labels[:, a_idx].mean()))),
                "paired_target_positive": int(round(paired_n * float(test_labels[:, b_idx].mean()))),
                "id_matched_cells_json": json.dumps({f"{a}{b}": n for (a, b), n in tables["id_matched"].items()}),
                "shift_cells_json": json.dumps({f"{a}{b}": n for (a, b), n in shift_table.items()}),
                "graph_edges_json": json.dumps(edges),
            }
            dataset_metadata_rows.append(metadata)
            pd.DataFrame(dataset_metadata_rows).to_csv(dataset_output_dir / "pair_metadata.csv", index=False)
            pair_dir = dataset_output_dir / pair["key"]
            pair_dir.mkdir(parents=True, exist_ok=True)
            sample_rows = []
            for condition, indices in samples.items():
                sample_rows.extend({"condition": condition, "test_index": i} for i in indices)
            pd.DataFrame(sample_rows).to_csv(pair_dir / "sample_indices.csv", index=False)
            pair_plans[pair["key"]] = (pair, samples, edges, paired_n)

        if not pair_plans:
            # Keep a readable, header-only metrics file for the results notebook.
            metric_columns = [
                "dataset", "pair", "proxy", "target", "variant",
                "proxy_to_target_edge", "target_to_proxy_edge", "condition", "checkpoint",
                "n", "task_accuracy", "concept_accuracy", "proxy_concept_accuracy",
                "target_concept_accuracy", "proxy_intervention_task_accuracy",
                "target_intervention_task_accuracy", "pair_intervention_task_accuracy",
                "proxy_intervention_delta", "target_intervention_delta", "pair_intervention_delta",
            ]
            pd.DataFrame(columns=metric_columns).to_csv(dataset_output_dir / "metrics.csv", index=False)
            print(f"No feasible paired shift for {dataset_key}; see pair_metadata.csv")
            continue

        for variant in dataset_cfg["variants"]:
            config_path = resolve(root, dataset_cfg["model_config_template"].format(variant=variant))
            model_config = load_yaml(config_path)
            model, checkpoint = load_model(model_config, config_path, root, device)
            print(f"Loaded {dataset_key} {variant}: {checkpoint}")
            percentile_df = save_activation_percentiles(
                dm, model_config["dataset_name"], model,
                resolve(root, model_config["paths"]["DAG_file"]),
            )
            model.intervention_percentile_df = percentile_df
            # Trainer.test may alter placement; restore a consistent device before
            # the direct, non-Lightning evaluation loop.
            model.to(device).eval()
            for pair_key, (pair, samples, edges, paired_n) in pair_plans.items():
                pair_dir = output_dir / dataset_key / pair_key
                conditions = {"original_test": list(range(len(test_labels))), **samples}
                for condition, indices in conditions.items():
                    metrics = evaluate_indices(
                        model, dm.test_data, indices,
                        int(run_cfg.get("batch_size", 256)),
                        int(run_cfg.get("workers", 2)), device, pair, concept_names,
                    )
                    row = {
                        "dataset": dataset_key, "pair": pair_key,
                        "proxy": pair["proxy"], "target": pair["target"],
                        "variant": variant,
                        "proxy_to_target_edge": edges[variant]["proxy_to_target"],
                        "target_to_proxy_edge": edges[variant]["target_to_proxy"],
                        "condition": condition, "checkpoint": str(checkpoint),
                        **metrics,
                        "proxy_intervention_delta": metrics["proxy_intervention_task_accuracy"] - metrics["task_accuracy"],
                        "target_intervention_delta": metrics["target_intervention_task_accuracy"] - metrics["task_accuracy"],
                        "pair_intervention_delta": metrics["pair_intervention_task_accuracy"] - metrics["task_accuracy"],
                    }
                    dataset_result_rows.append(row)
                    pd.DataFrame(dataset_result_rows).to_csv(dataset_output_dir / "metrics.csv", index=False)
                    print(f"{dataset_key}/{pair_key}/{variant}/{condition}: "
                          f"task_acc={metrics['task_accuracy']:.4f}, n={metrics['n']}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        pd.DataFrame(dataset_metadata_rows).to_csv(dataset_output_dir / "pair_metadata.csv", index=False)
        pd.DataFrame(dataset_result_rows).to_csv(dataset_output_dir / "metrics.csv", index=False)
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
