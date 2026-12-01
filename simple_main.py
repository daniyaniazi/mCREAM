import argparse
import pytorch_lightning as pl
import torch
from src.models import (
    Template_CBM_MultiClass,
    UtoY_model,
    X2C_model,
)
from src.utils import get_component_with_dicts, load_config, dict_to_csv, run_benchmark
from src.fixed_feature_cache import CachedFeatureBackbone, CachedFeatureDataModule
from pathlib import Path
import time
from pandas import read_csv
# from pytorch_lightning.callbacks.early_stopping import EarlyStopping


def load_shared_u2c_weights(model2, reference_path: str) -> None:
    payload = torch.load(reference_path, map_location="cpu", weights_only=False)
    expected_dims = (model2.num_concepts, model2.num_exogenous - model2.num_side_channel)
    if expected_dims != (payload["num_concepts"], payload["input_dim"]):
        raise ValueError(
            "Shared U2C dimensions do not match this run: "
            f"reference={(payload['num_concepts'], payload['input_dim'])}, "
            f"run={expected_dims}"
        )

    source = payload["state_dict"]
    source_weight = source["weight"]
    target_weights = [
        (name, parameter)
        for name, parameter in model2.u2c_model.named_parameters()
        if parameter.ndim == 2 and tuple(parameter.shape) == tuple(source_weight.shape)
    ]
    if len(target_weights) != 1:
        raise ValueError(
            "Expected exactly one U2C weight matrix matching the shared reference; "
            f"found {[name for name, _ in target_weights]} for "
            f"source shape={tuple(source_weight.shape)}"
        )

    weight_name, target_weight = target_weights[0]
    with torch.no_grad():
        target_weight.copy_(source_weight)
        if "bias" in source:
            target_biases = [
                parameter
                for parameter in model2.u2c_model.parameters()
                if parameter.ndim == 1
                and tuple(parameter.shape) == tuple(source["bias"].shape)
            ]
            if len(target_biases) != 1:
                raise ValueError(
                    "Expected exactly one U2C bias matching the shared reference; "
                    f"found {len(target_biases)}"
                )
            target_biases[0].copy_(source["bias"])

    for parameter in model2.u2c_model.parameters():
        parameter.requires_grad_(False)
    print(f"Loaded and froze shared U2C weights: {reference_path}")


def interventions(model, dataset, config, pl_results_dir):
    from src.saving_intermediate_utils import save_activation_percentiles
    from json import load

    if config["hyperparameters_model2"]["concept_representation"] in (
        "group_soft",
        "soft",
        "logits",
    ):
        # get the dataframe with the 95th and 5th percentiles of the concepts
        intervention_percentiles_df = save_activation_percentiles(
            dataset=dataset,
            dataset_name=config["dataset_name"],
            model=model,
            DAG_path=config["paths"]["DAG_file"],
        )
        model.intervention_percentile_df = intervention_percentiles_df

    model.interventions = True
    max_epochs = config["trainer_param"]["max_epochs"]
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        default_root_dir=pl_results_dir,
        enable_progress_bar=False,
        # Intervention evaluation can hit CUDA ops that do not have deterministic
        # kernels on CelebA. Keep training seeded, but do not let this post-hoc
        # evaluation crash before intervention_results.csv is written.
        deterministic=False,
        logger=False,
    )
    all_results = []  # collect everything here for one run

    for group_interventions in (True, False):
        if group_interventions is True and "softmax_mask" in config["paths"]:
            if config["dataset_name"] == "CelebA":
                continue  # CELEBA DOES NOT HAVE GROUP INTERVENTIONS

            if "softmax_mask" in config["paths"]:
                with open(config["paths"]["softmax_mask"], "r") as file:
                    softmax_mask = load(file)
                total_interventions = len(softmax_mask)
        elif group_interventions is True and "softmax_mask" not in config["paths"]:
            continue
        else:
            total_interventions = config["hyperparameters_model2"]["num_concepts"]
        model.u_to_CY.group_interventions = group_interventions

        for num_interventions in range(
            total_interventions + 1
        ):  # added +1 because of range
            model.num_interventions = num_interventions

            trainer.test(
                model, dataloaders=dataset, verbose=False
            )  # test the model immediately
            test_metrics = {
                key: value.item() for key, value in trainer.callback_metrics.items()
            }

            # store one "block" of results
            all_results.append(
                {
                    "group_interventions": group_interventions,
                    "num_interventions": num_interventions,
                    "metrics": test_metrics,
                }
            )

    return all_results


def my_main(config_path: Path) -> None:
    gradient_clip_val = None  # used for gradient clipping
    gradient_clip_algorithm = None  # used for gradient clipping
    config = load_config(config_path)
    config_path = Path(config_path)
    # Use experiment_name from config if present (avoids truncation for long names
    # like cream_noisy_deletion_medium_expert0 which would all collapse to "cream_noisy").
    # Fall back to the original 2-part truncation for backward compatibility.
    experiment_name_from_config = config.get("experiment_name", None)
    if experiment_name_from_config:
        config_simple_name_version = experiment_name_from_config
    else:
        config_simple_name_version = (
            config_path.stem.split("_")[0] + "_" + config_path.stem.split("_")[1]
        )
    config_folder = config_path.parent.name

    # Load configuration

    # Variables from config
    seed = config["seed"]

    # Dataset variables
    dataset_name = config["dataset_name"]
    batch_size = config["dataset_params"]["batch_size"]
    workers = config["dataset_params"]["workers"]

    # model variables
    model_name = config["model_name"]
    hyperparams = config["hyperparameters"]

    # trainer variables
    mode = config["mode"]
    max_epochs = config["trainer_param"]["max_epochs"]

    default_root_dir = (
        Path(config["paths"]["default_root_dir"])
        / dataset_name
        / mode
        / model_name
        / config_folder
    )
    # Per-experiment metrics dir: <exp_name>/last_metrics/ so the notebook can find it
    metrics_dir = default_root_dir / config_simple_name_version / Path(config["paths"]["metric_dir"])

    # Seed the randomness
    pl.seed_everything(seed, workers=True)

    dataset_class = get_component_with_dicts("dataset", dataset_name)

    if "FMNIST" in dataset_name:  # FMNIST has seed in its constructor
        if dataset_name == "Complete_Concept_FMNIST":
            dataset = dataset_class(
                **config["dataset_params"], seed=seed, full_concepts=True
            )
        else:
            dataset = dataset_class(**config["dataset_params"], seed=seed)
    else:
        dataset = dataset_class(**config["dataset_params"])

    feature_cache_dir = config.get("feature_cache_dir")
    if feature_cache_dir:
        dataset = CachedFeatureDataModule(dataset, feature_cache_dir)

    model_class = get_component_with_dicts("model", model_name)

    if "train" in mode:  ## Training a "Standard" model
        if mode == "train_x2y":
            checkpoint_path = Path(config["paths"]["input_model_path"])
            pretrained_model = model_class.load_from_checkpoint(
                checkpoint_path=checkpoint_path, dataset=dataset_name, **hyperparams
            )
            model = pretrained_model
        elif mode == "train_backbone":
            model = model_class(**hyperparams)

            dataset = dataset_class(
                **config["dataset_params"],
                seed=seed,
            )  # load dataset without the labels

        else:  ## Training our part architectures
            if mode == "train_x2c":
                dataset = dataset_class(
                    workers=workers,
                    batch_size=batch_size,
                    seed=seed,
                    return_labels=config["dataset_params"]["return_labels"],
                )  # load dataset without the labels
                if "input_model_path" not in config["paths"]:  # training from scratch
                    model = model_class
                else:  # using pretrained model
                    checkpoint_path = Path(config["paths"]["input_model_path"])
                    pretrained_model = model_class.load_from_checkpoint(
                        checkpoint_path=checkpoint_path,
                    )
                    model = X2C_model(
                        hyperparams["learning_rate"],
                        hyperparams["num_classes"],
                        pretrained_model=pretrained_model,
                        concept_indexes=config["concept_indexes"],
                    )

            elif mode == "train_c2y":
                if "DAG_file" in config["paths"]:
                    df = read_csv(config["paths"]["DAG_file"], index_col=0)
                    # Convert the DataFrame to a NumPy array, then to a boolean (torch.bool) tensor
                    whole_causal_graph = torch.tensor(df.values, dtype=torch.bool)
                    if "softmax_mask" in config["paths"]:
                        from json import load

                        with open(config["paths"]["softmax_mask"], "r") as file:
                            softmax_mask = load(file)
                        model = model_class(
                            **hyperparams,
                            causal_graph=whole_causal_graph,
                            mutually_exclusive_concepts=softmax_mask,
                        )
                    else:
                        model = model_class(
                            **hyperparams, causal_graph=whole_causal_graph
                        )

                else:
                    model = model_class(**hyperparams)

            elif mode == "train_cbm":
                # first model
                if feature_cache_dir:
                    model1 = CachedFeatureBackbone()
                elif "input_model_path" not in config["paths"]:
                    # training from scratch
                    hyperparams_model1 = {
                        "num_classes": config["hyperparameters_model2"]["num_classes"],
                        "learning_rate": config["hyperparameters"]["learning_rate"],
                    }
                    # The normal CelebA setup initializes ResNet-18 from
                    # ImageNet. Allow a controlled random initialization for
                    # data-ablation experiments without changing old configs.
                    if dataset_name == "CelebA" and "backbone_init" in config:
                        if config["backbone_init"] not in ("random", "imagenet"):
                            raise ValueError(
                                "backbone_init must be 'random' or 'imagenet', got "
                                f"{config['backbone_init']!r}"
                            )
                        hyperparams_model1["use_pretrained_weights"] = (
                            config["backbone_init"] == "imagenet"
                        )
                    model1 = model_class(**hyperparams_model1)
                else:  # using pretrained model (Resnet)
                    checkpoint_path = Path(config["paths"]["input_model_path"])
                    pretrained_model = model_class.load_from_checkpoint(
                        checkpoint_path=checkpoint_path,
                        dataset=dataset_name,
                        frozen=config["hyperparameters"]["frozen_model1"],
                    )
                    model1 = pretrained_model

                # second model
                hyperparams_model2 = config["hyperparameters_model2"]
                if "DAG_file" in config["paths"]:
                    df_dag = read_csv(config["paths"]["DAG_file"], index_col=0)
                    # Convert the DataFrame to a NumPy array, then to a boolean (torch.bool) tensor
                    whole_causal_graph = torch.tensor(df_dag.values, dtype=torch.bool)
                    softmax_mask = None
                    if "softmax_mask" in config["paths"]:
                        from json import load

                        with open(config["paths"]["softmax_mask"], "r") as file:
                            softmax_mask = load(file)
                    if softmax_mask is not None:
                        model2 = UtoY_model(
                            **hyperparams_model2,
                            causal_graph=whole_causal_graph,
                            mutually_exclusive_concepts=softmax_mask,
                        )
                    else:
                        model2 = UtoY_model(
                            **hyperparams_model2, causal_graph=whole_causal_graph
                        )

                else:
                    softmax_mask = None
                    if "softmax_mask" in config["paths"]:
                        from json import load

                        with open(config["paths"]["softmax_mask"], "r") as file:
                            softmax_mask = load(file)
                    model2 = UtoY_model(
                        **hyperparams_model2,
                        mutually_exclusive_concepts=softmax_mask,
                    )

                shared_u2u_file = config["paths"].get("shared_u2u_file")
                if shared_u2u_file:
                    u2u_payload = torch.load(
                        shared_u2u_file, map_location="cpu", weights_only=False
                    )
                    expected_dims = (
                        model2.num_exogenous,
                        model2.num_side_channel,
                        model2.previous_model_output_size,
                    )
                    reference_dims = (
                        u2u_payload["num_exogenous"],
                        u2u_payload["num_side_channel"],
                        u2u_payload["previous_model_output_size"],
                    )
                    if expected_dims != reference_dims:
                        raise ValueError(
                            "Shared U2U dimensions do not match this run: "
                            f"reference={reference_dims}, run={expected_dims}"
                        )
                    model2.u2u_model.load_state_dict(
                        u2u_payload["state_dict"], strict=True
                    )
                    for parameter in model2.u2u_model.parameters():
                        parameter.requires_grad_(False)
                    print(f"Loaded frozen shared U2U weights: {shared_u2u_file}")

                shared_u2c_file = config["paths"].get("shared_u2c_file")
                if shared_u2c_file:
                    load_shared_u2c_weights(model2, shared_u2c_file)

                debug_masking_config = config.get("debug_masking", {})
                if isinstance(debug_masking_config, bool):
                    debug_masking_config = {"enabled": debug_masking_config}
                if debug_masking_config.get("enabled", False):
                    debug_log_path = Path(
                        debug_masking_config.get(
                            "log_path",
                            default_root_dir
                            / config_simple_name_version
                            / "mask_debug.log",
                        )
                    )
                    save_debug_tensors = debug_masking_config.get("save_tensors", True)
                    tensor_capture_path = Path(
                        debug_masking_config.get(
                            "tensor_path",
                            debug_log_path.with_name("mask_debug_tensors.pt"),
                        )
                    )
                    sanity_metadata = config.get("sanity_check", {}) or {}
                    model2.configure_mask_debug(
                        log_path=str(debug_log_path),
                        experiment_name=config_simple_name_version,
                        dag_path=config["paths"].get("DAG_file", "<no DAG file>"),
                        node_names=(
                            [str(name) for name in df_dag.index]
                            if "DAG_file" in config["paths"]
                            else None
                        ),
                        max_forwards=debug_masking_config.get("max_forwards", 2),
                        tensor_capture_path=(
                            str(tensor_capture_path) if save_debug_tensors else None
                        ),
                        tensor_capture_max_batches=debug_masking_config.get(
                            "tensor_capture_max_batches", 2
                        ),
                        tensor_capture_metadata={
                            "dataset": config.get("dataset_name"),
                            "seed": config.get("seed"),
                            "experiment_name": config_simple_name_version,
                            "family": sanity_metadata.get("source_experiment_type"),
                            "variant": sanity_metadata.get("graph_variant"),
                            "condition": (
                                "fixed_u2u_fixed_u2c"
                                if config["paths"].get("shared_u2u_file")
                                and config["paths"].get("shared_u2c_file")
                                else "fixed_u2c_only"
                                if config["paths"].get("shared_u2c_file")
                                else "fixed_u2u"
                                if config["paths"].get("shared_u2u_file")
                                else "fixed_backbone_only"
                                if feature_cache_dir
                                else "standard"
                            ),
                            "dag_file": config["paths"].get("DAG_file"),
                            "config_path": str(config_path),
                            "node_names": (
                                [str(name) for name in df_dag.index]
                                if "DAG_file" in config["paths"]
                                else None
                            ),
                        },
                    )
                    print(f"Masking debug log: {debug_log_path}")
                    if save_debug_tensors:
                        print(f"Masking debug tensors: {tensor_capture_path}")

                num_hyperparameters = {
                    key: hyperparams_model2[key]
                    for key in [
                        "num_classes",
                        "num_exogenous",
                        "num_side_channel",
                        "num_concepts",
                        "concept_representation",
                    ]
                }

                if config["hyperparameters_model2"]["concept_representation"] in (
                    "hard",
                    "group_hard",
                ):
                    gradient_clip_val = 100
                    gradient_clip_algorithm = "norm"

                model = Template_CBM_MultiClass(
                    model1.concept_extractor,
                    model2,
                    **num_hyperparameters,
                    **hyperparams,
                    u_ib_enabled=config.get("u_information_bottleneck", {}).get("enabled", False),
                    u_ib_lambda=config.get("u_information_bottleneck", {}).get("lambda_weight", 0.0),
                    u_ib_noise_std=config.get("u_information_bottleneck", {}).get("noise_std", 1.0),
                )

        # training time
        from pytorch_lightning.callbacks import LearningRateMonitor

        callback_list = []
        lr_monitor = LearningRateMonitor(logging_interval="step")
        callback_list.append(lr_monitor)

        trainer = pl.Trainer(
            max_epochs=max_epochs,
            default_root_dir=default_root_dir / config_simple_name_version,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
            callbacks=callback_list,
            enable_progress_bar=False,
            # limit_train_batches=2,
            # limit_val_batches=2,
            # limit_test_batches=2,
        )
        pl_checkpoint_path = trainer.logger.log_dir

        # model training/validation
        torch.cuda.synchronize()
        starting_time = time.perf_counter()
        trainer.fit(model, dataset)
        shared_u2u_output = config.get("save_u2u_reference")
        if shared_u2u_output:
            target = Path(shared_u2u_output)
            target.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.u_to_CY.u2u_model.state_dict(),
                    "num_exogenous": model.u_to_CY.num_exogenous,
                    "num_side_channel": model.u_to_CY.num_side_channel,
                    "previous_model_output_size": model.u_to_CY.previous_model_output_size,
                },
                target,
            )
            print(f"Saved graph-free shared U2U weights: {target}")
        shared_u2c_output = config.get("save_u2c_reference")
        if shared_u2c_output:
            target = Path(shared_u2c_output)
            target.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.u_to_CY.u2c_model.state_dict(),
                    "num_concepts": model.u_to_CY.num_concepts,
                    "input_dim": model.u_to_CY.num_exogenous
                    - model.u_to_CY.num_side_channel,
                },
                target,
            )
            print(f"Saved graph-free shared U2C weights: {target}")
        torch.cuda.synchronize()
        process_end_time = time.perf_counter()

        training_validation_time = process_end_time - starting_time

        val_train_metrics = {
            key: value.item() for key, value in trainer.callback_metrics.items()
        }  # returns whatever i log, not their tensors

        # model testing
        torch.cuda.synchronize()
        starting_time = time.perf_counter()
        tensor_capture_model = model.u_to_CY
        capture_enabled = bool(tensor_capture_model.debug_tensor_capture_path)
        if capture_enabled:
            tensor_capture_model.begin_mask_debug_tensor_capture()
        try:
            trainer.test(model, dataloaders=dataset)  # test the model immediately
        finally:
            if capture_enabled:
                capture_metrics = {}
                for key, value in trainer.callback_metrics.items():
                    if not key.startswith("test_"):
                        continue
                    try:
                        capture_metrics[key] = float(value.detach().cpu().item())
                    except (AttributeError, RuntimeError, ValueError):
                        continue
                saved_capture = tensor_capture_model.finish_mask_debug_tensor_capture(
                    capture_metrics
                )
                if saved_capture:
                    print(f"Saved masking activation tensors: {saved_capture}")
        torch.cuda.synchronize()
        process_end_time = time.perf_counter()
        test_time = process_end_time - starting_time
        test_metrics = {
            key: value.item() for key, value in trainer.callback_metrics.items()
        }
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        from src.utils import count_maskedmlp_params

        disconnected_weights = count_maskedmlp_params(model)
        num_params -= disconnected_weights

        results = {
            "max_epochs": max_epochs,
            "seed": config["seed"],
            "experiment_name": config_simple_name_version,
            "train_val_time": training_validation_time / 60.0,  # minutes
            "test_time": test_time / 60.0,  # minutes
            "num_trainable_parameters": num_params,
            **val_train_metrics,  # unpacks the validation/training metrics dictionary
            **test_metrics,  # unpacks the test metrics dictionary
            **model.hparams,
        }

        # Export per-concept test accuracy in a readable long-form table. The
        # metric keys use concept indices; DAG row labels provide display names.
        num_concepts = config.get("hyperparameters_model2", {}).get("num_concepts", 0)
        concept_names = list(getattr(dataset, "concept_names", []) or [])
        if not concept_names and config["paths"].get("DAG_file"):
            concept_names = read_csv(config["paths"]["DAG_file"], index_col=0).index.astype(str).tolist()
        individual_accuracy_rows = []
        for concept_idx in range(num_concepts):
            metric_name = f"test_concept_accuracy_{concept_idx:03d}"
            if metric_name not in results:
                continue
            concept_name = (
                str(concept_names[concept_idx])
                if concept_idx < len(concept_names)
                else f"concept_{concept_idx:03d}"
            )
            individual_accuracy_rows.append(
                {
                    "concept_index": concept_idx,
                    "concept_name": concept_name,
                    "test_concept_accuracy": results[metric_name],
                }
            )
        if individual_accuracy_rows:
            import csv as _csv

            metrics_dir.mkdir(parents=True, exist_ok=True)
            per_concept_path = metrics_dir / f"{config_path.stem}_per_concept_accuracy.csv"
            with per_concept_path.open("w", newline="", encoding="utf-8") as handle:
                writer = _csv.DictWriter(handle, fieldnames=individual_accuracy_rows[0].keys())
                writer.writeheader()
                writer.writerows(individual_accuracy_rows)
            print(f"Saved per-concept test accuracies: {per_concept_path}")

        odd_concept_summary = getattr(dataset, "odd_concept_filter_summary", None)
        if odd_concept_summary:
            metrics_dir.mkdir(parents=True, exist_ok=True)
            from pandas import DataFrame as _DataFrame
            filter_summary_path = metrics_dir / f"{config_path.stem}_odd_concept_filter.csv"
            _DataFrame([odd_concept_summary]).to_csv(filter_summary_path, index=False)
            print(f"Saved odd-concept training filter summary: {filter_summary_path}")

        ### efficiency metrics
        if config["mode"] not in ("train_x2y", "train_c2y", "train_backbone"):
            benchmark_results = run_benchmark(model, dataset.test_dataloader())

            results.update(benchmark_results)

            if "DAG_file" in config["paths"]:
                from src.saving_intermediate_utils import save_intermediate_values

                train_latent = save_intermediate_values(
                    dataset=dataset,
                    dataset_name=dataset_name,
                    model=model,
                    training_set=True,
                    DAG_path=config["paths"]["DAG_file"],
                    seed=config["seed"],
                    save_directory=pl_checkpoint_path,
                )

                test_latent = save_intermediate_values(
                    dataset=dataset,
                    dataset_name=dataset_name,
                    model=model,
                    training_set=False,
                    DAG_path=config["paths"]["DAG_file"],
                    seed=config["seed"],
                    save_directory=pl_checkpoint_path,
                )
            else:
                print("No DAG_file configured; skipping DAG-labeled intermediate exports.")

        ### Side channel metrics
        if "hyperparameters_model2" in config and (
            config["hyperparameters_model2"]["num_side_channel"] > 0
            or config["hyperparameters_model2"].get("side_dropout", False)
        ):
            import sage
            from torch import nn

            from src.sage_importance_functions import (
                prepare_shap_data,
                group_importance_metric,
            )

            from src.diff_permutation_estimator import (
                PermutationEstimator as my_PermutationEstimator,
            )
            from src.PFI_accuracy import PFI_accuracies

            print("now doing testing with removed side channel:")
            trainer.predict(model, dataloaders=dataset)  # test the model immediately
            results["test_dropout_task_accuracy"] = model.dropout_test_acc.item()

            num_concepts = config["hyperparameters_model2"]["num_concepts"]

            print("PFI importances")
            concept_dropped_score, side_dropped_score = PFI_accuracies(
                model.u_to_CY.last_layer, test_latent[0], num_concepts, repeat=100
            )
            PFI_concept_importance = (
                results["test_task_accuracy"] - concept_dropped_score
            )
            PFI_side_importance = results["test_task_accuracy"] - side_dropped_score
            print("PFI concept importance:", PFI_concept_importance)
            results["PFI_concept_importance"] = PFI_concept_importance
            print("PFI side importance:", PFI_side_importance)
            results["PFI_side_importance"] = PFI_side_importance

        ### interventions
        if (
            config["mode"] not in ("train_x2y", "train_backbone")
            and "DAG_file" in config["paths"]
        ):  # graph-dependent intervention analysis
            # Enable debug logging for intervention comparison
            import os as _os
            _debug_log = str(Path(pl_checkpoint_path) / "intervention_debug_cream.txt")
            _os.makedirs(str(Path(pl_checkpoint_path)), exist_ok=True)
            model.u_to_CY._debug_interventions = True
            model.u_to_CY._debug_log_path = _debug_log
            print(f"Intervention debug log: {_debug_log}")
            try:
                intervention_results = interventions(
                    model,
                    dataset,
                    config,
                    default_root_dir / config_simple_name_version,
                )
                results.update({"intervention_results": intervention_results})
                # Save as a separate CSV so the analysis notebook can find it via rglob
                import csv as _csv, ast as _ast
                _iv_path = Path(pl_checkpoint_path) / "intervention_results.csv"
                _iv_rows = intervention_results if isinstance(intervention_results, list) else _ast.literal_eval(str(intervention_results))
                if _iv_rows:
                    _iv_flat = [{"group_interventions": r["group_interventions"], "num_interventions": r["metrics"]["num_interventions"], **{k: v for k, v in r["metrics"].items() if k != "num_interventions"}} for r in _iv_rows]
                    with open(_iv_path, "w", newline="") as _f:
                        _w = _csv.DictWriter(_f, fieldnames=_iv_flat[0].keys())
                        _w.writeheader(); _w.writerows(_iv_flat)
            except Exception as _e:
                print(f"WARNING: interventions failed: {_e}")

        ### SAGE attribution (run after interventions so intervention CSVs are saved first)
        if "hyperparameters_model2" in config and (
            config["hyperparameters_model2"]["num_side_channel"] > 0
            or config["hyperparameters_model2"].get("side_dropout", False)
        ):
            print("Saving accuracy/intervention metrics before SAGE.")
            dict_to_csv(results, metrics_dir, config_path)
            print("\nStarting SAGE calculation (maximum 3600 seconds)\n")

            def run_sage(concept_set, train_latent, test_latent, config, results):
                if concept_set == "true_concepts":
                    sage_df_train = train_latent[1]
                    sage_df_test = test_latent[1]

                train_x, _, train_group_names, train_groups = prepare_shap_data(
                    sage_df_train
                )
                train_x = train_x.to_numpy()

                test_x, test_y, test_group_names, test_groups = prepare_shap_data(
                    sage_df_test
                )
                test_x = test_x.to_numpy()
                test_y = test_y.to_numpy()

                assert (train_group_names == test_group_names) and (
                    train_groups == test_groups
                )

                if config["hyperparameters_model2"]["num_classes"] == 1:
                    explained_model_with_activation = nn.Sequential(
                        model.u_to_CY.last_layer, nn.Sigmoid()
                    )
                else:
                    explained_model_with_activation = nn.Sequential(
                        model.u_to_CY.last_layer, nn.Softmax(dim=1)
                    )

                twenty_percent_index = int(len(sage_df_train) * 0.2)
                imputer = sage.GroupedMarginalImputer(
                    explained_model_with_activation,
                    train_x[:twenty_percent_index],
                    test_groups,
                )

                sage_n_jobs = max(1, int(workers))
                estimator = my_PermutationEstimator(
                    imputer, "cross entropy", random_state=seed, n_jobs=sage_n_jobs
                )
                sage_values = estimator(
                    test_x,
                    test_y,
                    batch_size=batch_size,
                    thresh=0.05,
                    bar=False,
                    verbose=True,
                    max_time=3600,
                )

                explanation_values = dict(zip(test_group_names, sage_values.values))
                concept_grouped_importance = group_importance_metric(explanation_values)
                side_channel_importance = explanation_values.get("side_channel", 0.0)
                print(
                    "\n\n CCI:",
                    concept_grouped_importance,
                    "\n debugging_sage_metrics_concepts",
                    explanation_values["concepts"],
                    "\n debugging_sage_metrics_side_channel",
                    side_channel_importance,
                )

                results["CCI"] = concept_grouped_importance
                results["debugging_sage_metrics_concepts"] = explanation_values[
                    "concepts"
                ]
                results["debugging_sage_metrics_side_channel"] = (
                    side_channel_importance
                )
                return results

            concept_set = "true_concepts"
            try:
                results = run_sage(
                    concept_set, train_latent, test_latent, config, results
                )
            except Exception as e:
                print(f"SAGE failed: {type(e).__name__}: {e}")
                results["CCI"] = None
                results["debugging_sage_metrics_concepts"] = None
                results["debugging_sage_metrics_side_channel"] = None
                results[concept_set + "_concept_grouped_importance"] = None
                results[concept_set + "_debugging_sage_metrics_concepts"] = None
                results[concept_set + "_debugging_sage_metrics_side_channel"] = None

        dict_to_csv(results, metrics_dir, config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training Script")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the YAML configuration file"
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    print("\nUsing config:", str(args.config))
    my_main(args.config)
