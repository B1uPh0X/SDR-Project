#!/usr/bin/env python3
"""Detailed EDA for the sharded RF_DATASET_PREP output."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing EDA dependencies. Install numpy and matplotlib with "
        "`python3 -m pip install numpy matplotlib`."
    ) from exc


DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "RF_DATASET_PREP"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "rf_prepared_eda"
OUTPUT_FILES = {
    "eda_report.json",
    "capture_summary.csv",
    "example_summary.csv",
    "dataset_overview.png",
    "iq_distributions.png",
    "example_train_iq_spectrogram.png",
    "example_test_iq_spectrogram.png",
    "spectrogram_normalization.png",
    "mean_spectrogram_by_source.png",
}
REQUIRED_KEYS = {
    "spectrogram",
    "source_id",
    "center_frequency_hz",
    "device",
    "capture",
    "split",
    "window_start_sample",
    "augmentation",
    "is_original",
    "spectrogram_mean_db",
    "spectrogram_std_db",
    "iq_rms",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Prepared-data directory (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New directory for reports and plots.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional limit per split for a quicker review run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261208,
        help="Seed used to select examples for plots.",
    )
    return parser.parse_args()


def quantiles(values, probabilities=(0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)):
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {}
    return {
        f"p{int(probability * 100):02d}": float(np.quantile(array, probability))
        for probability in probabilities
    }


def new_group():
    return {
        "examples": 0,
        "original_examples": 0,
        "augmented_examples": 0,
        "captures": set(),
        "iq_rms": [],
        "spec_mean_db": [],
        "spec_std_db": [],
        "iq_mean_i": [],
        "iq_mean_q": [],
        "iq_std_i": [],
        "iq_std_q": [],
        "iq_peak": [],
        "iq_clip_fraction": [],
        "spec_normalized_mean": [],
        "spec_normalized_std": [],
        "spec_min": [],
        "spec_max": [],
        "spec_finite_fraction": [],
        "spectrogram_sum": None,
        "spectrogram_count": 0,
    }


def update_group(group, iq, spectrogram, metadata, is_original):
    count = len(metadata["iq_rms"])
    group["examples"] += count
    group["original_examples"] += int(np.count_nonzero(is_original))
    group["augmented_examples"] += int(count - np.count_nonzero(is_original))
    group["captures"].update(metadata["capture"])
    group["iq_rms"].extend(np.asarray(metadata["iq_rms"], dtype=float).tolist())
    group["spec_mean_db"].extend(
        np.asarray(metadata["spectrogram_mean_db"], dtype=float).tolist()
    )
    group["spec_std_db"].extend(
        np.asarray(metadata["spectrogram_std_db"], dtype=float).tolist()
    )

    normalized_means = []
    normalized_stds = []
    for sample in spectrogram:
        finite = sample[np.isfinite(sample)]
        if finite.size:
            normalized_means.append(float(finite.mean(dtype=np.float64)))
            normalized_stds.append(float(finite.std(dtype=np.float64)))
            group["spec_min"].append(float(finite.min()))
            group["spec_max"].append(float(finite.max()))
            group["spec_finite_fraction"].append(float(finite.size / sample.size))
            if group["spectrogram_sum"] is None:
                group["spectrogram_sum"] = np.zeros(sample.shape, dtype=np.float64)
            if group["spectrogram_sum"].shape == sample.shape:
                group["spectrogram_sum"] += np.nan_to_num(
                    sample, nan=0.0, posinf=0.0, neginf=0.0
                )
                group["spectrogram_count"] += 1
        else:
            normalized_means.append(float("nan"))
            normalized_stds.append(float("nan"))
    group["spec_normalized_mean"].extend(normalized_means)
    group["spec_normalized_std"].extend(normalized_stds)

    if iq is None:
        return
    iq32 = iq.astype(np.float32)
    i = iq32[:, 0, :]
    q = iq32[:, 1, :]
    group["iq_mean_i"].extend(i.mean(axis=1).astype(float).tolist())
    group["iq_mean_q"].extend(q.mean(axis=1).astype(float).tolist())
    group["iq_std_i"].extend(i.std(axis=1).astype(float).tolist())
    group["iq_std_q"].extend(q.std(axis=1).astype(float).tolist())
    group["iq_peak"].extend(
        np.max(np.hypot(i, q), axis=1).astype(float).tolist()
    )
    group["iq_clip_fraction"].extend(
        np.mean((np.abs(iq32) >= 127.0 / 128.0), axis=(1, 2))
        .astype(float)
        .tolist()
    )


def group_report(group):
    return {
        "examples": group["examples"],
        "original_examples": group["original_examples"],
        "augmented_examples": group["augmented_examples"],
        "capture_count": len(group["captures"]),
        "iq_rms": quantiles(group["iq_rms"]),
        "iq_mean_i": quantiles(group["iq_mean_i"]),
        "iq_mean_q": quantiles(group["iq_mean_q"]),
        "iq_std_i": quantiles(group["iq_std_i"]),
        "iq_std_q": quantiles(group["iq_std_q"]),
        "iq_peak_amplitude": quantiles(group["iq_peak"]),
        "iq_clip_fraction": quantiles(group["iq_clip_fraction"]),
        "raw_spectrogram_mean_db": quantiles(group["spec_mean_db"]),
        "raw_spectrogram_std_db": quantiles(group["spec_std_db"]),
        "normalized_spectrogram_mean": quantiles(
            group["spec_normalized_mean"]
        ),
        "normalized_spectrogram_std": quantiles(
            group["spec_normalized_std"]
        ),
        "normalized_spectrogram_min": quantiles(group["spec_min"]),
        "normalized_spectrogram_max": quantiles(group["spec_max"]),
        "spectrogram_finite_fraction": quantiles(
            group["spec_finite_fraction"]
        ),
    }


def load_manifest(root):
    path = root / "dataset_manifest.json"
    try:
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read dataset manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise SystemExit(f"Dataset manifest must be a JSON object: {path}")
    return manifest


def summarize_dataset(root, manifest, max_examples, seed):
    actual_shards = {
        path.relative_to(root).as_posix()
        for path in root.glob("*/shard_*.npz")
        if path.is_file()
    }
    manifest_shards = {
        entry.get("file")
        for entry in manifest.get("shards", [])
        if isinstance(entry, dict) and isinstance(entry.get("file"), str)
    }
    shard_errors = []
    schema_errors = []
    array_schemas = {}
    split_groups = defaultdict(new_group)
    source_groups = defaultdict(new_group)
    split_source_groups = defaultdict(new_group)
    augmentation_groups = defaultdict(new_group)
    example_rows = []
    captures_to_splits = defaultdict(set)
    capture_summaries = defaultdict(
        lambda: {
            "device": None,
            "center_frequency_hz": None,
            "split": None,
            "examples": 0,
            "original_examples": 0,
            "augmented_examples": 0,
            "iq_rms": [],
            "spectrogram_mean_db": [],
        }
    )
    examples_seen_by_split = Counter()
    examples_used_by_split = Counter()
    source_map = {
        int(item["source_id"]): item
        for item in manifest.get("labels", {}).get("source_map", [])
        if isinstance(item, dict) and "source_id" in item
    }
    plot_examples = {}
    rng = np.random.default_rng(seed)

    split_dirs = [
        path for path in sorted(root.iterdir()) if path.is_dir()
    ]
    for split_dir in split_dirs:
        split_name = split_dir.name
        if split_name not in {"train", "validation", "test"}:
            continue
        shard_paths = sorted(split_dir.glob("shard_*.npz"))
        for shard_path in shard_paths:
            if (
                max_examples is not None
                and examples_used_by_split[split_name] >= max_examples
            ):
                break
            relative_shard = shard_path.relative_to(root).as_posix()
            try:
                with np.load(shard_path, allow_pickle=False) as shard:
                    missing_keys = REQUIRED_KEYS - set(shard.files)
                    if missing_keys:
                        schema_errors.append(
                            {
                                "shard": relative_shard,
                                "missing_keys": sorted(missing_keys),
                            }
                        )
                        continue
                    spectrogram = shard["spectrogram"]
                    source_ids = shard["source_id"]
                    frequencies = shard["center_frequency_hz"]
                    devices = shard["device"].astype(str)
                    capture_names = shard["capture"].astype(str)
                    sample_splits = shard["split"].astype(str)
                    offsets = shard["window_start_sample"]
                    augmentations = shard["augmentation"].astype(str)
                    is_original = shard["is_original"].astype(bool)
                    spec_means = shard["spectrogram_mean_db"].astype(np.float64)
                    spec_stds = shard["spectrogram_std_db"].astype(np.float64)
                    iq_rms = shard["iq_rms"].astype(np.float64)
                    iq = shard["iq"] if "iq" in shard.files else None
                    expected_count = len(source_ids)
                    arrays = {
                        "spectrogram": spectrogram,
                        "center_frequency_hz": frequencies,
                        "device": devices,
                        "capture": capture_names,
                        "split": sample_splits,
                        "window_start_sample": offsets,
                        "augmentation": augmentations,
                        "is_original": is_original,
                        "spectrogram_mean_db": spec_means,
                        "spectrogram_std_db": spec_stds,
                        "iq_rms": iq_rms,
                    }
                    if iq is not None:
                        arrays["iq"] = iq
                    bad_lengths = {
                        key: len(value)
                        for key, value in arrays.items()
                        if len(value) != expected_count
                    }
                    if spectrogram.ndim != 3:
                        schema_errors.append(
                            {
                                "shard": relative_shard,
                                "problem": (
                                    "spectrogram must be rank 3 [examples, "
                                    "time, frequency]"
                                ),
                                "shape": list(spectrogram.shape),
                            }
                        )
                        continue
                    if iq is not None and (
                        iq.ndim != 3 or iq.shape[1] != 2
                    ):
                        schema_errors.append(
                            {
                                "shard": relative_shard,
                                "problem": "IQ must have shape [examples, 2, samples]",
                                "shape": list(iq.shape),
                            }
                        )
                        continue
                    if bad_lengths:
                        schema_errors.append(
                            {
                                "shard": relative_shard,
                                "problem": "array example counts disagree",
                                "array_lengths": bad_lengths,
                            }
                        )
                        continue
                    current_schemas = {
                        "spectrogram": {
                            "dtype": str(spectrogram.dtype),
                            "example_shape": list(spectrogram.shape[1:]),
                        },
                        "source_id": {
                            "dtype": str(source_ids.dtype),
                            "example_shape": [],
                        },
                    }
                    if iq is not None:
                        current_schemas["iq"] = {
                            "dtype": str(iq.dtype),
                            "example_shape": list(iq.shape[1:]),
                        }
                    for key, schema in current_schemas.items():
                        previous = array_schemas.setdefault(key, schema)
                        if previous != schema:
                            schema_errors.append(
                                {
                                    "shard": relative_shard,
                                    "problem": f"inconsistent {key} schema",
                                    "expected": previous,
                                    "actual": schema,
                                }
                            )

                    expected_split = split_name
                    unexpected = np.flatnonzero(sample_splits != expected_split)
                    if unexpected.size:
                        schema_errors.append(
                            {
                                "shard": relative_shard,
                                "problem": "stored split does not match shard directory",
                                "example_indices": unexpected[:10].tolist(),
                            }
                        )
                    finite = np.isfinite(spectrogram)
                    for index in range(expected_count):
                        actual_split = sample_splits[index]
                        examples_seen_by_split[actual_split] += 1
                        if (
                            max_examples is not None
                            and examples_used_by_split[actual_split] >= max_examples
                        ):
                            continue
                        examples_used_by_split[actual_split] += 1
                        example_spectrogram = spectrogram[index]
                        example_iq = iq[index : index + 1] if iq is not None else None
                        metadata = {
                            "capture": [capture_names[index]],
                            "iq_rms": [iq_rms[index]],
                            "spectrogram_mean_db": [spec_means[index]],
                            "spectrogram_std_db": [spec_stds[index]],
                        }
                        update_group(
                            split_groups[actual_split],
                            example_iq,
                            example_spectrogram[None, ...],
                            metadata,
                            np.asarray([is_original[index]]),
                        )
                        source_key = (
                            int(source_ids[index]),
                            int(frequencies[index]),
                            devices[index],
                        )
                        update_group(
                            source_groups[source_key],
                            example_iq,
                            example_spectrogram[None, ...],
                            metadata,
                            np.asarray([is_original[index]]),
                        )
                        update_group(
                            split_source_groups[(actual_split, *source_key)],
                            example_iq,
                            example_spectrogram[None, ...],
                            metadata,
                            np.asarray([is_original[index]]),
                        )
                        augmentation_key = (
                            actual_split,
                            augmentations[index],
                            bool(is_original[index]),
                        )
                        update_group(
                            augmentation_groups[augmentation_key],
                            example_iq,
                            example_spectrogram[None, ...],
                            metadata,
                            np.asarray([is_original[index]]),
                        )
                        captures_to_splits[capture_names[index]].add(actual_split)
                        capture_key = (
                            actual_split,
                            devices[index],
                            int(frequencies[index]),
                            capture_names[index],
                        )
                        capture_summary = capture_summaries[capture_key]
                        capture_summary["device"] = devices[index]
                        capture_summary["center_frequency_hz"] = int(
                            frequencies[index]
                        )
                        capture_summary["split"] = actual_split
                        capture_summary["capture"] = capture_names[index]
                        capture_summary["examples"] += 1
                        capture_summary["original_examples"] += int(
                            is_original[index]
                        )
                        capture_summary["augmented_examples"] += int(
                            not is_original[index]
                        )
                        capture_summary["iq_rms"].append(float(iq_rms[index]))
                        capture_summary["spectrogram_mean_db"].append(
                            float(spec_means[index])
                        )
                        example_rows.append(
                            {
                                "split": actual_split,
                                "source_id": int(source_ids[index]),
                                "device": devices[index],
                                "center_frequency_hz": int(frequencies[index]),
                                "capture": capture_names[index],
                                "window_start_sample": int(offsets[index]),
                                "augmentation": augmentations[index],
                                "is_original": bool(is_original[index]),
                                "iq_rms": float(iq_rms[index]),
                                "spectrogram_mean_db": float(spec_means[index]),
                                "spectrogram_std_db": float(spec_stds[index]),
                                "spectrogram_finite_fraction": float(
                                    finite[index].mean()
                                ),
                                "spectrogram_min": (
                                    float(np.nanmin(example_spectrogram))
                                    if finite[index].any()
                                    else None
                                ),
                                "spectrogram_max": (
                                    float(np.nanmax(example_spectrogram))
                                    if finite[index].any()
                                    else None
                                ),
                            }
                        )
                        if (
                            is_original[index]
                            and actual_split in {"train", "test"}
                            and actual_split not in plot_examples
                            and rng.random() < 0.15
                        ):
                            plot_examples[actual_split] = {
                                "iq": (
                                    iq[index].astype(np.float32)
                                    if iq is not None
                                    else None
                                ),
                                "spectrogram": example_spectrogram.astype(
                                    np.float32
                                ),
                                "device": devices[index],
                                "capture": capture_names[index],
                                "source_id": int(source_ids[index]),
                            }
            except (OSError, ValueError, KeyError) as exc:
                shard_errors.append(
                    {"shard": relative_shard, "error": str(exc)}
                )

    missing_shards = sorted(manifest_shards - actual_shards)
    unlisted_shards = sorted(actual_shards - manifest_shards)
    split_leakage = {
        capture: sorted(splits)
        for capture, splits in captures_to_splits.items()
        if len(splits) > 1
    }
    return {
        "actual_shards": actual_shards,
        "manifest_shards": manifest_shards,
        "missing_shards": missing_shards,
        "unlisted_shards": unlisted_shards,
        "shard_errors": shard_errors,
        "schema_errors": schema_errors,
        "array_schemas": array_schemas,
        "split_groups": split_groups,
        "source_groups": source_groups,
        "split_source_groups": split_source_groups,
        "augmentation_groups": augmentation_groups,
        "capture_summaries": capture_summaries,
        "captures_to_splits": captures_to_splits,
        "split_leakage": split_leakage,
        "examples_seen_by_split": examples_seen_by_split,
        "examples_used_by_split": examples_used_by_split,
        "source_map": source_map,
        "example_rows": example_rows,
        "plot_examples": plot_examples,
    }


def write_capture_csv(path, capture_summaries):
    fields = [
        "split",
        "device",
        "center_frequency_hz",
        "capture",
        "examples",
        "original_examples",
        "augmented_examples",
        "iq_rms_mean",
        "iq_rms_std",
        "spectrogram_mean_db_mean",
        "spectrogram_mean_db_std",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, row in sorted(capture_summaries.items()):
            rms = np.asarray(row["iq_rms"], dtype=np.float64)
            spec_mean = np.asarray(
                row["spectrogram_mean_db"], dtype=np.float64
            )
            writer.writerow(
                {
                    "split": row["split"],
                    "device": row["device"],
                    "center_frequency_hz": row["center_frequency_hz"],
                    "capture": row.get("capture", key[3]),
                    "examples": row["examples"],
                    "original_examples": row["original_examples"],
                    "augmented_examples": row["augmented_examples"],
                    "iq_rms_mean": float(rms.mean()) if rms.size else "",
                    "iq_rms_std": float(rms.std()) if rms.size else "",
                    "spectrogram_mean_db_mean": (
                        float(spec_mean.mean()) if spec_mean.size else ""
                    ),
                    "spectrogram_mean_db_std": (
                        float(spec_mean.std()) if spec_mean.size else ""
                    ),
                }
            )


def write_example_csv(path, rows):
    fields = [
        "split",
        "source_id",
        "device",
        "center_frequency_hz",
        "capture",
        "window_start_sample",
        "augmentation",
        "is_original",
        "iq_rms",
        "spectrogram_mean_db",
        "spectrogram_std_db",
        "spectrogram_finite_fraction",
        "spectrogram_min",
        "spectrogram_max",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def create_plots(output, manifest, result):
    split_groups = result["split_groups"]
    split_source_groups = result["split_source_groups"]
    augmentation_groups = result["augmentation_groups"]
    examples = result["plot_examples"]
    source_map = result["source_map"]

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    splits = ("train", "validation", "test")
    sources = sorted(source_map)
    x = np.arange(len(splits))
    width = 0.8 / max(1, len(sources))
    for position, source_id in enumerate(sources):
        counts = []
        for split in splits:
            counts.append(
                sum(
                    group["examples"]
                    for (split_name, id_value, _, _), group
                    in split_source_groups.items()
                    if split_name == split and id_value == source_id
                )
            )
        source = source_map[source_id]
        axes[0, 0].bar(
            x - 0.4 + width * (position + 0.5),
            counts,
            width,
            label=(
                f"{source.get('device')} "
                f"{source.get('center_frequency_hz')} Hz"
            ),
        )
    axes[0, 0].set_xticks(x, splits)
    axes[0, 0].set_title("Prepared examples by split and source")
    axes[0, 0].set_ylabel("Examples")
    axes[0, 0].legend(fontsize="small")

    rms_by_split = [
        split_groups[split]["iq_rms"]
        for split in splits
        if split_groups[split]["iq_rms"]
    ]
    rms_labels = [
        split for split in splits if split_groups[split]["iq_rms"]
    ]
    if rms_by_split:
        axes[0, 1].boxplot(rms_by_split, tick_labels=rms_labels, showfliers=False)
    axes[0, 1].set_title("IQ RMS by split")
    axes[0, 1].set_ylabel("Normalized complex amplitude")

    aug_labels = []
    aug_values = []
    for key, group in sorted(
        augmentation_groups.items(), key=lambda item: (item[0][0], item[0][1])
    ):
        aug_labels.append(f"{key[0]}:{key[1]}")
        aug_values.append(group["iq_rms"])
    if aug_values:
        axes[1, 0].boxplot(
            aug_values,
            tick_labels=aug_labels,
            showfliers=False,
        )
        axes[1, 0].tick_params(axis="x", labelrotation=60)
    axes[1, 0].set_title("IQ RMS by augmentation")
    axes[1, 0].set_ylabel("Normalized complex amplitude")

    for split, example in examples.items():
        if example["iq"] is None:
            continue
        axes[1, 1].plot(
            example["iq"][0, :512],
            label=f"{split} {example['device']} I",
        )
        axes[1, 1].plot(
            example["iq"][1, :512],
            alpha=0.7,
            linestyle="--",
            label=f"{split} {example['device']} Q",
        )
    axes[1, 1].set_title("Example real/imaginary IQ traces")
    axes[1, 1].set_xlabel("Sample")
    axes[1, 1].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output / "dataset_overview.png", dpi=150)
    plt.close(figure)

    iq_examples = [
        (split, example)
        for split, example in examples.items()
        if example["iq"] is not None
    ]
    if iq_examples:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))
        for split, example in iq_examples:
            i = example["iq"][0, ::16]
            q = example["iq"][1, ::16]
            axes[0].scatter(i, q, s=5, alpha=0.25, label=split)
            axes[1].hist(
                example["iq"].ravel(),
                bins=100,
                range=(-1.25, 1.25),
                density=True,
                histtype="step",
                label=split,
            )
        axes[0].set_title("Example I/Q constellation samples")
        axes[0].set_xlabel("I amplitude")
        axes[0].set_ylabel("Q amplitude")
        axes[0].legend()
        axes[1].set_title("I/Q amplitude distribution")
        axes[1].set_xlabel("Normalized component amplitude")
        axes[1].set_ylabel("Density")
        axes[1].legend()
        figure.tight_layout()
        figure.savefig(output / "iq_distributions.png", dpi=150)
        plt.close(figure)

    for split, example in examples.items():
        if example["iq"] is None:
            continue
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        iq = example["iq"]
        axes[0].plot(iq[0, :2048], label="I")
        axes[0].plot(iq[1, :2048], label="Q", alpha=0.75)
        axes[0].set_title(
            f"{split} sample IQ: {example['device']} "
            f"{example['capture']}"
        )
        axes[0].set_xlabel("Sample")
        axes[0].set_ylabel("Amplitude")
        axes[0].legend()
        rate = float(manifest.get("sample_rate", 1.0))
        hop_size = int(manifest.get("spectrogram", {}).get("hop_size", 1))
        image = example["spectrogram"]
        extent = [
            -rate / 2 / 1e6,
            rate / 2 / 1e6,
            image.shape[0] * hop_size / rate,
            0,
        ]
        plot = axes[1].imshow(
            image,
            aspect="auto",
            origin="upper",
            extent=extent,
            cmap="magma",
        )
        axes[1].set_title("Stored normalized log-power STFT")
        axes[1].set_xlabel("Frequency offset (MHz)")
        axes[1].set_ylabel("Time (seconds)")
        figure.colorbar(plot, ax=axes[1], label="Stored feature value")
        figure.tight_layout()
        figure.savefig(output / f"example_{split}_iq_spectrogram.png", dpi=150)
        plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for split, group in split_groups.items():
        if group["spec_mean_db"]:
            axes[0].hist(
                group["spec_mean_db"],
                bins=40,
                alpha=0.45,
                label=split,
            )
        if group["spec_normalized_std"]:
            axes[1].hist(
                group["spec_normalized_std"],
                bins=40,
                alpha=0.45,
                label=split,
            )
    axes[0].set_title("Pre-normalization spectrogram mean")
    axes[0].set_xlabel("dB")
    axes[1].set_title("Per-example normalized spectrogram std")
    axes[1].set_xlabel("Standard deviations")
    for axis in axes:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "spectrogram_normalization.png", dpi=150)
    plt.close(figure)

    source_groups = result["source_groups"]
    populated_sources = [
        (key, group)
        for key, group in sorted(source_groups.items())
        if group["spectrogram_sum"] is not None
    ]
    if populated_sources:
        figure, axes = plt.subplots(
            len(populated_sources),
            1,
            figsize=(12, 4 * len(populated_sources)),
            squeeze=False,
        )
        for axis, (key, group) in zip(axes[:, 0], populated_sources):
            source_id, frequency, device = key
            average = group["spectrogram_sum"] / max(
                group["spectrogram_count"], 1
            )
            image = axis.imshow(
                average,
                aspect="auto",
                origin="upper",
                cmap="magma",
            )
            axis.set_title(
                f"Mean normalized log-power STFT: {device}, "
                f"{frequency / 1e6:g} MHz"
            )
            axis.set_xlabel("Frequency bin")
            axis.set_ylabel("Time frame")
            figure.colorbar(image, ax=axis, label="Normalized feature")
        figure.tight_layout()
        figure.savefig(output / "mean_spectrogram_by_source.png", dpi=150)
        plt.close(figure)


def main():
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Prepared-data directory does not exist: {root}")
    if args.max_examples is not None and args.max_examples < 1:
        raise SystemExit("--max-examples must be positive.")
    if root == output or root in output.parents:
        raise SystemExit("EDA output must not be the prepared-data directory.")
    if output.exists():
        if not output.is_dir():
            raise SystemExit(f"Output path is not a directory: {output}")
        unexpected = [
            path.name
            for path in output.iterdir()
            if not path.is_file() or path.name not in OUTPUT_FILES
        ]
        if unexpected:
            raise SystemExit(
                f"Output directory contains files not owned by this EDA script: "
                f"{', '.join(sorted(unexpected))}. Choose a new directory."
            )
    manifest = load_manifest(root)
    result = summarize_dataset(root, manifest, args.max_examples, args.seed)
    output.mkdir(parents=True, exist_ok=True)

    expected_counts = manifest.get("counts", {}).get("examples_by_split", {})
    analyzed_counts = dict(result["examples_used_by_split"])
    count_mismatches = {}
    if args.max_examples is None:
        for split in ("train", "validation", "test"):
            expected = expected_counts.get(split)
            actual = analyzed_counts.get(split, 0)
            if expected is not None and int(expected) != actual:
                count_mismatches[split] = {
                    "manifest": int(expected),
                    "actual": actual,
                }

    source_reports = {}
    for key, group in result["source_groups"].items():
        source_id, frequency, device = key
        source_reports[
            f"{source_id}|{device}|{frequency}"
        ] = group_report(group)
    augmentation_reports = {}
    for key, group in result["augmentation_groups"].items():
        split, augmentation, is_original = key
        augmentation_reports[
            f"{split}|{augmentation}|original={is_original}"
        ] = group_report(group)

    report = {
        "dataset": str(root),
        "manifest": manifest,
        "analysis_scope": (
            "All examples in every prepared shard."
            if args.max_examples is None
            else f"At most {args.max_examples} examples per split; "
            "shards are scanned in sorted order."
        ),
        "shard_count": len(result["actual_shards"]),
        "manifest_shard_count": len(result["manifest_shards"]),
        "missing_manifest_shards": result["missing_shards"],
        "unlisted_shards": result["unlisted_shards"],
        "examples_seen_by_split": dict(result["examples_seen_by_split"]),
        "examples_analyzed_by_split": dict(result["examples_used_by_split"]),
        "split_summary": {
            split: group_report(group)
            for split, group in result["split_groups"].items()
        },
        "source_summary": source_reports,
        "augmentation_summary": augmentation_reports,
        "split_leakage": result["split_leakage"],
        "manifest_count_mismatches": count_mismatches,
        "capture_count": len(result["capture_summaries"]),
        "shard_errors": result["shard_errors"],
        "schema_errors": result["schema_errors"],
        "array_schemas": result["array_schemas"],
        "script_findings": {
            "captures_with_cross_split_leakage": len(result["split_leakage"]),
            "has_iq_channels": any(
                group["iq_rms"] for group in result["split_groups"].values()
            ),
            "validation_or_test_augmented_examples": sum(
                group["augmented_examples"]
                for key, group in result["augmentation_groups"].items()
                if key[0] in {"validation", "test"}
            ),
            "manifest_example_count_mismatches": count_mismatches,
        },
    }
    with (output / "eda_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_capture_csv(output / "capture_summary.csv", result["capture_summaries"])
    write_example_csv(output / "example_summary.csv", result["example_rows"])
    create_plots(output, manifest, result)

    print(f"EDA report written to {output}")
    print(
        f"Shards: {report['shard_count']}; "
        f"examples analyzed: {sum(result['examples_used_by_split'].values())}"
    )
    print(
        f"Schema errors: {len(result['schema_errors'])}; "
        f"read errors: {len(result['shard_errors'])}; "
        f"split leaks: {len(result['split_leakage'])}"
    )
    if result["shard_errors"] or result["schema_errors"]:
        raise SystemExit("EDA completed with shard or schema errors; see report.")


if __name__ == "__main__":
    main()
