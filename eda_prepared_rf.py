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
    "dataset_scope_and_leakage.png",
    "split_source_distribution.png",
    "capture_distribution.png",
    "iq_distributions.png",
    "iq_statistics_by_split.png",
    "constellation_examples.png",
    "iq_fft_examples.png",
    "example_validation_iq_spectrogram.png",
    "example_train_iq_spectrogram.png",
    "example_test_iq_spectrogram.png",
    "example_montage.png",
    "spectrogram_normalization.png",
    "mean_spectrogram_by_source.png",
    "mean_spectrogram_by_split.png",
    "spectrogram_profiles.png",
    "spectrogram_difference_heatmaps.png",
    "spectrogram_feature_distributions.png",
    "augmentation_comparison.png",
    "capture_metrics.png",
    "feature_correlation.png",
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
    plot_example_seen = Counter()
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
                            and actual_split in {"train", "validation", "test"}
                        ):
                            plot_example_seen[actual_split] += 1
                            if (
                                actual_split not in plot_examples
                                or rng.integers(plot_example_seen[actual_split]) == 0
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
    source_groups = result["source_groups"]
    examples = result["plot_examples"]
    rows = result["example_rows"]
    source_map = result["source_map"]
    splits = ("train", "validation", "test")
    rate = float(manifest.get("sample_rate", 1.0))

    def save_close(name):
        plt.tight_layout()
        plt.gcf().savefig(output / name, dpi=180, bbox_inches="tight")
        plt.close("all")

    # Scope and balance
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    split_counts = [split_groups[s]["examples"] for s in splits if s in split_groups]
    labels = [s for s in splits if s in split_groups]
    axes[0, 0].bar(labels, split_counts, color=["#4C78A8", "#F2CF5B", "#E45756"])
    axes[0, 0].set_title("Prepared examples by split")
    axes[0, 0].set_ylabel("Examples")
    axes[0, 0].bar_label(axes[0, 0].containers[0])

    source_ids = sorted(source_map) or sorted({k[0] for k in source_groups})
    matrix = np.zeros((len(source_ids), len(labels)), dtype=float)
    source_labels = []
    for i, source_id in enumerate(source_ids):
        info = source_map.get(source_id, {})
        source_labels.append(f"{info.get('device', 'source')}\\n{info.get('center_frequency_hz', '')}")
        for j, split in enumerate(labels):
            matrix[i, j] = sum(
                g["examples"] for (s, sid, _, _), g in split_source_groups.items()
                if s == split and sid == source_id
            )
    im = axes[0, 1].imshow(matrix, aspect="auto", cmap="Blues")
    axes[0, 1].set_xticks(range(len(labels)), labels)
    axes[0, 1].set_yticks(range(len(source_labels)), source_labels)
    axes[0, 1].set_title("Examples by split and source")
    fig.colorbar(im, ax=axes[0, 1], label="Examples")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0, 1].text(j, i, f"{int(matrix[i,j])}", ha="center", va="center")

    seen = result["examples_seen_by_split"]
    axes[1, 0].bar(list(seen), [seen[s] for s in seen])
    axes[1, 0].set_title("Examples seen while scanning")
    axes[1, 0].set_ylabel("Examples")

    capture_counts = Counter((r["split"], r["capture"]) for r in rows)
    split_capture_counts = Counter(s for s, _ in capture_counts)
    axes[1, 1].bar(list(split_capture_counts), [split_capture_counts[s] for s in split_capture_counts])
    axes[1, 1].set_title("Analyzed captures represented")
    axes[1, 1].set_ylabel("Unique captures")
    save_close("dataset_overview.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    splits_original = [split_groups[s]["original_examples"] for s in labels]
    splits_aug = [split_groups[s]["augmented_examples"] for s in labels]
    x = np.arange(len(labels))
    axes[0].bar(x, splits_original, label="Original")
    axes[0].bar(x, splits_aug, bottom=splits_original, label="Augmented")
    axes[0].set_xticks(x, labels)
    axes[0].set_title("Original and augmented examples")
    axes[0].set_ylabel("Examples")
    axes[0].legend()
    leakage = result["split_leakage"]
    clean_capture_count = len(result["captures_to_splits"]) - len(leakage)
    axes[1].bar(["Cross-split captures", "Clean captures"],
                [len(leakage), max(0, clean_capture_count)],
                color=["#E45756", "#4C78A8"])
    axes[1].set_title("Capture leakage audit")
    axes[1].set_ylabel("Capture/split combinations")
    save_close("dataset_scope_and_leakage.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    width = 0.8 / max(1, len(source_ids))
    x = np.arange(len(labels))
    for p, source_id in enumerate(source_ids):
        counts = [sum(g["examples"] for (s, sid, _, _), g in split_source_groups.items()
                      if s == split and sid == source_id) for split in labels]
        info = source_map.get(source_id, {})
        ax.bar(x - 0.4 + width * (p + 0.5), counts, width,
               label=f"{info.get('device', source_id)} | {info.get('center_frequency_hz', '')} Hz")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Examples")
    ax.set_title("Split/source class balance")
    ax.legend(fontsize="small")
    save_close("split_source_distribution.png")

    # Capture-level distributions
    capture_rows = list(result["capture_summaries"].values())
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for split in labels:
        rms = [
            float(np.mean(r["iq_rms"]))
            for r in capture_rows
            if r["split"] == split and r["iq_rms"]
        ]
        spec = [
            float(np.mean(r["spectrogram_mean_db"]))
            for r in capture_rows
            if r["split"] == split and r["spectrogram_mean_db"]
        ]
        if rms: axes[0,0].hist(rms, bins=30, alpha=.5, label=split)
        if spec: axes[0,1].hist(spec, bins=30, alpha=.5, label=split)
    axes[0,0].set_title("Capture mean IQ RMS")
    axes[0,0].set_xlabel("Normalized amplitude")
    axes[0,1].set_title("Capture mean pre-normalization dB")
    axes[0,1].set_xlabel("dB")
    split_capture_examples = Counter(r["split"] for r in capture_rows)
    axes[1,0].bar(split_capture_examples.keys(), split_capture_examples.values())
    axes[1,0].set_title("Capture rows by split")
    axes[1,0].set_ylabel("Captures")
    window_counts = Counter(r["split"] for r in rows)
    axes[1,1].pie([window_counts[s] for s in labels], labels=labels, autopct="%1.1f%%")
    axes[1,1].set_title("Analyzed example share")
    for axis in axes[:1, :].flat: axis.legend()
    save_close("capture_distribution.png")

    # IQ statistics and distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for split in labels:
        vals = split_groups[split]["iq_rms"]
        if vals: axes[0,0].hist(vals, bins=50, density=True, alpha=.45, label=split)
        vals = split_groups[split]["iq_mean_i"]
        if vals: axes[0,1].hist(vals, bins=50, density=True, alpha=.45, label=split)
        vals = split_groups[split]["iq_std_i"]
        if vals: axes[1,0].hist(vals, bins=50, density=True, alpha=.45, label=split)
        vals = split_groups[split]["iq_peak"]
        if vals: axes[1,1].hist(vals, bins=50, density=True, alpha=.45, label=split)
    axes[0,0].set_title("IQ RMS density")
    axes[0,1].set_title("I-channel mean density")
    axes[1,0].set_title("I-channel standard deviation")
    axes[1,1].set_title("Peak I/Q amplitude")
    for axis in axes.flat:
        axis.legend(fontsize="small")
        axis.set_xlabel("Amplitude")
        axis.set_ylabel("Density")
    save_close("iq_distributions.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    metrics = [
        ("iq_rms", "IQ RMS"),
        ("iq_mean_i", "I mean"),
        ("iq_std_i", "I standard deviation"),
        ("iq_clip_fraction", "Clipped sample fraction"),
    ]
    for axis, (key, title) in zip(axes.flat, metrics):
        values = [split_groups[s][key] for s in labels if split_groups[s][key]]
        names = [s for s in labels if split_groups[s][key]]
        if values: axis.boxplot(values, tick_labels=names, showfliers=False)
        axis.set_title(title)
    save_close("iq_statistics_by_split.png")

    iq_examples = [(s,e) for s,e in examples.items() if e["iq"] is not None]
    if iq_examples:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for split, example in iq_examples:
            iq = example["iq"]
            axes[0].scatter(iq[0, ::32], iq[1, ::32], s=5, alpha=.25, label=split)
            axes[1].hist(iq.ravel(), bins=120, range=(-1.25,1.25), density=True,
                         histtype="step", label=split)
        axes[0].set_title("Example I/Q constellation")
        axes[0].set_xlabel("I"); axes[0].set_ylabel("Q"); axes[0].legend()
        axes[1].set_title("I/Q component amplitude")
        axes[1].set_xlabel("Amplitude"); axes[1].set_ylabel("Density"); axes[1].legend()
        save_close("constellation_examples.png")

        fig, axes = plt.subplots(1, len(iq_examples), figsize=(6*len(iq_examples), 4),
                                 squeeze=False)
        for axis, (split, example) in zip(axes[0], iq_examples):
            iq = example["iq"]
            complex_iq = iq[0].astype(float) + 1j*iq[1].astype(float)
            spectrum = np.fft.fftshift(np.abs(np.fft.fft(complex_iq))**2)
            bins = np.fft.fftshift(np.fft.fftfreq(complex_iq.size, d=1/rate))
            axis.plot(bins/1e6, 10*np.log10(spectrum + np.finfo(float).eps))
            axis.set_title(f"{split}: Welch-style FFT magnitude")
            axis.set_xlabel("Frequency offset (MHz)")
            axis.set_ylabel("Power (dB, relative)")
        save_close("iq_fft_examples.png")

    # Individual split examples
    for split, example in examples.items():
        if example["iq"] is None: continue
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        iq = example["iq"]
        axes[0].plot(iq[0,:2048], label="I")
        axes[0].plot(iq[1,:2048], label="Q", alpha=.75)
        axes[0].set_title(f"{split} IQ trace: {example['device']} / {example['capture']}")
        axes[0].set_xlabel("Sample"); axes[0].set_ylabel("Amplitude"); axes[0].legend()
        hop = int(manifest.get("spectrogram", {}).get("hop_size", 1))
        image = example["spectrogram"]
        extent=[-rate/2/1e6, rate/2/1e6, image.shape[0]*hop/rate, 0]
        im=axes[1].imshow(image, aspect="auto", origin="upper", extent=extent, cmap="magma")
        axes[1].set_title("Stored normalized log-power STFT")
        axes[1].set_xlabel("Frequency offset (MHz)"); axes[1].set_ylabel("Time (seconds)")
        fig.colorbar(im, ax=axes[1], label="Feature value")
        save_close(f"example_{split}_iq_spectrogram.png")

    # Spectrogram normalization and distribution
    fig, axes = plt.subplots(2, 2, figsize=(14,9))
    for split in labels:
        g=split_groups[split]
        if g["spec_mean_db"]: axes[0,0].hist(g["spec_mean_db"], bins=50, density=True, alpha=.45, label=split)
        if g["spec_std_db"]: axes[0,1].hist(g["spec_std_db"], bins=50, density=True, alpha=.45, label=split)
        if g["spec_normalized_mean"]: axes[1,0].hist(g["spec_normalized_mean"], bins=50, density=True, alpha=.45, label=split)
        if g["spec_normalized_std"]: axes[1,1].hist(g["spec_normalized_std"], bins=50, density=True, alpha=.45, label=split)
    for ax,title,xlabel in zip(axes.flat,
        ("Pre-normalization mean","Pre-normalization standard deviation",
         "Stored normalized mean","Stored normalized standard deviation"),
        ("dB","dB","Feature value","Feature value")):
        ax.set_title(title); ax.set_xlabel(xlabel); ax.legend(fontsize="small")
    save_close("spectrogram_normalization.png")

    populated_sources=[(k,g) for k,g in sorted(source_groups.items()) if g["spectrogram_sum"] is not None]
    if populated_sources:
        fig,axes=plt.subplots(len(populated_sources),1,figsize=(13,4*len(populated_sources)),squeeze=False)
        for ax,(key,g) in zip(axes[:,0],populated_sources):
            sid,freq,device=key
            avg=g["spectrogram_sum"]/max(g["spectrogram_count"],1)
            im=ax.imshow(avg,aspect="auto",origin="upper",cmap="magma")
            ax.set_title(f"Mean STFT: {device} / {freq/1e6:g} MHz")
            ax.set_xlabel("Frequency bin"); ax.set_ylabel("Time frame")
            fig.colorbar(im,ax=ax,label="Mean normalized feature")
        save_close("mean_spectrogram_by_source.png")

    populated_splits=[(s,g) for s,g in split_groups.items() if g["spectrogram_sum"] is not None]
    if populated_splits:
        fig,axes=plt.subplots(len(populated_splits),1,figsize=(13,4*len(populated_splits)),squeeze=False)
        for ax,(split,g) in zip(axes[:,0],populated_splits):
            avg=g["spectrogram_sum"]/max(g["spectrogram_count"],1)
            im=ax.imshow(avg,aspect="auto",origin="upper",cmap="magma")
            ax.set_title(f"Mean STFT by split: {split}")
            ax.set_xlabel("Frequency bin"); ax.set_ylabel("Time frame")
            fig.colorbar(im,ax=ax,label="Mean normalized feature")
        save_close("mean_spectrogram_by_split.png")

        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for split,g in populated_splits:
            avg=g["spectrogram_sum"]/max(g["spectrogram_count"],1)
            axes[0].plot(avg.mean(axis=1),label=split)
            axes[1].plot(avg.mean(axis=0),label=split)
        axes[0].set_title("Mean feature vs time frame"); axes[0].set_xlabel("Time frame"); axes[0].set_ylabel("Mean value")
        axes[1].set_title("Mean feature vs frequency bin"); axes[1].set_xlabel("Frequency bin"); axes[1].set_ylabel("Mean value")
        for ax in axes: ax.legend()
        save_close("spectrogram_profiles.png")

    if len(populated_splits)>=2:
        means={s:g["spectrogram_sum"]/max(g["spectrogram_count"],1) for s,g in populated_splits}
        names=list(means)
        count=min(6,len(names)*(len(names)-1)//2)
        fig,axes=plt.subplots(1,count,figsize=(5*count,4),squeeze=False)
        pos=0
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if pos>=count: break
                diff=means[a]-means[b]
                im=axes[0,pos].imshow(diff,aspect="auto",origin="upper",cmap="RdBu_r",
                                       vmin=-np.nanpercentile(abs(diff),98),vmax=np.nanpercentile(abs(diff),98))
                axes[0,pos].set_title(f"{a} minus {b}")
                axes[0,pos].set_xlabel("Frequency bin"); axes[0,pos].set_ylabel("Time frame")
                fig.colorbar(im,ax=axes[0,pos])
                pos+=1
        save_close("spectrogram_difference_heatmaps.png")

    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for split in labels:
        g=split_groups[split]
        if g["spec_min"]: axes[0,0].hist(g["spec_min"],bins=50,alpha=.45,density=True,label=split)
        if g["spec_max"]: axes[0,1].hist(g["spec_max"],bins=50,alpha=.45,density=True,label=split)
        if g["spec_finite_fraction"]: axes[1,0].hist(g["spec_finite_fraction"],bins=30,alpha=.45,density=True,label=split)
        if g["iq_clip_fraction"]: axes[1,1].hist(g["iq_clip_fraction"],bins=30,alpha=.45,density=True,label=split)
    for ax,title,xlabel in zip(axes.flat,
        ("Normalized spectrogram minima","Normalized spectrogram maxima",
         "Spectrogram finite fraction","IQ clipping fraction"),
        ("Value","Value","Fraction","Fraction")):
        ax.set_title(title); ax.set_xlabel(xlabel); ax.legend(fontsize="small")
    save_close("spectrogram_feature_distributions.png")

    fig,axes=plt.subplots(1,2,figsize=(14,5))
    aug_keys=sorted(augmentation_groups)
    aug_labels=[f"{k[0]}:{k[1]}" for k in aug_keys]
    aug_rms=[augmentation_groups[k]["iq_rms"] for k in aug_keys]
    if aug_rms: axes[0].boxplot(aug_rms,tick_labels=aug_labels,showfliers=False)
    axes[0].tick_params(axis="x",labelrotation=55); axes[0].set_title("IQ RMS by augmentation")
    aug_counts=[augmentation_groups[k]["examples"] for k in aug_keys]
    axes[1].bar(range(len(aug_labels)),aug_counts)
    axes[1].set_xticks(range(len(aug_labels)),aug_labels,rotation=55,ha="right")
    axes[1].set_title("Example count by augmentation"); axes[1].set_ylabel("Examples")
    save_close("augmentation_comparison.png")

    if rows:
        numeric_fields=["source_id","center_frequency_hz","window_start_sample","iq_rms",
                        "spectrogram_mean_db","spectrogram_std_db","spectrogram_finite_fraction",
                        "spectrogram_min","spectrogram_max"]
        data=np.array([[r[k] for k in numeric_fields] for r in rows],dtype=float)
        finite=np.isfinite(data)
        matrix=np.zeros((len(numeric_fields),len(numeric_fields)))
        for i in range(len(numeric_fields)):
            for j in range(len(numeric_fields)):
                valid=finite[:,i]&finite[:,j]
                if np.count_nonzero(valid)>2:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        matrix[i,j]=np.corrcoef(
                            data[valid,i], data[valid,j]
                        )[0,1]
                else: matrix[i,j]=np.nan
        fig,ax=plt.subplots(figsize=(11,9))
        im=ax.imshow(matrix,aspect="auto",cmap="coolwarm",vmin=-1,vmax=1)
        ax.set_xticks(range(len(numeric_fields)),numeric_fields,rotation=55,ha="right")
        ax.set_yticks(range(len(numeric_fields)),numeric_fields)
        ax.set_title("Example-level feature correlations")
        fig.colorbar(im,ax=ax,label="Pearson r")
        save_close("feature_correlation.png")

        fig,axes=plt.subplots(2,2,figsize=(14,9))
        for ax,field,title in zip(axes.flat,
            ("iq_rms","spectrogram_mean_db","spectrogram_std_db","window_start_sample"),
            ("IQ RMS by capture","Pre-normalization dB mean","Pre-normalization dB std","Window start offset")):
            by_split={s:[r[field] for r in rows if r["split"]==s and r[field] is not None] for s in labels}
            vals=[v for s,v in by_split.items() if v]
            names=[s for s,v in by_split.items() if v]
            if vals: ax.boxplot(vals,tick_labels=names,showfliers=False)
            ax.set_title(title)
        save_close("capture_metrics.png")

    # Multi-example spectrogram montage
    montage_rows=[r for r in rows if r["split"]=="train"][:12]
    populated=[]
    for split,example in examples.items():
        if example["spectrogram"] is not None:
            populated.append((split,example))
    if populated:
        fig,axes=plt.subplots(1,len(populated),figsize=(5*len(populated),4),squeeze=False)
        for ax,(split,example) in zip(axes[0],populated):
            im=ax.imshow(example["spectrogram"],aspect="auto",origin="upper",cmap="magma")
            ax.set_title(f"{split} example"); ax.set_xlabel("Frequency bin"); ax.set_ylabel("Time frame")
            fig.colorbar(im,ax=ax)
        save_close("example_montage.png")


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
