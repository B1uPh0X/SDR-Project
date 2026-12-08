#!/usr/bin/env python3
"""Train anomaly or frequency models from large HackRF IQ captures.

The default anomaly task learns a per-source PCA baseline from IQ features and
flags unusual windows without requiring anomaly labels. The optional frequency
task predicts metadata center frequency; in this dataset, frequency and
HackRF device are confounded. Entire captures are held out for testing.
Feature extraction streams on CPU workers; OpenCL model fitting uses available
GPUs.

Example:
    python3 train_rf_model.py
    python3 train_rf_model.py /path/to/RF_DATASET --task anomaly --workers 40
    python3 train_rf_model.py /path/to/RF_DATASET --task frequency --backend gpu
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
except ImportError as exc:
    raise SystemExit(
        "Missing ML dependency. Install numpy and scipy with "
        "`python3 -m pip install numpy scipy`."
    ) from exc


FFT_SIZE = 4096
SPECTRUM_BANDS = 256
FEATURE_NAMES = [
    "mean_i",
    "mean_q",
    "std_i",
    "std_q",
    "iq_correlation",
    "log10_mean_power",
    "peak_amplitude",
    "clipped_fraction",
] + [f"log10_psd_band_{index:03d}" for index in range(SPECTRUM_BANDS)]


def parse_args():
    default_root = Path(__file__).resolve().parent.parent / "RF_DATASET"
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\nExample:")[0],
        epilog=(
            "Examples:\n"
            "  python3 train_rf_model.py\n"
            "  python3 train_rf_model.py /path/to/RF_DATASET "
            "--task anomaly --workers 40 --backend gpu\n"
            "  python3 train_rf_model.py /path/to/RF_DATASET "
            "--task frequency --backend gpu"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=default_root,
        help=f"Dataset directory (default: {default_root})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "rf_model_output",
        help="Directory for the model and evaluation results.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Parallel capture readers/feature workers (default: all logical CPUs).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        help="IQ window duration for each training example (default: 1 second).",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Latest fraction of each class's captures held out for testing.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="Model fitting backend; auto uses all visible OpenCL GPUs when available.",
    )
    parser.add_argument(
        "--task",
        choices=("anomaly", "frequency"),
        default="anomaly",
        help="Train an unsupervised anomaly detector (default) or frequency classifier.",
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=0.95,
        help="Variance retained by the PCA normal model (default: 0.95).",
    )
    parser.add_argument(
        "--anomaly-quantile",
        type=float,
        default=0.99,
        help="Training-score quantile used as the anomaly threshold (default: 0.99).",
    )
    return parser.parse_args()


def capture_timestamp(metadata, path):
    value = metadata.get("timestamp_utc")
    if value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError):
            pass
    return path.stat().st_mtime


def load_captures(root):
    captures = []
    skipped = []
    for iq_path in sorted(root.rglob("*")):
        if not iq_path.is_file() or iq_path.suffix.lower() not in {".iq", ".rawiq"}:
            continue
        metadata_path = iq_path.with_suffix(".json")
        if not metadata_path.is_file():
            skipped.append(f"{iq_path}: missing metadata sidecar")
            continue
        try:
            with metadata_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            skipped.append(f"{metadata_path}: {exc}")
            continue
        if not isinstance(metadata, dict):
            skipped.append(f"{metadata_path}: metadata root is not an object")
            continue

        sample_rate = metadata.get("sample_rate")
        center_frequency = metadata.get(
            "frequency_hz", metadata.get("center_frequency_hz")
        )
        try:
            sample_rate = int(sample_rate)
            center_frequency = int(center_frequency)
        except (TypeError, ValueError, OverflowError):
            skipped.append(f"{metadata_path}: missing numeric sample rate/frequency")
            continue
        if sample_rate <= 0:
            skipped.append(f"{metadata_path}: sample rate must be positive")
            continue
        iq_format = metadata.get("format")
        if iq_format and iq_format != "signed_int8_interleaved_iq":
            skipped.append(f"{metadata_path}: unsupported IQ format {iq_format!r}")
            continue

        captures.append(
            {
                "path": iq_path,
                "relative_path": str(iq_path.relative_to(root)),
                "device": metadata.get("device") or iq_path.parent.name,
                "center_frequency_hz": center_frequency,
                "sample_rate": sample_rate,
                "timestamp": capture_timestamp(metadata, iq_path),
                "file_size_bytes": iq_path.stat().st_size,
                "expected_complex_samples": metadata.get(
                    "expected_complex_samples"
                ),
            }
        )
    return captures, skipped


def assign_capture_splits(captures, test_fraction):
    labels = sorted({capture["center_frequency_hz"] for capture in captures})
    if len(labels) != 2:
        raise SystemExit(
            f"Expected exactly two center-frequency classes; found {labels}."
        )
    label_ids = {label: index for index, label in enumerate(labels)}
    for capture in captures:
        capture["label_id"] = label_ids[capture["center_frequency_hz"]]
        capture["split"] = "train"

    for label in labels:
        class_captures = sorted(
            (c for c in captures if c["center_frequency_hz"] == label),
            key=lambda c: (c["timestamp"], c["relative_path"]),
        )
        if len(class_captures) < 2:
            raise SystemExit(
                f"Need at least two captures for {label} Hz to make a holdout."
            )
        test_count = max(1, math.ceil(len(class_captures) * test_fraction))
        if test_count >= len(class_captures):
            raise SystemExit(
                f"Test fraction leaves no training captures for {label} Hz."
            )
        for capture in class_captures[-test_count:]:
            capture["split"] = "test"
    return labels


def features_for_window(raw, window, window_power):
    samples = raw.reshape(-1, 2).astype(np.float32) / 128.0
    i = samples[:, 0]
    q = samples[:, 1]
    mean_i = float(np.mean(i))
    mean_q = float(np.mean(q))
    std_i = float(np.std(i))
    std_q = float(np.std(q))
    mean_power = float(np.mean(i * i + q * q))
    correlation = float(np.mean((i - mean_i) * (q - mean_q))) / (
        std_i * std_q + 1e-12
    )
    peak_amplitude = float(np.max(np.hypot(i, q)))
    clipped_fraction = float(np.count_nonzero((raw == -128) | (raw == 127))) / raw.size

    complex_samples = (i + 1j * q).astype(np.complex64)
    usable_samples = (complex_samples.size // FFT_SIZE) * FFT_SIZE
    frames = complex_samples[:usable_samples].reshape(-1, FFT_SIZE)
    transformed = np.fft.fftshift(
        np.fft.fft(frames * window, axis=1),
        axes=1,
    )
    fine_power = np.mean(np.abs(transformed) ** 2, axis=0) / (
        window_power * 2.0
    )
    band_power = fine_power.reshape(SPECTRUM_BANDS, -1).sum(axis=1)

    summary = np.asarray(
        [
            mean_i,
            mean_q,
            std_i,
            std_q,
            correlation,
            math.log10(max(mean_power / 2.0, 1e-12)),
            peak_amplitude,
            clipped_fraction,
        ],
        dtype=np.float32,
    )
    spectrum = np.log10(np.maximum(band_power, 1e-12)).astype(np.float32)
    return np.concatenate((summary, spectrum))


def extract_capture(capture, samples_per_window):
    bytes_per_window = samples_per_window * 2
    window = np.hanning(FFT_SIZE).astype(np.float32)
    window_power = float(np.sum(window * window))
    features = []
    bytes_read = 0
    with capture["path"].open("rb") as handle:
        while True:
            raw_bytes = handle.read(bytes_per_window)
            bytes_read += len(raw_bytes)
            if len(raw_bytes) < bytes_per_window:
                break
            raw = np.frombuffer(raw_bytes, dtype=np.int8)
            features.append(features_for_window(raw, window, window_power))
    if features:
        matrix = np.vstack(features).astype(np.float32, copy=False)
    else:
        matrix = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    return capture, matrix, bytes_read


def binary_metrics(truth, predicted):
    confusion = np.zeros((2, 2), dtype=np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    per_class = []
    for label_id in range(2):
        true_positive = int(confusion[label_id, label_id])
        false_positive = int(confusion[:, label_id].sum() - true_positive)
        false_negative = int(confusion[label_id, :].sum() - true_positive)
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(confusion[label_id, :].sum()),
            }
        )
    total = int(confusion.sum())
    return {
        "accuracy": float(np.trace(confusion) / total) if total else 0.0,
        "macro_f1": float(np.mean([metric["f1"] for metric in per_class])),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def fit_logistic_regression(features, labels, sample_weights, regularization):
    sample_weight_sum = float(sample_weights.sum())
    feature_count = features.shape[1]

    def objective(parameters):
        coefficients = parameters[:feature_count]
        intercept = parameters[-1]
        scores = features @ coefficients + intercept
        residual = (expit(scores) - labels) * sample_weights / sample_weight_sum
        loss = (
            np.dot(sample_weights, np.logaddexp(0.0, scores) - labels * scores)
            / sample_weight_sum
            + 0.5 * regularization * np.dot(coefficients, coefficients)
        )
        gradient = np.empty_like(parameters)
        gradient[:feature_count] = features.T @ residual + (
            regularization * coefficients
        )
        gradient[-1] = residual.sum()
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(feature_count + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 150, "ftol": 1e-8},
    )
    return result


OPENCL_LOGISTIC_KERNELS = r"""
__kernel void calculate_scores(
    __global const float *features,
    __global const float *coefficients,
    __global float *scores,
    const int row_count,
    const int feature_count,
    const float intercept)
{
    const int row = get_global_id(0);
    if (row >= row_count) return;
    float score = intercept;
    for (int feature = 0; feature < feature_count; ++feature)
        score += features[row * feature_count + feature] * coefficients[feature];
    scores[row] = score;
}

__kernel void calculate_residuals_and_loss(
    __global const float *scores,
    __global const float *labels,
    __global const float *sample_weights,
    __global float *residuals,
    __global float *loss_terms,
    const int row_count,
    const float total_weight)
{
    const int row = get_global_id(0);
    if (row >= row_count) return;
    const float score = scores[row];
    const float label = labels[row];
    const float weight = sample_weights[row];
    const float probability = score >= 0.0f
        ? 1.0f / (1.0f + exp(-score))
        : exp(score) / (1.0f + exp(score));
    const float softplus = score >= 0.0f
        ? score + log(1.0f + exp(-score))
        : log(1.0f + exp(score));
    residuals[row] = (probability - label) * weight / total_weight;
    loss_terms[row] = weight * (softplus - label * score) / total_weight;
}

__kernel void reduce_gradient(
    __global const float *transposed_features,
    __global const float *residuals,
    __global float *gradient,
    const int row_count,
    const int feature_count,
    __local float *partial)
{
    const int feature = get_group_id(0);
    const int lane = get_local_id(0);
    const int lane_count = get_local_size(0);
    float total = 0.0f;
    for (int row = lane; row < row_count; row += lane_count) {
        const float value = feature == feature_count
            ? 1.0f
            : transposed_features[feature * row_count + row];
        total += value * residuals[row];
    }
    partial[lane] = total;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lane_count / 2; stride > 0; stride /= 2) {
        if (lane < stride)
            partial[lane] += partial[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) gradient[feature] = partial[0];
}
"""

OPENCL_COVARIANCE_KERNEL = r"""
__kernel void covariance_matrix(
    __global const float *values,
    __global float *covariance,
    const int row_count,
    const int feature_count,
    __local float *tile_a,
    __local float *tile_b)
{
    const int row = get_group_id(0) * 16 + get_local_id(0);
    const int column = get_group_id(1) * 16 + get_local_id(1);
    const int local_row = get_local_id(0);
    const int local_column = get_local_id(1);
    float total = 0.0f;
    for (int base = 0; base < row_count; base += 16) {
        const int a_row = base + local_column;
        const int b_row = base + local_row;
        tile_a[local_row * 16 + local_column] =
            row < feature_count && a_row < row_count
                ? values[a_row * feature_count + row]
                : 0.0f;
        tile_b[local_row * 16 + local_column] =
            b_row < row_count && column < feature_count
                ? values[b_row * feature_count + column]
                : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int index = 0; index < 16; ++index)
            total += tile_a[local_row * 16 + index]
                * tile_b[index * 16 + local_column];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < feature_count && column < feature_count)
        covariance[row * feature_count + column] =
            total / (float)(row_count - 1);
}
"""


def visible_opencl_gpus():
    try:
        import pyopencl as cl

        devices = [
            device
            for platform in cl.get_platforms()
            for device in platform.get_devices(device_type=cl.device_type.GPU)
        ]
    except Exception as exc:
        return None, [], str(exc)
    if not devices:
        return cl, [], "No OpenCL GPU devices were found."
    return cl, devices, None


def covariance_on_gpu(matrix, device, cl, context, program):
    rows, columns = matrix.shape
    values = np.ascontiguousarray(
        matrix - matrix.mean(axis=0, dtype=np.float64),
        dtype=np.float32,
    )
    covariance = np.empty((columns, columns), dtype=np.float32)
    queue = cl.CommandQueue(context, device=device)
    value_buffer = cl.Buffer(
        context,
        cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
        hostbuf=values,
    )
    covariance_buffer = cl.Buffer(
        context,
        cl.mem_flags.WRITE_ONLY,
        size=covariance.nbytes,
    )
    kernel = program.covariance_matrix
    tile_bytes = 16 * 16 * np.dtype(np.float32).itemsize
    groups = math.ceil(columns / 16) * 16
    kernel(
        queue,
        (groups, groups),
        (16, 16),
        value_buffer,
        covariance_buffer,
        np.int32(rows),
        np.int32(columns),
        cl.LocalMemory(tile_bytes),
        cl.LocalMemory(tile_bytes),
    )
    cl.enqueue_copy(queue, covariance, covariance_buffer, is_blocking=True)
    return covariance


def pca_anomaly_scores(features, mean, scale, components, eigenvalues):
    normalized = (features - mean) / scale
    coordinates = normalized @ components.T
    reconstruction = coordinates @ components
    residual_power = np.mean(
        (normalized - reconstruction) ** 2,
        axis=1,
    )
    retained_variance_score = np.mean(
        coordinates**2 / eigenvalues,
        axis=1,
    )
    return residual_power + retained_variance_score


def write_anomaly_outputs(
    output,
    report,
    model_arrays,
    captures,
    capture_ids,
    labels,
    splits,
    scores,
    thresholds,
    window_seconds,
):
    capture_rows = []
    anomaly_rows = []
    source_summaries = []
    for label_id, source in enumerate(report["sources"]):
        source_mask = labels == label_id
        threshold = thresholds[label_id]
        train_mask = source_mask & (splits == "train")
        test_mask = source_mask & (splits == "test")
        source_summaries.append(
            {
                **source,
                "training_window_count": int(train_mask.sum()),
                "test_window_count": int(test_mask.sum()),
                "training_threshold": float(threshold),
                "training_anomaly_fraction": float(
                    np.mean(scores[train_mask] > threshold)
                ),
                "test_anomaly_fraction": float(
                    np.mean(scores[test_mask] > threshold)
                ),
            }
        )

    for capture_id, capture in enumerate(captures):
        mask = capture_ids == capture_id
        capture_scores = scores[mask]
        label_id = capture["label_id"]
        threshold = thresholds[label_id]
        anomaly_fraction = float(np.mean(capture_scores > threshold))
        capture_rows.append(
            {
                "file": capture["relative_path"],
                "device": capture["device"],
                "center_frequency_hz": capture["center_frequency_hz"],
                "split": capture["split"],
                "window_count": int(mask.sum()),
                "mean_anomaly_score": float(np.mean(capture_scores)),
                "p95_anomaly_score": float(np.quantile(capture_scores, 0.95)),
                "max_anomaly_score": float(np.max(capture_scores)),
                "window_anomaly_count": int(np.count_nonzero(capture_scores > threshold)),
                "window_anomaly_fraction": anomaly_fraction,
                "capture_flagged": bool(
                    np.quantile(capture_scores, 0.95) > threshold
                ),
            }
        )
        for window_index in np.flatnonzero(capture_scores > threshold):
            anomaly_rows.append(
                {
                    "file": capture["relative_path"],
                    "device": capture["device"],
                    "center_frequency_hz": capture["center_frequency_hz"],
                    "split": capture["split"],
                    "window_index": int(window_index),
                    "offset_seconds": float(window_index * window_seconds),
                    "anomaly_score": float(capture_scores[window_index]),
                    "threshold": float(threshold),
                }
            )

    capture_rows.sort(key=lambda row: row["p95_anomaly_score"], reverse=True)
    anomaly_rows.sort(key=lambda row: row["anomaly_score"], reverse=True)
    report["sources"] = source_summaries
    report["flagged_capture_count"] = sum(
        row["capture_flagged"] and row["split"] == "test"
        for row in capture_rows
    )
    report["test_capture_count"] = sum(
        row["split"] == "test" for row in capture_rows
    )
    report["test_window_anomaly_count"] = sum(
        row["split"] == "test" for row in anomaly_rows
    )
    report["top_test_anomalies"] = [
        row for row in anomaly_rows if row["split"] == "test"
    ][:25]

    with (output / "capture_anomaly_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(capture_rows[0]))
        writer.writeheader()
        writer.writerows(capture_rows)
    anomaly_fields = [
        "file",
        "device",
        "center_frequency_hz",
        "split",
        "window_index",
        "offset_seconds",
        "anomaly_score",
        "threshold",
    ]
    with (output / "window_anomalies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=anomaly_fields)
        writer.writeheader()
        writer.writerows(anomaly_rows)
    np.savez_compressed(output / "rf_anomaly_model.npz", **model_arrays)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Missing plot dependency. Install matplotlib with "
            "`python3 -m pip install matplotlib`."
        ) from exc

    figure, axes = plt.subplots(
        len(report["sources"]), 1, figsize=(11, 4 * len(report["sources"]))
    )
    axes = np.atleast_1d(axes)
    for label_id, (axis, source) in enumerate(
        zip(axes, report["sources"])
    ):
        source_mask = labels == label_id
        axis.hist(
            scores[source_mask & (splits == "train")],
            bins=80,
            alpha=0.65,
            label="Training windows",
            density=True,
        )
        axis.hist(
            scores[source_mask & (splits == "test")],
            bins=80,
            alpha=0.55,
            label="Held-out windows",
            density=True,
        )
        axis.axvline(
            thresholds[label_id],
            color="red",
            linestyle="--",
            label=(
                f"Training {report['anomaly_quantile'] * 100:g}th-percentile "
                "threshold"
            ),
        )
        axis.set_title(
            f"{source['device']} at "
            f"{source['center_frequency_hz'] / 1e6:g} MHz"
        )
        axis.set_xlabel("PCA anomaly score")
        axis.set_ylabel("Density")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "anomaly_score_distributions.png", dpi=150)
    plt.close(figure)

    with (output / "anomaly_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


def train_anomaly_model(
    features,
    labels,
    capture_ids,
    captures,
    splits,
    center_frequencies,
    sample_rate,
    window_seconds,
    pca_variance,
    anomaly_quantile,
    use_gpu,
    cl,
    devices,
    context,
    covariance_program,
    total_bytes_read,
    skipped,
    failed_reads,
    workers,
    start_time,
    dataset_root,
    output,
):
    source_models = {}
    sources = []
    prepared_sources = {}
    for label_id, frequency in enumerate(center_frequencies):
        train_mask = (labels == label_id) & (splits == "train")
        training_features = features[train_mask]
        mean = training_features.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = training_features.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-8] = 1.0
        normalized = np.ascontiguousarray(
            (training_features - mean) / scale,
            dtype=np.float32,
        )
        prepared_sources[label_id] = (training_features, mean, scale, normalized)

    covariances = {}
    if use_gpu:
        with ThreadPoolExecutor(
            max_workers=min(len(prepared_sources), len(devices))
        ) as executor:
            futures = {
                label_id: executor.submit(
                    covariance_on_gpu,
                    prepared_sources[label_id][3],
                    devices[label_id % len(devices)],
                    cl,
                    context,
                    covariance_program,
                )
                for label_id in prepared_sources
            }
            covariances = {
                label_id: future.result()
                for label_id, future in futures.items()
            }
    else:
        covariances = {
            label_id: np.cov(
                prepared_sources[label_id][3], rowvar=False, ddof=1
            ).astype(np.float32)
            for label_id in prepared_sources
        }

    for label_id, frequency in enumerate(center_frequencies):
        training_features, mean, scale, _ = prepared_sources[label_id]
        covariance = covariances[label_id]
        covariance = (covariance + covariance.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        total_variance = float(eigenvalues.sum())
        if total_variance <= 1e-12:
            raise RuntimeError(
                f"Training features for {frequency} Hz have no variance."
            )
        component_count = int(
            np.searchsorted(
                np.cumsum(eigenvalues) / total_variance,
                pca_variance,
            )
            + 1
        )
        component_count = min(component_count, len(eigenvalues) - 1)
        components = np.ascontiguousarray(
            eigenvectors[:, :component_count].T,
            dtype=np.float32,
        )
        retained_eigenvalues = np.maximum(
            eigenvalues[:component_count],
            max(float(eigenvalues[0]) * 1e-6, 1e-8),
        ).astype(np.float32)
        train_scores = pca_anomaly_scores(
            training_features, mean, scale, components, retained_eigenvalues
        )
        threshold = float(np.quantile(train_scores, anomaly_quantile))
        source_models[label_id] = (
            mean,
            scale,
            components,
            retained_eigenvalues,
            threshold,
        )
        sources.append(
            {
                "label_id": label_id,
                "center_frequency_hz": frequency,
                "devices": sorted(
                    {
                        capture["device"]
                        for capture in captures
                        if capture["label_id"] == label_id
                    }
                ),
                "device": next(
                    (
                        capture["device"]
                        for capture in captures
                        if capture["label_id"] == label_id
                    ),
                    "unknown",
                ),
                "pca_components": component_count,
                "pca_variance_retained": float(
                    eigenvalues[:component_count].sum() / total_variance
                ),
                "train_capture_count": sum(
                    capture["label_id"] == label_id
                    and capture["split"] == "train"
                    for capture in captures
                ),
                "test_capture_count": sum(
                    capture["label_id"] == label_id
                    and capture["split"] == "test"
                    for capture in captures
                ),
            }
        )

    scores = np.empty(len(labels), dtype=np.float32)
    thresholds = {}
    model_arrays = {
        "center_frequencies_hz": np.asarray(
            center_frequencies, dtype=np.int64
        ),
        "feature_names": np.asarray(FEATURE_NAMES),
        "sample_rate": np.asarray(sample_rate),
        "window_seconds": np.asarray(window_seconds),
        "pca_variance": np.asarray(pca_variance),
        "anomaly_quantile": np.asarray(anomaly_quantile),
    }
    for label_id, frequency in enumerate(center_frequencies):
        mean, scale, components, eigenvalues, threshold = source_models[label_id]
        source_mask = labels == label_id
        scores[source_mask] = pca_anomaly_scores(
            features[source_mask],
            mean,
            scale,
            components,
            eigenvalues,
        ).astype(np.float32)
        thresholds[label_id] = threshold
        model_arrays[f"mean_{label_id}"] = mean
        model_arrays[f"scale_{label_id}"] = scale
        model_arrays[f"components_{label_id}"] = components
        model_arrays[f"eigenvalues_{label_id}"] = eigenvalues
        model_arrays[f"threshold_{label_id}"] = np.asarray(threshold)

    report = {
        "task": "unsupervised per-source IQ anomaly detection",
        "algorithm": (
            "Per-source PCA normal model; anomaly score is the sum of "
            "normalized retained-subspace Mahalanobis distance and "
            "discarded-subspace reconstruction error."
        ),
        "label_note": (
            "No anomaly ground truth exists. Center frequency/device metadata "
            "is used only to maintain separate source baselines, not as the "
            "anomaly target. Flagged windows are candidates for review, not "
            "confirmed faults or signals."
        ),
        "split_method": (
            "Latest timestamp-ordered captures per source held out; all "
            "windows from each capture stay in one split."
        ),
        "dataset": str(dataset_root),
        "sample_rate": sample_rate,
        "window_seconds": window_seconds,
        "feature_count": len(FEATURE_NAMES),
        "feature_window_count": int(len(labels)),
        "sources": sources,
        "pca_variance_target": pca_variance,
        "anomaly_quantile": anomaly_quantile,
        "backend": "opencl_gpu" if use_gpu else "cpu",
        "gpu_used": use_gpu,
        "gpu_devices": [device.name.strip() for device in devices]
        if use_gpu
        else [],
        "workers": workers,
        "logical_cpu_count": os.cpu_count(),
        "iq_bytes_read": total_bytes_read,
        "iq_bytes_read_gib": total_bytes_read / (1024**3),
        "skipped": skipped,
        "read_errors": failed_reads,
        "elapsed_seconds": time.monotonic() - start_time,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_anomaly_outputs(
        output,
        report,
        model_arrays,
        captures,
        capture_ids,
        labels,
        splits,
        scores,
        thresholds,
        window_seconds,
    )
    print(
        f"Flagged {report['test_window_anomaly_count']:,} held-out windows "
        f"and {report['flagged_capture_count']} held-out captures as candidates."
    )
    print(f"Anomaly model and report written to {output}")


def fit_opencl_logistic_regression(
    features,
    labels,
    sample_weights,
    regularization,
    cl,
    devices,
):
    feature_count = features.shape[1]
    total_weight = np.float32(sample_weights.sum())
    context = cl.Context(devices=devices)
    program = cl.Program(context, OPENCL_LOGISTIC_KERNELS).build()
    local_size = 128
    gpu_parts = []

    for device, row_indices in zip(devices, np.array_split(np.arange(len(labels)), len(devices))):
        if row_indices.size == 0:
            continue
        queue = cl.CommandQueue(context, device=device)
        feature_rows = np.ascontiguousarray(
            features[row_indices], dtype=np.float32
        )
        feature_columns = np.ascontiguousarray(feature_rows.T)
        part_labels = np.ascontiguousarray(labels[row_indices], dtype=np.float32)
        part_weights = np.ascontiguousarray(
            sample_weights[row_indices], dtype=np.float32
        )
        row_count = len(row_indices)
        read_only_copy = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        gpu_parts.append(
            {
                "device": device,
                "queue": queue,
                "rows": row_count,
                "feature_rows": cl.Buffer(
                    context, read_only_copy, hostbuf=feature_rows
                ),
                "feature_columns": cl.Buffer(
                    context, read_only_copy, hostbuf=feature_columns
                ),
                "labels": cl.Buffer(context, read_only_copy, hostbuf=part_labels),
                "sample_weights": cl.Buffer(
                    context, read_only_copy, hostbuf=part_weights
                ),
                "coefficients": cl.Buffer(
                    context,
                    cl.mem_flags.READ_ONLY,
                    size=feature_count * np.dtype(np.float32).itemsize,
                ),
                "scores": cl.Buffer(
                    context,
                    cl.mem_flags.READ_WRITE,
                    size=row_count * np.dtype(np.float32).itemsize,
                ),
                "residuals": cl.Buffer(
                    context,
                    cl.mem_flags.READ_WRITE,
                    size=row_count * np.dtype(np.float32).itemsize,
                ),
                "loss_terms": cl.Buffer(
                    context,
                    cl.mem_flags.READ_WRITE,
                    size=row_count * np.dtype(np.float32).itemsize,
                ),
                "gradient": cl.Buffer(
                    context,
                    cl.mem_flags.WRITE_ONLY,
                    size=(feature_count + 1) * np.dtype(np.float32).itemsize,
                ),
                "host_gradient": np.empty(feature_count + 1, dtype=np.float32),
                "host_loss": np.empty(row_count, dtype=np.float32),
            }
        )
    if not gpu_parts:
        raise RuntimeError("No training rows were assigned to an OpenCL GPU.")

    def objective(parameters):
        coefficients = np.ascontiguousarray(
            parameters[:feature_count], dtype=np.float32
        )
        intercept = np.float32(parameters[-1])
        for part in gpu_parts:
            queue = part["queue"]
            cl.enqueue_copy(queue, part["coefficients"], coefficients)
            program.calculate_scores(
                queue,
                (math.ceil(part["rows"] / local_size) * local_size,),
                (local_size,),
                part["feature_rows"],
                part["coefficients"],
                part["scores"],
                np.int32(part["rows"]),
                np.int32(feature_count),
                intercept,
            )
            program.calculate_residuals_and_loss(
                queue,
                (math.ceil(part["rows"] / local_size) * local_size,),
                (local_size,),
                part["scores"],
                part["labels"],
                part["sample_weights"],
                part["residuals"],
                part["loss_terms"],
                np.int32(part["rows"]),
                total_weight,
            )
            program.reduce_gradient(
                queue,
                ((feature_count + 1) * local_size,),
                (local_size,),
                part["feature_columns"],
                part["residuals"],
                part["gradient"],
                np.int32(part["rows"]),
                np.int32(feature_count),
                cl.LocalMemory(local_size * np.dtype(np.float32).itemsize),
            )
            cl.enqueue_copy(
                queue, part["host_loss"], part["loss_terms"], is_blocking=False
            )
            cl.enqueue_copy(
                queue,
                part["host_gradient"],
                part["gradient"],
                is_blocking=False,
            )
        loss = 0.0
        gradient = np.zeros(feature_count + 1, dtype=np.float64)
        for part in gpu_parts:
            part["queue"].finish()
            loss += float(part["host_loss"].sum(dtype=np.float64))
            gradient += part["host_gradient"]
        loss += 0.5 * regularization * float(
            np.dot(parameters[:feature_count], parameters[:feature_count])
        )
        gradient[:feature_count] += regularization * parameters[:feature_count]
        return loss, gradient

    return minimize(
        objective,
        np.zeros(feature_count + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 150, "ftol": 1e-8},
    )


def main():
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {root}")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1.")
    if not math.isfinite(args.window_seconds) or args.window_seconds <= 0:
        raise SystemExit("--window-seconds must be a positive number.")
    if not 0 < args.test_fraction < 0.5:
        raise SystemExit("--test-fraction must be greater than 0 and less than 0.5.")
    if not 0 < args.pca_variance < 1:
        raise SystemExit("--pca-variance must be greater than 0 and less than 1.")
    if not 0 < args.anomaly_quantile < 1:
        raise SystemExit("--anomaly-quantile must be greater than 0 and less than 1.")

    opencl, gpu_devices, gpu_unavailable_reason = visible_opencl_gpus()
    use_gpu = args.backend != "cpu" and bool(gpu_devices)
    if args.backend == "gpu" and not use_gpu:
        raise SystemExit(
            f"GPU backend requested but unavailable: {gpu_unavailable_reason}"
        )
    covariance_context = None
    covariance_program = None
    if use_gpu:
        gpu_names = [device.name.strip() for device in gpu_devices]
        print(f"OpenCL GPUs available: {', '.join(gpu_names)}")
        if args.task == "anomaly":
            covariance_context = opencl.Context(devices=gpu_devices)
            covariance_program = opencl.Program(
                covariance_context, OPENCL_COVARIANCE_KERNEL
            ).build()
    elif args.backend == "auto" and gpu_unavailable_reason:
        print(
            f"GPU unavailable ({gpu_unavailable_reason}); using CPU.",
            file=sys.stderr,
        )

    start_time = time.monotonic()
    captures, skipped = load_captures(root)
    if not captures:
        raise SystemExit(f"No usable IQ captures with metadata found under {root}.")
    center_frequencies = assign_capture_splits(captures, args.test_fraction)

    sample_rates = {capture["sample_rate"] for capture in captures}
    if len(sample_rates) != 1:
        raise SystemExit(
            "Captures must share one sample rate for these fixed spectral "
            f"features; found {sorted(sample_rates)}."
        )
    sample_rate = next(iter(sample_rates))
    samples_per_window = int(round(sample_rate * args.window_seconds))
    if samples_per_window < FFT_SIZE:
        raise SystemExit(
            f"Window contains {samples_per_window} samples; need at least "
            f"{FFT_SIZE}. Increase --window-seconds."
        )
    if samples_per_window % FFT_SIZE:
        samples_per_window -= samples_per_window % FFT_SIZE
    bytes_per_window = samples_per_window * 2

    print(
        f"Captures: {len(captures)}; classes: {center_frequencies}; "
        f"window: {samples_per_window / sample_rate:g}s; workers: {args.workers}"
    )
    print(
        "Reading IQ data and extracting spectral/statistical features; "
        "the full usable IQ contents of each capture are streamed."
    )
    feature_parts = []
    label_parts = []
    capture_id_parts = []
    loaded_captures = []
    total_bytes_read = 0
    failed_reads = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(extract_capture, capture, samples_per_window)
            for capture in captures
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                capture, matrix, bytes_read = future.result()
            except OSError as exc:
                failed_reads.append(str(exc))
                print(f"ERROR: {exc}", file=sys.stderr)
                continue
            total_bytes_read += bytes_read
            if matrix.shape[0] == 0:
                skipped.append(f"{capture['relative_path']}: no complete windows")
                continue
            capture_id = len(loaded_captures)
            loaded_captures.append(capture)
            feature_parts.append(matrix)
            label_parts.append(
                np.full(matrix.shape[0], capture["label_id"], dtype=np.int8)
            )
            capture_id_parts.append(
                np.full(matrix.shape[0], capture_id, dtype=np.int32)
            )
            if completed % 10 == 0 or completed == len(captures):
                print(f"Processed {completed}/{len(captures)} captures")

    if not feature_parts:
        raise SystemExit("No complete IQ windows were extracted.")
    features = np.concatenate(feature_parts, axis=0)
    labels = np.concatenate(label_parts)
    capture_ids = np.concatenate(capture_id_parts)
    capture_splits = np.asarray(
        [capture["split"] for capture in loaded_captures], dtype="U5"
    )
    is_train = capture_splits[capture_ids] == "train"
    is_test = ~is_train
    if not np.any(is_train) or not np.any(is_test):
        raise SystemExit("Feature extraction left an empty train or test split.")

    if args.task == "anomaly":
        print(
            f"Training per-source PCA anomaly models on "
            f"{int(is_train.sum()):,} windows; scoring "
            f"{int(is_test.sum()):,} held-out windows."
        )
        if use_gpu:
            print("Computing source covariance matrices on both OpenCL GPUs.")
        else:
            print("Computing source covariance matrices on CPU.")
        train_anomaly_model(
            features=features,
            labels=labels,
            capture_ids=capture_ids,
            captures=loaded_captures,
            splits=capture_splits[capture_ids],
            center_frequencies=center_frequencies,
            sample_rate=sample_rate,
            window_seconds=samples_per_window / sample_rate,
            pca_variance=args.pca_variance,
            anomaly_quantile=args.anomaly_quantile,
            use_gpu=use_gpu,
            cl=opencl,
            devices=gpu_devices,
            context=covariance_context,
            covariance_program=covariance_program,
            total_bytes_read=total_bytes_read,
            skipped=skipped,
            failed_reads=failed_reads,
            workers=args.workers,
            start_time=start_time,
            dataset_root=root,
            output=output,
        )
        if failed_reads:
            raise SystemExit(f"Completed with {len(failed_reads)} IQ read error(s).")
        return

    x_train_raw = features[is_train].astype(np.float64)
    y_train = labels[is_train].astype(np.float64)
    x_test_raw = features[is_test].astype(np.float64)
    y_test = labels[is_test]
    train_capture_ids = capture_ids[is_train]
    capture_window_counts = np.bincount(
        train_capture_ids, minlength=len(loaded_captures)
    )
    sample_weights = 1.0 / capture_window_counts[train_capture_ids]
    sample_weights *= len(np.unique(train_capture_ids)) / sample_weights.sum()

    feature_mean = x_train_raw.mean(axis=0)
    feature_scale = x_train_raw.std(axis=0)
    feature_scale[feature_scale < 1e-8] = 1.0
    x_train = (x_train_raw - feature_mean) / feature_scale
    x_test = (x_test_raw - feature_mean) / feature_scale
    del x_train_raw, x_test_raw, features

    print(
        f"Training on {len(y_train):,} windows from "
        f"{len(np.unique(train_capture_ids))} captures; "
        f"testing on {len(y_test):,} windows."
    )
    if use_gpu:
        print(f"Training on {len(gpu_devices)} OpenCL GPU(s): {', '.join(gpu_names)}")
        optimized = fit_opencl_logistic_regression(
            x_train,
            y_train,
            sample_weights,
            regularization=1e-3,
            cl=opencl,
            devices=gpu_devices,
        )
    else:
        print("Training logistic regression on CPU.")
        optimized = fit_logistic_regression(
            x_train, y_train, sample_weights, regularization=1e-3
        )
    coefficients = optimized.x[:-1]
    intercept = float(optimized.x[-1])
    window_probabilities = expit(x_test @ coefficients + intercept)
    window_predictions = (window_probabilities >= 0.5).astype(np.int8)
    window_metrics = binary_metrics(y_test, window_predictions)

    test_capture_ids = np.unique(capture_ids[is_test])
    test_window_capture_ids = capture_ids[is_test]
    capture_truth = []
    capture_predictions = []
    capture_rows = []
    for capture_id in test_capture_ids:
        mask = test_window_capture_ids == capture_id
        probability = float(window_probabilities[mask].mean())
        predicted_label = int(probability >= 0.5)
        capture = loaded_captures[int(capture_id)]
        truth = int(capture["label_id"])
        capture_truth.append(truth)
        capture_predictions.append(predicted_label)
        capture_rows.append(
            {
                "file": capture["relative_path"],
                "device": capture["device"],
                "true_center_frequency_hz": capture["center_frequency_hz"],
                "predicted_center_frequency_hz": center_frequencies[
                    predicted_label
                ],
                "probability_class_1": probability,
                "test_windows": int(mask.sum()),
                "correct": predicted_label == truth,
            }
        )
    capture_metrics = binary_metrics(
        np.asarray(capture_truth, dtype=np.int8),
        np.asarray(capture_predictions, dtype=np.int8),
    )

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "rf_frequency_model.npz",
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        coefficients=coefficients,
        intercept=np.asarray(intercept),
        center_frequencies_hz=np.asarray(center_frequencies, dtype=np.int64),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    with (output / "capture_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(capture_rows[0]))
        writer.writeheader()
        writer.writerows(capture_rows)

    class_details = []
    for label_id, frequency in enumerate(center_frequencies):
        class_captures = [
            c for c in loaded_captures if c["center_frequency_hz"] == frequency
        ]
        devices = sorted({c["device"] for c in class_captures})
        class_details.append(
            {
                "label_id": label_id,
                "center_frequency_hz": frequency,
                "devices": devices,
                "capture_count": len(class_captures),
                "train_capture_count": sum(
                    c["split"] == "train" for c in class_captures
                ),
                "test_capture_count": sum(
                    c["split"] == "test" for c in class_captures
                ),
            }
        )
    top_features = sorted(
        zip(FEATURE_NAMES, coefficients.tolist()),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:20]
    report = {
        "task": "predict metadata center frequency from IQ-derived features",
        "scope_note": (
            "This is not a modulation/emitter classifier. In this dataset, "
            "center frequency and HackRF device are confounded."
        ),
        "dataset": str(root),
        "class_details": class_details,
        "split_method": (
            "Latest timestamp-ordered captures per class held out as test; "
            "no windows from a test capture enter training."
        ),
        "test_fraction_per_class": args.test_fraction,
        "window_seconds": samples_per_window / sample_rate,
        "sample_rate": sample_rate,
        "fft_size": FFT_SIZE,
        "spectrum_bands": SPECTRUM_BANDS,
        "feature_count": len(FEATURE_NAMES),
        "feature_window_count": int(len(labels)),
        "iq_bytes_read": total_bytes_read,
        "iq_bytes_read_gib": total_bytes_read / (1024**3),
        "workers": args.workers,
        "logical_cpu_count": os.cpu_count(),
        "training_backend": "opencl_gpu" if use_gpu else "cpu",
        "gpu_used": use_gpu,
        "gpu_devices": gpu_names,
        "optimizer": {
            "name": "L-BFGS logistic regression with L2 regularization",
            "success": bool(optimized.success),
            "message": str(optimized.message),
            "iterations": int(optimized.nit),
            "final_loss": float(optimized.fun),
        },
        "window_level_test_metrics": window_metrics,
        "capture_level_test_metrics": capture_metrics,
        "top_standardized_coefficients": [
            {"feature": name, "coefficient_for_class_1": value}
            for name, value in top_features
        ],
        "skipped": skipped,
        "read_errors": failed_reads,
        "elapsed_seconds": time.monotonic() - start_time,
    }
    with (output / "training_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    print(
        "Capture-level held-out accuracy: "
        f"{capture_metrics['accuracy']:.3f}; "
        f"macro-F1: {capture_metrics['macro_f1']:.3f}"
    )
    print(f"Model and report written to {output}")
    if failed_reads:
        raise SystemExit(f"Completed with {len(failed_reads)} IQ read error(s).")


if __name__ == "__main__":
    main()
