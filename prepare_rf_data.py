#!/usr/bin/env python3
"""Prepare HackRF int8 IQ recordings as sharded IQ/STFT ML examples.

The script keeps whole captures in a single chronological train/validation/
test split, fits no normalization from validation or test data, and augments
training examples only. It never modifies input IQ or metadata files.

Example:
    python3 prepare_rf_data.py /path/to/RF_DATASET --output ./rf_prepared_dataset
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install NumPy with "
        "`python3 -m pip install numpy`."
    ) from exc


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "rf_prepared_dataset"
IQ_FORMAT = "signed_int8_interleaved_iq"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\nExample:")[0],
        epilog=(
            "Example:\n"
            "  python3 prepare_rf_data.py /path/to/RF_DATASET "
            "--output ./rf_prepared_dataset"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset", type=Path, help="Input dataset root.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"New output directory (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=0.05,
        help="Duration of each IQ example (default: 0.05 seconds).",
    )
    parser.add_argument(
        "--windows-per-capture",
        type=int,
        default=8,
        help="Time-spread windows sampled from each capture (default: 8).",
    )
    parser.add_argument(
        "--augmentations",
        type=int,
        default=2,
        help="Additional randomized variants per training window (default: 2).",
    )
    parser.add_argument(
        "--fft-size",
        type=int,
        default=512,
        help="Complex STFT FFT size; must be a power of two (default: 512).",
    )
    parser.add_argument(
        "--hop-size",
        type=int,
        default=128,
        help="STFT hop size in samples (default: 128).",
    )
    parser.add_argument(
        "--normalization",
        choices=("per-sample", "none"),
        default="per-sample",
        help=(
            "Normalize each log-power spectrogram independently; its dB mean "
            "and standard deviation are retained as sample metadata."
        ),
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Chronologically held-out validation fraction per source (default: 0.1).",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Latest chronologically held-out test fraction per source (default: 0.2).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=32,
        help="Examples per uncompressed NPZ shard (default: 32).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Parallel capture readers (default: all logical CPUs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261208,
        help="Random seed for window selection and augmentation.",
    )
    parser.add_argument(
        "--max-frequency-offset-fraction",
        type=float,
        default=0.02,
        help="Maximum absolute CFO as a fraction of sample rate (default: 0.02).",
    )
    parser.add_argument(
        "--noise-snr-db",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(20.0, 40.0),
        help="Uniform complex-noise SNR range in dB (default: 20 40).",
    )
    parser.add_argument(
        "--max-time-shift-fraction",
        type=float,
        default=0.02,
        help="Maximum circular time shift as a window fraction (default: 0.02).",
    )
    parser.add_argument(
        "--max-fading-tap",
        type=float,
        default=0.25,
        help="Maximum secondary-path amplitude for mild two-path fading (default: 0.25).",
    )
    parser.add_argument(
        "--max-delay-fraction",
        type=float,
        default=0.01,
        help="Maximum two-path delay as a window fraction (default: 0.01).",
    )
    parser.add_argument(
        "--max-captures",
        type=int,
        default=None,
        help="Optional limit for a small review run; not set by default.",
    )
    parser.add_argument(
        "--omit-iq",
        action="store_true",
        help="Store spectrograms and metadata only, omitting real/imag IQ arrays.",
    )
    return parser.parse_args()


def capture_time(metadata, path):
    timestamp = metadata.get("timestamp_utc")
    if timestamp:
        try:
            return datetime.fromisoformat(
                str(timestamp).replace("Z", "+00:00")
            ).timestamp()
        except (TypeError, ValueError, OverflowError):
            pass
    return path.stat().st_mtime


def discover_captures(root):
    captures = []
    skipped = []
    read_errors = []
    for iq_path in sorted(root.rglob("*")):
        if not iq_path.is_file() or iq_path.suffix.lower() not in {".iq", ".rawiq"}:
            continue
        metadata_path = iq_path.with_suffix(".json")
        if not metadata_path.is_file():
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": "missing metadata sidecar",
                }
            )
            continue
        try:
            with metadata_path.open(encoding="utf-8") as handle:
                metadata = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": f"invalid metadata: {exc}",
                }
            )
            continue
        if not isinstance(metadata, dict):
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": "metadata root must be a JSON object",
                }
            )
            continue

        try:
            sample_rate = int(metadata["sample_rate"])
            center_frequency_value = metadata.get("frequency_hz")
            if center_frequency_value is None:
                center_frequency_value = metadata.get("center_frequency_hz")
            center_frequency = int(center_frequency_value)
        except (KeyError, TypeError, ValueError, OverflowError):
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": "metadata needs numeric sample_rate and center frequency",
                }
            )
            continue
        if sample_rate <= 0:
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": "sample_rate must be positive",
                }
            )
            continue
        iq_format = metadata.get("format")
        if iq_format and iq_format != IQ_FORMAT:
            skipped.append(
                {
                    "file": str(iq_path.relative_to(root)),
                    "reason": f"unsupported IQ format {iq_format!r}",
                }
            )
            continue

        device = str(metadata.get("device") or iq_path.parent.name)
        captures.append(
            {
                "path": iq_path,
                "relative_path": str(iq_path.relative_to(root)),
                "metadata_path": str(metadata_path.relative_to(root)),
                "device": device,
                "center_frequency_hz": center_frequency,
                "sample_rate": sample_rate,
                "timestamp": capture_time(metadata, iq_path),
                "file_size_bytes": iq_path.stat().st_size,
                "expected_complex_samples": metadata.get(
                    "expected_complex_samples"
                ),
                "source_key": (device, center_frequency),
            }
        )
    return captures, skipped, read_errors


def split_by_capture(captures, validation_fraction, test_fraction):
    grouped = defaultdict(list)
    for capture in captures:
        grouped[capture["source_key"]].append(capture)

    source_labels = []
    for source_id, (source_key, source_captures) in enumerate(
        sorted(grouped.items())
    ):
        ordered = sorted(
            source_captures,
            key=lambda capture: (capture["timestamp"], capture["relative_path"]),
        )
        count = len(ordered)
        if count < 3:
            raise ValueError(
                f"Source {source_key!r} has {count} captures; at least 3 are "
                "required for train/validation/test splits."
            )
        test_count = max(1, math.ceil(count * test_fraction))
        validation_count = max(1, math.ceil(count * validation_fraction))
        if test_count + validation_count >= count:
            raise ValueError(
                f"Fractions leave no training captures for source {source_key!r}."
            )

        train_end = count - validation_count - test_count
        validation_end = count - test_count
        for capture in ordered[:train_end]:
            capture["split"] = "train"
            capture["source_id"] = source_id
        for capture in ordered[train_end:validation_end]:
            capture["split"] = "validation"
            capture["source_id"] = source_id
        for capture in ordered[validation_end:]:
            capture["split"] = "test"
            capture["source_id"] = source_id
        source_labels.append(
            {
                "source_id": source_id,
                "device": source_key[0],
                "center_frequency_hz": source_key[1],
                "capture_count": count,
                "train_capture_count": train_end,
                "validation_capture_count": validation_count,
                "test_capture_count": test_count,
            }
        )
    return source_labels


def choose_window_offsets(capture, window_samples, window_count, rng):
    available_samples = capture["file_size_bytes"] // 2
    if available_samples < window_samples:
        return []
    possible_starts = available_samples - window_samples + 1
    count = min(window_count, possible_starts)
    if count == possible_starts:
        return list(range(count))

    edges = np.linspace(0, possible_starts, count + 1, dtype=np.int64)
    offsets = []
    for start, end in zip(edges[:-1], edges[1:]):
        upper = max(start + 1, end)
        offsets.append(int(rng.integers(start, min(upper, possible_starts))))
    return sorted(set(offsets))


def read_iq_window(handle, start_sample, window_samples):
    handle.seek(start_sample * 2)
    raw_bytes = handle.read(window_samples * 2)
    if len(raw_bytes) != window_samples * 2:
        return None
    interleaved = np.frombuffer(raw_bytes, dtype=np.int8).astype(np.float32)
    return (
        interleaved[0::2] / 128.0
        + 1j * interleaved[1::2] / 128.0
    ).astype(np.complex64)


def augment_iq(
    samples,
    sample_rate,
    rng,
    max_frequency_offset_fraction,
    noise_snr_db,
    max_time_shift_fraction,
    max_fading_tap,
    max_delay_fraction,
):
    augmented = samples.copy()
    sample_count = augmented.size

    max_shift = int(sample_count * max_time_shift_fraction)
    if max_shift:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        augmented = np.roll(augmented, shift)

    frequency_offset = rng.uniform(
        -max_frequency_offset_fraction,
        max_frequency_offset_fraction,
    ) * sample_rate
    phase_offset = rng.uniform(-np.pi, np.pi)
    phase = phase_offset + (
        2.0 * np.pi * frequency_offset / sample_rate
    ) * np.arange(sample_count, dtype=np.float64)
    augmented *= np.exp(1j * phase).astype(np.complex64)

    if max_fading_tap > 0 and sample_count > 1:
        max_delay = min(
            sample_count - 1,
            max(1, int(sample_count * max_delay_fraction)),
        )
        delay = int(rng.integers(1, max_delay + 1))
        tap_amplitude = rng.uniform(0.0, max_fading_tap)
        tap_phase = rng.uniform(-np.pi, np.pi)
        delayed = np.zeros_like(augmented)
        delayed[delay:] = augmented[:-delay]
        augmented = (
            augmented
            + tap_amplitude * np.exp(1j * tap_phase) * delayed
        ) / math.sqrt(1.0 + tap_amplitude**2)

    signal_power = float(np.mean(np.abs(augmented) ** 2))
    if signal_power > 0:
        snr_db = rng.uniform(noise_snr_db[0], noise_snr_db[1])
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = (
            rng.normal(0.0, math.sqrt(noise_power / 2.0), sample_count)
            + 1j * rng.normal(0.0, math.sqrt(noise_power / 2.0), sample_count)
        )
        augmented += noise.astype(np.complex64)
    return augmented.astype(np.complex64)


def spectrogram_for_window(samples, fft_size, hop_size, normalization):
    window = np.hanning(fft_size).astype(np.float32)
    window_energy = float(np.sum(window**2))
    frames = np.lib.stride_tricks.sliding_window_view(samples, fft_size)[
        ::hop_size
    ]
    transformed = np.fft.fftshift(
        np.fft.fft(frames * window, axis=1),
        axes=1,
    )
    power = np.abs(transformed) ** 2 / (
        window_energy * fft_size
    )
    log_power_db = (
        10.0 * np.log10(np.maximum(power, 1e-12))
    ).astype(np.float32)
    mean_db = float(log_power_db.mean(dtype=np.float64))
    std_db = float(log_power_db.std(dtype=np.float64))
    if normalization == "per-sample":
        if std_db > 1e-8:
            output = np.clip((log_power_db - mean_db) / std_db, -8.0, 8.0)
        else:
            output = np.zeros_like(log_power_db)
    else:
        output = log_power_db
    return output.astype(np.float16), mean_db, std_db


def make_example(
    samples,
    capture,
    start_sample,
    augmentation,
    fft_size,
    hop_size,
    normalization,
    include_iq,
):
    spectrogram, mean_db, std_db = spectrogram_for_window(
        samples, fft_size, hop_size, normalization
    )
    example = {
        "spectrogram": spectrogram,
        "source_id": np.int16(capture["source_id"]),
        "center_frequency_hz": np.int64(capture["center_frequency_hz"]),
        "device": capture["device"],
        "capture": capture["relative_path"],
        "split": capture["split"],
        "window_start_sample": np.int64(start_sample),
        "augmentation": augmentation,
        "is_original": np.bool_(augmentation == "original"),
        "spectrogram_mean_db": np.float32(mean_db),
        "spectrogram_std_db": np.float32(std_db),
        "iq_rms": np.float32(np.sqrt(np.mean(np.abs(samples) ** 2))),
    }
    if include_iq:
        channels = np.stack((samples.real, samples.imag), axis=0)
        example["iq"] = channels.astype(np.float16)
    return example


def prepare_capture_examples(
    capture,
    sample_rate,
    window_samples,
    args,
    rng,
    feature_executor,
):
    offsets = choose_window_offsets(
        capture,
        window_samples,
        args.windows_per_capture,
        rng,
    )
    if not offsets:
        return [], [
            {
                "file": capture["relative_path"],
                "reason": "capture is shorter than one full IQ window",
            }
        ]

    skipped = []
    expected_samples = None
    try:
        expected_samples = int(capture["expected_complex_samples"])
    except (TypeError, ValueError, OverflowError):
        if capture["expected_complex_samples"] is not None:
            skipped.append(
                {
                    "file": capture["relative_path"],
                    "reason": "metadata expected_complex_samples is not an integer",
                }
            )
    if (
        expected_samples is not None
        and expected_samples != capture["file_size_bytes"] // 2
    ):
        skipped.append(
            {
                "file": capture["relative_path"],
                "reason": (
                    "metadata expected_complex_samples does not match file size"
                ),
            }
        )

    tasks = []
    with capture["path"].open("rb") as handle:
        for start_sample in offsets:
            original = read_iq_window(handle, start_sample, window_samples)
            if original is None:
                skipped.append(
                    {
                        "file": capture["relative_path"],
                        "reason": f"short read at sample {start_sample}",
                    }
                )
                continue
            variants = [("original", original)]
            if capture["split"] == "train":
                for augmentation_index in range(1, args.augmentations + 1):
                    augmented = augment_iq(
                        original,
                        sample_rate,
                        rng,
                        args.max_frequency_offset_fraction,
                        args.noise_snr_db,
                        args.max_time_shift_fraction,
                        args.max_fading_tap,
                        args.max_delay_fraction,
                    )
                    variants.append((f"aug_{augmentation_index:02d}", augmented))

            for augmentation_name, samples in variants:
                tasks.append(
                    (
                        samples,
                        capture,
                        start_sample,
                        augmentation_name,
                        args.fft_size,
                        args.hop_size,
                        args.normalization,
                        not args.omit_iq,
                    )
                )

    futures = [
        feature_executor.submit(make_example, *task)
        for task in tasks
    ]
    return [future.result() for future in futures], skipped


def write_shard(output, split, shard_index, examples):
    if not examples:
        return None
    directory = output / split
    directory.mkdir(parents=True, exist_ok=True)
    shard_path = directory / f"shard_{shard_index:05d}.npz"
    arrays = {}
    for key in examples[0]:
        values = [example[key] for example in examples]
        if isinstance(values[0], str):
            arrays[key] = np.asarray(values, dtype=np.str_)
        else:
            arrays[key] = np.asarray(values)
    with shard_path.open("wb") as handle:
        np.savez(handle, **arrays)
    return {
        "split": split,
        "file": str(shard_path.relative_to(output)),
        "example_count": len(examples),
        "size_bytes": shard_path.stat().st_size,
    }


def validate_args(args):
    if not args.dataset.expanduser().is_dir():
        raise ValueError(f"Dataset directory does not exist: {args.dataset}")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    if args.windows_per_capture < 1:
        raise ValueError("--windows-per-capture must be at least 1.")
    if args.augmentations < 0:
        raise ValueError("--augmentations cannot be negative.")
    if args.shard_size < 1:
        raise ValueError("--shard-size must be at least 1.")
    if args.max_captures is not None and args.max_captures < 1:
        raise ValueError("--max-captures must be at least 1 when provided.")
    if args.fft_size < 2 or args.fft_size & (args.fft_size - 1):
        raise ValueError("--fft-size must be a power of two greater than 1.")
    if args.hop_size < 1 or args.hop_size > args.fft_size:
        raise ValueError("--hop-size must be between 1 and --fft-size.")
    if not math.isfinite(args.window_seconds) or args.window_seconds <= 0:
        raise ValueError("--window-seconds must be a positive finite number.")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    if not 0 < args.test_fraction < 1:
        raise ValueError("--test-fraction must be between 0 and 1.")
    if args.validation_fraction + args.test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1.")
    if len(args.noise_snr_db) != 2 or not all(
        math.isfinite(value) for value in args.noise_snr_db
    ):
        raise ValueError("--noise-snr-db requires two finite values.")
    if args.noise_snr_db[0] <= 0 or args.noise_snr_db[0] > args.noise_snr_db[1]:
        raise ValueError("--noise-snr-db must satisfy 0 < MIN <= MAX.")
    for name, value in (
        ("--max-frequency-offset-fraction", args.max_frequency_offset_fraction),
        ("--max-time-shift-fraction", args.max_time_shift_fraction),
        ("--max-fading-tap", args.max_fading_tap),
        ("--max-delay-fraction", args.max_delay_fraction),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if args.max_frequency_offset_fraction >= 0.5:
        raise ValueError("--max-frequency-offset-fraction must be less than 0.5.")
    if args.max_time_shift_fraction > 0.5:
        raise ValueError("--max-time-shift-fraction must not exceed 0.5.")
    if args.max_fading_tap > 1.0:
        raise ValueError("--max-fading-tap must not exceed 1.")
    if args.max_delay_fraction > 1.0:
        raise ValueError("--max-delay-fraction must not exceed 1.")

    root = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if root == output or root in output.parents:
        raise ValueError("Output directory must not be the dataset or inside it.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            f"Output directory already exists and is not empty: {output}. "
            "Choose a new directory; existing outputs are never overwritten."
        )
    return root, output


def main():
    args = parse_args()
    try:
        root, output = validate_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    captures, skipped, read_errors = discover_captures(root)
    if not captures:
        raise SystemExit(f"No usable IQ captures found under {root}.")
    captures_discovered = len(captures)

    sample_rates = {capture["sample_rate"] for capture in captures}
    if len(sample_rates) != 1:
        raise SystemExit(
            "Captures must share one sample rate for a consistent STFT; "
            f"found {sorted(sample_rates)}."
        )
    sample_rate = next(iter(sample_rates))
    window_samples = int(round(sample_rate * args.window_seconds))
    if window_samples < args.fft_size:
        raise SystemExit(
            f"Window has {window_samples} samples, fewer than FFT size "
            f"{args.fft_size}."
        )
    actual_window_seconds = window_samples / sample_rate

    captures.sort(key=lambda capture: (capture["timestamp"], capture["relative_path"]))
    if args.max_captures is not None:
        captures = captures[: args.max_captures]
    try:
        source_labels = split_by_capture(
            captures,
            args.validation_fraction,
            args.test_fraction,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    examples_by_split = defaultdict(list)
    shard_counts = defaultdict(int)
    shard_manifest = []
    example_counts = defaultdict(int)
    captures_processed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as feature_executor:
        for capture_index, capture in enumerate(captures, start=1):
            if capture["file_size_bytes"] % 2:
                skipped.append(
                    {
                        "file": capture["relative_path"],
                        "reason": (
                            "odd trailing byte; ignored after final complete "
                            "I/Q pair"
                        ),
                    }
                )
            try:
                examples, capture_skipped = prepare_capture_examples(
                    capture,
                    sample_rate,
                    window_samples,
                    args,
                    rng,
                    feature_executor,
                )
            except OSError as exc:
                read_errors.append(
                    {"file": capture["relative_path"], "error": str(exc)}
                )
                print(
                    f"ERROR: {capture['relative_path']}: {exc}",
                    file=sys.stderr,
                )
                continue
            skipped.extend(capture_skipped)
            if not examples:
                continue
            for example in examples:
                split = capture["split"]
                examples_by_split[split].append(example)
                example_counts[split] += 1
                if len(examples_by_split[split]) >= args.shard_size:
                    shard = write_shard(
                        output,
                        split,
                        shard_counts[split],
                        examples_by_split[split],
                    )
                    shard_manifest.append(shard)
                    shard_counts[split] += 1
                    examples_by_split[split] = []

            captures_processed += 1
            if capture_index % 10 == 0 or capture_index == len(captures):
                print(f"Prepared {capture_index}/{len(captures)} captures")

    for split, examples in examples_by_split.items():
        if examples:
            shard = write_shard(
                output,
                split,
                shard_counts[split],
                examples,
            )
            shard_manifest.append(shard)

    manifest = {
        "format_version": 1,
        "input_dataset": str(root),
        "preparation_script": Path(__file__).name,
        "sample_format": IQ_FORMAT,
        "sample_rate": sample_rate,
        "window_samples": window_samples,
        "window_seconds": actual_window_seconds,
        "iq_representation": (
            "two float16 channels (real, imaginary), signed int8 values "
            "scaled by 1/128"
            if not args.omit_iq
            else "omitted; spectrogram only"
        ),
        "spectrogram": {
            "type": "two-sided complex-IQ STFT log-power",
            "fft_size": args.fft_size,
            "hop_size": args.hop_size,
            "frequency_bins": args.fft_size,
            "time_frames": (
                (window_samples - args.fft_size) // args.hop_size + 1
            ),
            "window": "Hann",
            "power_reference": "|STFT|^2 / (window_energy * fft_size)",
            "units_before_normalization": "dB",
            "normalization": args.normalization,
            "per_sample_statistics_retained": [
                "spectrogram_mean_db",
                "spectrogram_std_db",
            ],
        },
        "labels": {
            "target": "source_id",
            "note": (
                "Source combines device and metadata center frequency. "
                "They are confounded in this dataset; these labels do not "
                "represent modulation or anomaly ground truth."
            ),
            "source_map": source_labels,
        },
        "split_policy": (
            "Capture-level chronological split per source: earliest captures "
            "train, next validation fraction validation, latest test fraction "
            "test. Augmentation is applied to training captures only."
        ),
        "normalization_note": (
            "Per-sample mode standardizes each log-power spectrogram to "
            "zero mean/unit standard deviation, clipped to [-8, 8]. The "
            "pre-normalization dB mean/std and IQ RMS are saved per example "
            "so level information is not silently discarded. No validation "
            "or test data is used to fit normalization."
        ),
        "augmentation": {
            "additional_variants_per_training_window": args.augmentations,
            "complex_awgn_snr_db": list(args.noise_snr_db),
            "max_frequency_offset_fraction_of_sample_rate": (
                args.max_frequency_offset_fraction
            ),
            "random_phase_offset_radians": "uniform [-pi, pi]",
            "max_circular_time_shift_fraction": args.max_time_shift_fraction,
            "max_secondary_path_amplitude": args.max_fading_tap,
            "max_secondary_path_delay_fraction": args.max_delay_fraction,
            "application": "training examples only",
            "seed": args.seed,
        },
        "selection": {
            "windows_per_capture": args.windows_per_capture,
            "window_selection": "uniform random start within equal capture-time bins",
            "max_captures": args.max_captures,
        },
        "counts": {
            "captures_discovered": captures_discovered,
            "captures_selected": len(captures),
            "captures_processed": captures_processed,
            "examples_by_split": dict(example_counts),
            "shards_by_split": {
                split: sum(shard["split"] == split for shard in shard_manifest)
                for split in ("train", "validation", "test")
            },
        },
        "shards": shard_manifest,
        "skipped": skipped,
        "read_errors": read_errors,
    }
    with (output / "dataset_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(f"Prepared examples written to {output}")
    for split in ("train", "validation", "test"):
        print(
            f"{split}: {example_counts[split]} examples, "
            f"{sum(shard['split'] == split for shard in shard_manifest)} shards"
        )
    print(
        f"Skipped entries: {len(skipped)}; read errors: {len(read_errors)}"
    )
    if read_errors:
        raise SystemExit(f"Completed with {len(read_errors)} capture read error(s).")


if __name__ == "__main__":
    main()
