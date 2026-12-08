#!/usr/bin/env python3
"""Explore HackRF-style IQ captures and their JSON sidecars.

By default, reads four 1 MiB regions spread across each capture, so the very
large IQ files are never loaded into memory in full.

Example:
    python3 analyze_rf_dataset.py
    python3 analyze_rf_dataset.py /path/to/RF_DATASET --output ./eda --blocks-per-file 8
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing EDA dependency. Install numpy and matplotlib with "
        "`python3 -m pip install numpy matplotlib`."
    ) from exc


IQ_SUFFIXES = {".iq", ".rawiq"}
CSV_FIELDS = [
    "file",
    "device",
    "timestamp_utc",
    "center_frequency_hz",
    "sample_rate",
    "segment_number",
    "file_size_bytes",
    "actual_complex_samples",
    "expected_complex_samples",
    "duration_seconds",
    "metadata_file",
    "metadata_status",
    "sampled_complex_samples",
    "mean_i",
    "mean_q",
    "rms_dbfs",
    "peak_dbfs",
    "crest_factor_db",
    "clipped_sample_fraction",
    "odd_trailing_byte",
    "issues",
]


def parse_args():
    default_root = Path(__file__).resolve().parent.parent / "RF_DATASET"
    parser = argparse.ArgumentParser(description=__doc__)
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
        default=Path(__file__).resolve().parent / "rf_eda_output",
        help="Directory for CSV, JSON, and plot outputs.",
    )
    parser.add_argument(
        "--blocks-per-file",
        type=int,
        default=4,
        help="Number of evenly-spaced IQ regions to sample per file (default: 4).",
    )
    parser.add_argument(
        "--block-mib",
        type=float,
        default=1.0,
        help="Size of each sampled region in MiB (default: 1).",
    )
    return parser.parse_args()


def metadata_for(iq_path, issues):
    metadata_path = iq_path.with_suffix(".json")
    if not metadata_path.is_file():
        issues.append(f"Missing metadata sidecar: {metadata_path.name}")
        return metadata_path, {}, "missing"

    try:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        issues.append(f"Could not read metadata: {exc}")
        return metadata_path, {}, "invalid"

    if not isinstance(metadata, dict):
        issues.append("Metadata root must be a JSON object.")
        return metadata_path, {}, "invalid"
    return metadata_path, metadata, "ok"


def get_metadata_value(metadata, *keys):
    for key in keys:
        if metadata.get(key) is not None:
            return metadata[key]
    return None


def as_number(value, name, issues, integer=False):
    if value is None:
        return None
    try:
        number = int(value) if integer else float(value)
    except (TypeError, ValueError, OverflowError):
        issues.append(f"Metadata field {name!r} is not numeric.")
        return None
    if not math.isfinite(number):
        issues.append(f"Metadata field {name!r} is not finite.")
        return None
    return number


def sample_iq_file(path, file_size, block_bytes, blocks_per_file, nfft):
    sample_count = 0
    sum_i = 0.0
    sum_q = 0.0
    sum_power = 0.0
    peak_amplitude = 0.0
    clipped = 0
    histogram = np.zeros(256, dtype=np.int64)
    spectra = []
    actual_bytes = file_size - (file_size % 2)
    if actual_bytes == 0:
        return None

    max_offset = max(0, actual_bytes - block_bytes)
    offsets = np.unique(
        np.linspace(
            0,
            max_offset,
            num=min(blocks_per_file, max(1, actual_bytes // block_bytes)),
            dtype=np.int64,
        )
        // 2
        * 2
    )

    window = np.hanning(nfft).astype(np.float32) if nfft else None
    window_power = float(np.sum(window * window)) if window is not None else None
    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(int(offset))
            raw_bytes = handle.read(block_bytes)
            raw = np.frombuffer(raw_bytes, dtype=np.int8)
            raw = raw[: len(raw) - (len(raw) % 2)]
            if raw.size == 0:
                continue

            i = raw[0::2].astype(np.float32)
            q = raw[1::2].astype(np.float32)
            sample_count += i.size
            sum_i += float(np.sum(i, dtype=np.float64))
            sum_q += float(np.sum(q, dtype=np.float64))
            sum_power += float(
                np.sum(i * i + q * q, dtype=np.float64)
            )
            peak_amplitude = max(
                peak_amplitude,
                float(np.max(np.hypot(i, q))),
            )
            clipped += int(np.count_nonzero((raw == -128) | (raw == 127)))
            histogram += np.bincount(raw.astype(np.int16) + 128, minlength=256)

            if window is not None and i.size >= nfft:
                complex_samples = i[: i.size] + 1j * q[: q.size]
                frame_count = complex_samples.size // nfft
                frames = complex_samples[: frame_count * nfft].reshape(
                    frame_count, nfft
                )
                transformed = np.fft.fftshift(
                    np.fft.fft(frames * window, axis=1),
                    axes=1,
                )
                power = np.abs(transformed) ** 2 / (
                    window_power * 2 * (128.0**2)
                )
                spectra.append(np.mean(power, axis=0))

    if sample_count == 0:
        return None

    mean_i = sum_i / sample_count
    mean_q = sum_q / sample_count
    mean_component_power = sum_power / (2 * sample_count * 128.0**2)
    rms_dbfs = 10 * math.log10(mean_component_power) if mean_component_power else None
    peak_dbfs = (
        20 * math.log10(peak_amplitude / (math.sqrt(2) * 128.0))
        if peak_amplitude
        else None
    )
    rms_amplitude = math.sqrt(sum_power / sample_count)
    crest_factor_db = (
        20 * math.log10(peak_amplitude / rms_amplitude)
        if rms_amplitude and peak_amplitude
        else None
    )
    return {
        "sampled_complex_samples": sample_count,
        "mean_i": mean_i / 128.0,
        "mean_q": mean_q / 128.0,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "crest_factor_db": crest_factor_db,
        "clipped_sample_fraction": clipped / (2 * sample_count),
        "histogram": histogram,
        "spectrum": np.mean(spectra, axis=0) if spectra else None,
    }


def capture_row(iq_path, root, block_bytes, blocks_per_file, nfft):
    issues = []
    metadata_path, metadata, metadata_status = metadata_for(iq_path, issues)
    file_size = iq_path.stat().st_size
    if file_size % 2:
        issues.append("IQ file has an odd trailing byte.")

    sample_rate = as_number(
        get_metadata_value(metadata, "sample_rate"),
        "sample_rate",
        issues,
        integer=True,
    )
    expected_samples = as_number(
        get_metadata_value(metadata, "expected_complex_samples"),
        "expected_complex_samples",
        issues,
        integer=True,
    )
    center_frequency = as_number(
        get_metadata_value(metadata, "frequency_hz", "center_frequency_hz"),
        "frequency_hz",
        issues,
        integer=True,
    )
    segment_number = as_number(
        get_metadata_value(metadata, "segment_number"),
        "segment_number",
        issues,
        integer=True,
    )
    timestamp = get_metadata_value(metadata, "timestamp_utc")
    duration = (
        file_size // 2 / sample_rate
        if sample_rate and sample_rate > 0
        else None
    )
    actual_samples = file_size // 2
    if (
        expected_samples is not None
        and expected_samples != actual_samples
    ):
        issues.append(
            f"Expected {expected_samples} complex samples, found {actual_samples}."
        )
    if sample_rate is not None and sample_rate <= 0:
        issues.append("Metadata sample_rate must be positive.")
        duration = None

    stats = sample_iq_file(
        iq_path, file_size, block_bytes, blocks_per_file, nfft
    )
    if stats is None:
        issues.append("No complete IQ samples could be read.")

    row = {
        "file": str(iq_path.relative_to(root)),
        "device": get_metadata_value(metadata, "device") or iq_path.parent.name,
        "timestamp_utc": timestamp,
        "center_frequency_hz": center_frequency,
        "sample_rate": sample_rate,
        "segment_number": segment_number,
        "file_size_bytes": file_size,
        "actual_complex_samples": actual_samples,
        "expected_complex_samples": expected_samples,
        "duration_seconds": duration,
        "metadata_file": (
            str(metadata_path.relative_to(root))
            if metadata_path.is_relative_to(root)
            else str(metadata_path)
        ),
        "metadata_status": metadata_status,
        "odd_trailing_byte": file_size % 2,
        "issues": "; ".join(issues),
    }
    if stats:
        row.update(
            {
                key: value
                for key, value in stats.items()
                if key not in {"histogram", "spectrum"}
            }
        )
    else:
        row.update(
            {
                "sampled_complex_samples": 0,
                "mean_i": None,
                "mean_q": None,
                "rms_dbfs": None,
                "peak_dbfs": None,
                "crest_factor_db": None,
                "clipped_sample_fraction": None,
            }
        )
    return row, metadata, stats


def write_plots(output, rows, histograms, spectra, nfft):
    valid_power = [r for r in rows if r.get("rms_dbfs") is not None]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    if valid_power:
        axes[0].hist([r["rms_dbfs"] for r in valid_power], bins=25)
        axes[0].set_title("Sampled RMS level")
        axes[0].set_xlabel("dBFS")
        axes[1].hist(
            [r["clipped_sample_fraction"] for r in valid_power],
            bins=25,
        )
        axes[1].set_title("Clipped sample fraction")
        axes[1].set_xlabel("Fraction at int8 limits")
        axes[2].scatter(
            [r["mean_i"] for r in valid_power],
            [r["mean_q"] for r in valid_power],
            s=12,
            alpha=0.7,
        )
        axes[2].set_title("I/Q DC offset")
        axes[2].set_xlabel("Mean I (normalized)")
        axes[2].set_ylabel("Mean Q (normalized)")
        axes[3].hist(
            [r["file_size_bytes"] / (1024**3) for r in rows],
            bins=25,
        )
        axes[3].set_title("Capture file sizes")
        axes[3].set_xlabel("GiB")
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "No IQ samples were analyzed", ha="center")
            axis.set_axis_off()

    figure.tight_layout()
    figure.savefig(output / "capture_metrics.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    values = np.arange(-128, 128)
    total = sum(histograms.values(), np.zeros(256, dtype=np.int64))
    if total.sum():
        axis.plot(values, total / total.sum())
    axis.set_title("Sampled I/Q component value distribution")
    axis.set_xlabel("Signed int8 sample value")
    axis.set_ylabel("Fraction of sampled I/Q values")
    figure.tight_layout()
    figure.savefig(output / "sample_distribution.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    for (sample_rate, center_frequency), per_file_spectra in sorted(
        spectra.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        if not per_file_spectra:
            continue
        average_power = np.mean(per_file_spectra, axis=0)
        dbfs = 10 * np.log10(np.maximum(average_power, 1e-15))
        frequency_mhz = (
            np.fft.fftshift(np.fft.fftfreq(nfft, d=1 / sample_rate)) / 1e6
        )
        label = f"{sample_rate / 1e6:g} MS/s"
        if center_frequency is not None:
            label = f"{center_frequency / 1e6:g} MHz, {label}"
        axis.plot(frequency_mhz, dbfs, label=label)
    axis.set_title("Average sampled spectrum by sample rate")
    axis.set_xlabel("Offset from center frequency (MHz)")
    axis.set_ylabel("Average power per FFT bin (dBFS)")
    if spectra:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "average_spectrum.png", dpi=150)
    plt.close(figure)


def main():
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {root}")
    if args.blocks_per_file < 1:
        raise SystemExit("--blocks-per-file must be at least 1.")
    if not math.isfinite(args.block_mib) or args.block_mib <= 0:
        raise SystemExit("--block-mib must be a positive number.")

    block_bytes = max(2, int(args.block_mib * 1024 * 1024))
    block_bytes -= block_bytes % 2
    block_samples = block_bytes // 2
    nfft = min(4096, 1 << (block_samples.bit_length() - 1))
    if nfft < 64:
        nfft = None

    iq_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IQ_SUFFIXES
    )
    json_paths = {
        path.resolve()
        for path in root.rglob("*.json")
        if path.is_file()
    }
    paired_json = {path.with_suffix(".json").resolve() for path in iq_paths}
    orphan_metadata = sorted(json_paths - paired_json)

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    histograms = {}
    spectra = defaultdict(list)
    errors = []
    for index, iq_path in enumerate(iq_paths, start=1):
        try:
            row, metadata, stats = capture_row(
                iq_path, root, block_bytes, args.blocks_per_file, nfft
            )
        except OSError as exc:
            errors.append(f"{iq_path}: {exc}")
            print(f"ERROR: {iq_path}: {exc}", file=sys.stderr)
            continue
        rows.append(row)
        if stats:
            histograms[str(iq_path)] = stats["histogram"]
            if stats["spectrum"] is not None:
                sample_rate = as_number(
                    get_metadata_value(metadata, "sample_rate"),
                    "sample_rate",
                    [],
                    integer=True,
                )
                if sample_rate and sample_rate > 0:
                    center_frequency = as_number(
                        get_metadata_value(
                            metadata, "frequency_hz", "center_frequency_hz"
                        ),
                        "frequency_hz",
                        [],
                        integer=True,
                    )
                    spectra[(sample_rate, center_frequency)].append(
                        stats["spectrum"]
                    )
        if row["issues"]:
            print(f"WARNING: {row['file']}: {row['issues']}", file=sys.stderr)
        if index % 20 == 0 or index == len(iq_paths):
            print(f"Analyzed {index}/{len(iq_paths)} IQ files")

    with (output / "capture_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    all_issues = [
        {"file": row["file"], "issues": row["issues"]}
        for row in rows
        if row["issues"]
    ]
    summary = {
        "dataset": str(root),
        "iq_file_count": len(iq_paths),
        "analyzed_iq_file_count": len(rows),
        "metadata_file_count": len(json_paths),
        "missing_metadata_count": sum(
            row["metadata_status"] == "missing" for row in rows
        ),
        "invalid_metadata_count": sum(
            row["metadata_status"] == "invalid" for row in rows
        ),
        "orphan_metadata_files": [
            str(path.relative_to(root)) for path in orphan_metadata
        ],
        "total_iq_bytes": sum(row["file_size_bytes"] for row in rows),
        "sample_blocks_per_file": args.blocks_per_file,
        "sample_block_bytes": block_bytes,
        "fft_size": nfft,
        "issue_count": len(all_issues) + len(errors),
        "issues": all_issues,
        "read_errors": errors,
    }
    with (output / "dataset_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    write_plots(output, rows, histograms, spectra, nfft or 64)
    print(f"EDA outputs written to {output}")
    if orphan_metadata:
        print(f"Unpaired JSON metadata files: {len(orphan_metadata)}")
    if errors:
        raise SystemExit(f"Completed with {len(errors)} IQ read error(s).")


if __name__ == "__main__":
    main()
