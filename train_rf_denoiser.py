#!/usr/bin/env python3
"""Train or apply a supervised IQ denoiser from prepared RF shards.

Training uses only original training IQ windows as clean targets, then
generates aligned complex AWGN inputs on the fly. Prepared phase/frequency/
time-shift/fading augmentations are intentionally not treated as paired
denoising targets because they are not aligned to the original waveform.

Example:
    python3 train_rf_denoiser.py --dataset ../RF_DATASET_PREP
    python3 train_rf_denoiser.py --denoise-input noisy.iq \
        --denoise-output enhanced.iq --checkpoint ./rf_denoiser_output/best_model.pt
"""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install NumPy with "
        "`python3 -m pip install numpy`."
    ) from exc


DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "RF_DATASET_PREP"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "rf_denoiser_output"
MODEL_CONFIG = {
    "input_channels": 2,
    "hidden_channels": 48,
    "dilations": [1, 2, 4, 8, 16],
    "kernel_size": 5,
    "stem_kernel_size": 9,
    "architecture": "dilated residual 1D convolutional IQ denoiser",
    "output": "input minus estimated complex additive noise",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\nExample:")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 train_rf_denoiser.py --dataset ../RF_DATASET_PREP\n"
            "  python3 train_rf_denoiser.py --denoise-input noisy.iq "
            "--denoise-output enhanced.iq "
            "--checkpoint ./rf_denoiser_output/best_model.pt"
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Prepared-data directory (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New directory for trained model and evaluation.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "xpu"),
        default="auto",
        help=(
            "Compute device; auto requires an accelerator and prefers all "
            "visible Intel XPU GPUs, then all CUDA GPUs."
        ),
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Global batch size split across accelerators (default: 64 for "
            "2+ accelerators, 32 otherwise)."
        ),
    )
    parser.add_argument("--crop-samples", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument(
        "--noise-snr-db",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(5.0, 30.0),
        help="Synthetic complex-AWGN training SNR range in dB (default: 5 30).",
    )
    parser.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Optional cap on clean training windows for a trial run.",
    )
    parser.add_argument(
        "--max-validation-examples",
        type=int,
        default=None,
        help="Optional cap on validation windows for a trial run.",
    )
    parser.add_argument(
        "--max-test-examples",
        type=int,
        default=None,
        help="Optional cap on final test windows for a trial run.",
    )
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Trained checkpoint path for inference mode.",
    )
    parser.add_argument(
        "--denoise-input",
        type=Path,
        default=None,
        help="Raw signed-int8 interleaved IQ input; switches to inference mode.",
    )
    parser.add_argument(
        "--denoise-output",
        type=Path,
        default=None,
        help="New raw IQ output path required with --denoise-input.",
    )
    parser.add_argument(
        "--inference-chunk-samples",
        type=int,
        default=4096,
        help="Samples per inference chunk (default: 4096).",
    )
    parser.add_argument(
        "--inference-context",
        type=int,
        default=256,
        help="Reflection-padded context samples around each inference chunk.",
    )
    return parser.parse_args()


def import_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed in this Python environment. For this "
            "machine's Intel GPUs, use the XPU environment, for example:\n"
            "  /home/field/.venvs/rf-xpu/bin/python "
            "train_rf_denoiser.py --device xpu"
        ) from exc
    return torch, nn


def choose_devices(torch, requested):
    if requested == "cpu":
        return [torch.device("cpu")]

    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    cuda_available = torch.cuda.is_available()
    if requested == "xpu" or (requested == "auto" and xpu_available):
        if not xpu_available:
            raise SystemExit(
                "XPU requested, but this Python environment cannot access "
                "an Intel GPU. Use the XPU-enabled PyTorch environment."
            )
        return [
            torch.device(f"xpu:{index}")
            for index in range(torch.xpu.device_count())
        ]
    if requested == "cuda" or (requested == "auto" and cuda_available):
        if not cuda_available:
            raise SystemExit(
                "CUDA requested, but this Python environment cannot access "
                "a CUDA GPU."
            )
        return [
            torch.device(f"cuda:{index}")
            for index in range(torch.cuda.device_count())
        ]
    raise SystemExit(
        "No supported GPU is available to PyTorch. Training will not silently "
        "fall back to CPU; install a GPU-enabled PyTorch build or explicitly "
        "pass --device cpu."
    )


def synchronize_devices(torch, devices):
    for device in devices:
        try:
            if device.type == "xpu":
                torch.xpu.synchronize(device)
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
        except (AttributeError, RuntimeError):
            pass


def build_model(torch, nn, config=MODEL_CONFIG):
    channels = int(config["hidden_channels"])

    class ResidualBlock(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            padding = dilation * (int(config["kernel_size"]) - 1) // 2
            self.layers = nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=int(config["kernel_size"]),
                    padding=padding,
                    dilation=dilation,
                ),
                nn.GroupNorm(8, channels),
                nn.SiLU(),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=int(config["kernel_size"]),
                    padding=padding,
                    dilation=dilation,
                ),
                nn.GroupNorm(8, channels),
            )
            self.activation = nn.SiLU()

        def forward(self, values):
            return self.activation(values + self.layers(values))

    class IQDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(
                    int(config["input_channels"]),
                    channels,
                    kernel_size=int(config["stem_kernel_size"]),
                    padding=int(config["stem_kernel_size"]) // 2,
                ),
                nn.SiLU(),
            )
            self.blocks = nn.Sequential(
                *(ResidualBlock(int(rate)) for rate in config["dilations"])
            )
            self.noise_head = nn.Conv1d(channels, 2, kernel_size=1)
            nn.init.zeros_(self.noise_head.weight)
            nn.init.zeros_(self.noise_head.bias)

        def forward(self, noisy_iq):
            estimated_noise = self.noise_head(
                self.blocks(self.stem(noisy_iq))
            )
            return noisy_iq - estimated_noise

    return IQDenoiser()


def load_original_windows(
    root,
    split,
    max_examples=None,
):
    split_dir = root / split
    shard_paths = sorted(split_dir.glob("shard_*.npz"))
    if not shard_paths:
        raise ValueError(f"No prepared shards found for split {split!r}.")

    iq_parts = []
    capture_parts = []
    loaded_count = 0
    for shard_path in shard_paths:
        try:
            with np.load(shard_path, allow_pickle=False) as shard:
                if "iq" not in shard.files:
                    raise ValueError(
                        "missing IQ array; rebuild prepared shards without "
                        "--omit-iq"
                    )
                required = {"is_original", "capture", "split"}
                missing = required - set(shard.files)
                if missing:
                    raise ValueError(f"missing arrays: {sorted(missing)}")
                stored_splits = shard["split"].astype(str)
                if np.any(stored_splits != split):
                    raise ValueError(
                        f"stored split values do not match {split!r}"
                    )
                original_mask = shard["is_original"].astype(bool)
                selected = np.flatnonzero(original_mask)
                if max_examples is not None:
                    selected = selected[: max(0, max_examples - loaded_count)]
                if not selected.size:
                    continue
                iq = shard["iq"][selected]
                if iq.ndim != 3 or iq.shape[1] != 2:
                    raise ValueError(
                        f"expected IQ shape [examples, 2, samples], got {iq.shape}"
                    )
                if not np.isfinite(iq).all():
                    raise ValueError("IQ contains NaN or infinite values.")
                iq_parts.append(iq.astype(np.float32))
                capture_parts.extend(shard["capture"][selected].astype(str))
                loaded_count += len(selected)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid shard {shard_path}: {exc}") from exc
        if max_examples is not None and loaded_count >= max_examples:
            break
        print(f"Loaded {loaded_count} original {split} windows", flush=True)

    if not iq_parts:
        raise ValueError(f"No original IQ examples were found for {split!r}.")
    windows = np.concatenate(iq_parts, axis=0)
    return windows, capture_parts


def crop_windows(windows, indices, crop_samples, rng):
    if crop_samples > windows.shape[2]:
        raise ValueError(
            f"Crop length {crop_samples} exceeds prepared IQ window "
            f"length {windows.shape[2]}."
        )
    max_start = windows.shape[2] - crop_samples
    starts = rng.integers(0, max_start + 1, size=len(indices))
    crops = np.stack(
        [
            windows[index, :, start : start + crop_samples]
            for index, start in zip(indices, starts)
        ],
        axis=0,
    )
    return np.ascontiguousarray(crops, dtype=np.float32)


def add_complex_awgn(clean, snr_range, rng):
    signal_power = np.mean(clean**2, axis=2, dtype=np.float64).sum(axis=1)
    signal_power = np.maximum(signal_power, 1e-12)
    snr_db = rng.uniform(snr_range[0], snr_range[1], size=len(clean))
    noise_power = signal_power / np.power(10.0, snr_db / 10.0)
    channel_std = np.sqrt(noise_power / 2.0).astype(np.float32)
    noise = rng.normal(size=clean.shape).astype(np.float32)
    noise *= channel_std[:, None, None]
    return clean + noise, noise


def evaluate_model(
    torch,
    model,
    windows,
    crop_samples,
    batch_size,
    snr_range,
    seed,
    device,
):
    rng = np.random.default_rng(seed)
    model.eval()
    signal_power_sum = 0.0
    noise_power_sum = 0.0
    residual_power_sum = 0.0
    sample_count = 0
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            indices = np.arange(start, min(start + batch_size, len(windows)))
            clean_np = crop_windows(windows, indices, crop_samples, rng)
            noisy_np, _ = add_complex_awgn(clean_np, snr_range, rng)
            clean = torch.from_numpy(clean_np).to(device)
            noisy = torch.from_numpy(noisy_np).to(device)
            enhanced = model(noisy)
            signal_power_sum += float(torch.sum(clean**2).item())
            noise_power_sum += float(torch.sum((noisy - clean) ** 2).item())
            residual_power_sum += float(
                torch.sum((enhanced - clean) ** 2).item()
            )
            sample_count += clean.numel()
    if sample_count == 0:
        raise ValueError("Cannot evaluate on an empty split.")
    signal_power = signal_power_sum / sample_count
    input_error_power = noise_power_sum / sample_count
    output_error_power = residual_power_sum / sample_count
    input_snr = 10.0 * math.log10(
        max(signal_power, 1e-20) / max(input_error_power, 1e-20)
    )
    output_snr = 10.0 * math.log10(
        max(signal_power, 1e-20) / max(output_error_power, 1e-20)
    )
    return {
        "windows": len(windows),
        "input_snr_db": input_snr,
        "enhanced_snr_db": output_snr,
        "snr_improvement_db": output_snr - input_snr,
        "input_mse": input_error_power,
        "enhanced_mse": output_error_power,
    }


def evaluate_fixed_snr_bins(
    torch,
    model,
    windows,
    crop_samples,
    batch_size,
    seed,
    device,
):
    rng = np.random.default_rng(seed)
    model.eval()
    snr_bins = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
    results = {}
    with torch.inference_mode():
        for snr_db in snr_bins:
            signal_power_sum = 0.0
            noise_power_sum = 0.0
            residual_power_sum = 0.0
            sample_count = 0
            for start in range(0, len(windows), batch_size):
                indices = np.arange(start, min(start + batch_size, len(windows)))
                clean_np = crop_windows(windows, indices, crop_samples, rng)
                signal_power = np.maximum(
                    np.mean(clean_np**2, axis=2, dtype=np.float64).sum(axis=1),
                    1e-12,
                )
                noise_power = signal_power / np.power(10.0, snr_db / 10.0)
                channel_std = np.sqrt(noise_power / 2.0).astype(np.float32)
                noise_np = rng.normal(size=clean_np.shape).astype(np.float32)
                noise_np *= channel_std[:, None, None]
                noisy_np = clean_np + noise_np
                clean = torch.from_numpy(clean_np).to(device)
                noisy = torch.from_numpy(noisy_np).to(device)
                enhanced = model(noisy)
                signal_power_sum += float(torch.sum(clean**2).item())
                noise_power_sum += float(torch.sum((noisy - clean) ** 2).item())
                residual_power_sum += float(
                    torch.sum((enhanced - clean) ** 2).item()
                )
                sample_count += clean.numel()
            input_mse = noise_power_sum / sample_count
            enhanced_mse = residual_power_sum / sample_count
            average_signal_power = signal_power_sum / sample_count
            input_snr = 10.0 * math.log10(
                max(average_signal_power, 1e-20) /
                max(input_mse, 1e-20)
            )
            enhanced_snr = 10.0 * math.log10(
                max(average_signal_power, 1e-20) /
                max(enhanced_mse, 1e-20)
            )
            results[f"{int(snr_db)}db"] = {
                "target_snr_db": float(snr_db),
                "actual_input_snr_db": input_snr,
                "enhanced_snr_db": enhanced_snr,
                "snr_improvement_db": enhanced_snr - input_snr,
                "input_mse": input_mse,
                "enhanced_mse": enhanced_mse,
                "mse_reduction_fraction": (
                    (input_mse - enhanced_mse) / input_mse
                    if input_mse > 0
                    else 0.0
                ),
            }
    return results


def optimizer_step_multi_device(
    torch,
    nn,
    models,
    optimizers,
    noisy_np,
    clean_np,
):
    partitions = np.array_split(
        np.arange(len(clean_np)),
        len(models),
    )
    active = [
        (model, optimizer, indices)
        for model, optimizer, indices in zip(models, optimizers, partitions)
        if indices.size
    ]
    weighted_loss = 0.0
    for model, optimizer, indices in active:
        optimizer.zero_grad(set_to_none=True)
        noisy = torch.from_numpy(
            np.ascontiguousarray(noisy_np[indices])
        ).to(next(model.parameters()).device)
        clean = torch.from_numpy(
            np.ascontiguousarray(clean_np[indices])
        ).to(next(model.parameters()).device)
        enhanced = model(noisy)
        loss = nn.functional.mse_loss(enhanced, clean)
        loss.backward()
        weighted_loss += float(loss.detach().item()) * len(indices)

    primary_model = active[0][0]
    primary_parameters = list(primary_model.parameters())
    gradients = []
    total_examples = len(clean_np)
    for parameter_index, primary_parameter in enumerate(primary_parameters):
        combined = torch.zeros_like(primary_parameter)
        for model, _, indices in active:
            parameter = list(model.parameters())[parameter_index]
            weight = len(indices) / total_examples
            combined.add_(parameter.grad.to(primary_parameter.device), alpha=weight)
        gradients.append(combined)

    for model, optimizer, _ in active:
        parameters = list(model.parameters())
        optimizer.zero_grad(set_to_none=True)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad = gradient.to(parameter.device)
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()

    primary_device = next(primary_model.parameters()).device
    primary_state = {
        key: value.detach().to(primary_device)
        for key, value in primary_model.state_dict().items()
    }
    for model, _, _ in active[1:]:
        model_state = model.state_dict()
        for key, value in model_state.items():
            value.copy_(primary_state[key].to(value.device))

    return weighted_loss / total_examples, primary_model


def save_training_results(
    output,
    model,
    torch,
    model_config,
    report,
    history,
):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_config,
            "sample_rate_hz": report["sample_rate_hz"],
            "sample_format": "two-channel float IQ scaled from signed int8 by 1/128",
            "training_target": "clean original training-window IQ",
            "noise_model": "synthetic independent complex AWGN",
        },
        checkpoint_path,
    )
    report["checkpoint"] = str(checkpoint_path)
    with (output / "training_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    with (output / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = sorted({key for row in history for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def train(args, torch, nn, devices):
    root = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Prepared dataset does not exist: {root}")
    if root == output or root in output.parents:
        raise SystemExit("Model output must not be inside the prepared dataset.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(
            f"Output directory is not empty: {output}. Choose a new directory."
        )
    if args.epochs < 1 or args.crop_samples < 1:
        raise SystemExit("--epochs and --crop-samples must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    effective_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (64 if len(devices) >= 2 else 32)
    )
    for name, value in (
        ("--max-train-examples", args.max_train_examples),
        ("--max-validation-examples", args.max_validation_examples),
        ("--max-test-examples", args.max_test_examples),
    ):
        if value is not None and value < 1:
            raise SystemExit(f"{name} must be positive when provided.")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        raise SystemExit("--learning-rate must be a positive finite number.")
    if (
        len(args.noise_snr_db) != 2
        or not all(math.isfinite(value) for value in args.noise_snr_db)
        or args.noise_snr_db[0] <= 0
        or args.noise_snr_db[0] > args.noise_snr_db[1]
    ):
        raise SystemExit("--noise-snr-db must satisfy 0 < MIN <= MAX.")

    manifest_path = root / "dataset_manifest.json"
    try:
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read prepared dataset manifest: {exc}") from exc
    iq_description = manifest.get("iq_representation", "")
    if not isinstance(iq_description, str):
        raise SystemExit(
            "Prepared manifest has no valid IQ representation description."
        )
    if "omitted" in iq_description.lower():
        raise SystemExit(
            "Prepared manifest says IQ channels were omitted; regenerate the "
            "prepared dataset without --omit-iq."
        )
    sample_rate = int(manifest["sample_rate"])

    print("Loading original training windows from prepared shards.", flush=True)
    train_windows, train_captures = load_original_windows(
        root, "train", args.max_train_examples
    )
    print("Loading original validation windows.", flush=True)
    validation_windows, validation_captures = load_original_windows(
        root, "validation", args.max_validation_examples
    )
    print("Loading original test windows.", flush=True)
    test_windows, test_captures = load_original_windows(
        root, "test", args.max_test_examples
    )
    window_lengths = {
        train_windows.shape[2],
        validation_windows.shape[2],
        test_windows.shape[2],
    }
    if len(window_lengths) != 1:
        raise SystemExit("Prepared train/validation/test IQ window shapes differ.")
    if args.crop_samples > next(iter(window_lengths)):
        raise SystemExit("--crop-samples exceeds the prepared IQ window length.")
    split_captures = {
        "train": set(train_captures),
        "validation": set(validation_captures),
        "test": set(test_captures),
    }
    leakage = (
        (split_captures["train"] & split_captures["validation"])
        | (split_captures["train"] & split_captures["test"])
        | (split_captures["validation"] & split_captures["test"])
    )
    if leakage:
        raise SystemExit(
            f"Capture leakage across prepared splits detected: {sorted(leakage)[:5]}"
        )

    if devices[0].type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    models = [build_model(torch, nn).to(devices[0])]
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in models[0].state_dict().items()
    }
    for device in devices[1:]:
        replica = build_model(torch, nn)
        replica.load_state_dict(initial_state)
        models.append(replica.to(device))
    optimizers = [
        torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=1e-5,
        )
        for model in models
    ]
    parameter_count = sum(
        parameter.numel() for parameter in models[0].parameters()
    )
    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in models[0].parameters()
        if parameter.requires_grad
    )
    hardware_details = []
    for device in devices:
        detail = {"device": str(device), "type": device.type}
        try:
            if device.type == "xpu":
                detail["name"] = torch.xpu.get_device_name(device.index)
            elif device.type == "cuda":
                detail["name"] = torch.cuda.get_device_name(device.index)
            else:
                detail["name"] = "CPU"
        except (AttributeError, RuntimeError):
            detail["name"] = "Unknown"
        detail["batch_shard"] = (
            effective_batch_size // len(devices)
            if effective_batch_size % len(devices) == 0
            else effective_batch_size // len(devices)
        )
        hardware_details.append(detail)
    print(
        "Hardware summary:",
        flush=True,
    )
    for detail in hardware_details:
        print(
            f"  {detail['device']}: {detail['name']}; "
            f"batch shard={detail['batch_shard']}",
            flush=True,
        )
    print(
        f"Model: {parameter_count:,} parameters "
        f"({trainable_parameter_count:,} trainable); "
        f"effective global batch={effective_batch_size}",
        flush=True,
    )
    rng = np.random.default_rng(args.seed)
    history = []
    best_validation_snr = -math.inf
    best_epoch = None
    best_state = None
    started = time.monotonic()

    print(
        f"Training {len(train_windows)} clean windows across "
        f"{len(devices)} device(s): {', '.join(map(str, devices))}; "
        f"epochs={args.epochs}, global batch={effective_batch_size}, "
        f"crop={args.crop_samples} samples.",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.monotonic()
        for model in models:
            model.train()
        permutation = rng.permutation(len(train_windows))
        loss_sum = 0.0
        examples_seen = 0
        batch_count = math.ceil(len(permutation) / effective_batch_size)
        for batch_number, start in enumerate(
            range(0, len(permutation), effective_batch_size),
            start=1,
        ):
            indices = permutation[start : start + effective_batch_size]
            batch_started = time.monotonic()
            clean_np = crop_windows(
                train_windows,
                indices,
                args.crop_samples,
                rng,
            )
            noisy_np, _ = add_complex_awgn(
                clean_np,
                args.noise_snr_db,
                rng,
            )
            batch_loss, _ = optimizer_step_multi_device(
                torch,
                nn,
                models,
                optimizers,
                noisy_np,
                clean_np,
            )
            synchronize_devices(torch, devices)
            loss_sum += batch_loss * len(indices)
            examples_seen += len(indices)
            batch_seconds = time.monotonic() - batch_started
            if batch_number == 1 or batch_number % 10 == 0 or batch_number == batch_count:
                throughput = len(indices) / max(batch_seconds, 1e-9)
                print(
                    f"  Epoch {epoch:02d} batch {batch_number:02d}/{batch_count}: "
                    f"{len(indices)} examples, "
                    f"batch MSE={batch_loss:.6g}, "
                    f"{throughput:.1f} examples/s",
                    flush=True,
                )

        synchronize_devices(torch, devices)
        validation = evaluate_model(
            torch,
            models[0],
            validation_windows,
            args.crop_samples,
            effective_batch_size,
            args.noise_snr_db,
            args.seed + 10_000,
            devices[0],
        )
        row = {
            "epoch": epoch,
            "train_mse": loss_sum / max(examples_seen, 1),
            "validation_input_snr_db": validation["input_snr_db"],
            "validation_enhanced_snr_db": validation["enhanced_snr_db"],
            "validation_snr_improvement_db": validation["snr_improvement_db"],
            "validation_mse": validation["enhanced_mse"],
        }
        history.append(row)
        epoch_seconds = time.monotonic() - epoch_started
        epoch_throughput = examples_seen / max(epoch_seconds, 1e-9)
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train MSE={row['train_mse']:.6g}, "
            f"validation input SNR={row['validation_input_snr_db']:.3f} dB, "
            f"enhanced SNR={row['validation_enhanced_snr_db']:.3f} dB, "
            f"SNR gain={row['validation_snr_improvement_db']:.3f} dB, "
            f"validation MSE={row['validation_mse']:.6g}, "
            f"{epoch_seconds:.2f} s, {epoch_throughput:.1f} examples/s",
            flush=True,
        )
        if validation["enhanced_snr_db"] > best_validation_snr:
            best_validation_snr = validation["enhanced_snr_db"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in models[0].state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    models[0].load_state_dict(best_state)
    models[0].to(devices[0])
    synchronize_devices(torch, devices)
    test_metrics = evaluate_model(
        torch,
        models[0],
        test_windows,
        args.crop_samples,
        effective_batch_size,
        args.noise_snr_db,
        args.seed + 20_000,
        devices[0],
    )
    test_snr_bins = evaluate_fixed_snr_bins(
        torch,
        models[0],
        test_windows,
        args.crop_samples,
        effective_batch_size,
        args.seed + 30_000,
        devices[0],
    )
    report = {
        "task": "supervised complex-IQ denoising with synthetic additive noise",
        "dataset": str(root),
        "sample_rate_hz": sample_rate,
        "model": MODEL_CONFIG,
        "devices": [str(device) for device in devices],
        "device_count": len(devices),
        "hardware": hardware_details,
        "parallel_strategy": (
            "synchronous gradient averaging across per-device model replicas"
            if len(devices) > 1
            else "single-device training"
        ),
        "global_batch_size": effective_batch_size,
        "per_device_batch_shards": [
            len(indices)
            for indices in np.array_split(
                np.arange(effective_batch_size),
                len(devices),
            )
        ],
        "model_parameters": parameter_count,
        "trainable_parameters": trainable_parameter_count,
        "available_cuda_devices": (
            torch.cuda.device_count() if torch.cuda.is_available() else 0
        ),
        "available_xpu_devices": (
            torch.xpu.device_count()
            if hasattr(torch, "xpu") and torch.xpu.is_available()
            else 0
        ),
        "training_examples": len(train_windows),
        "validation_examples": len(validation_windows),
        "test_examples": len(test_windows),
        "train_capture_count": len(split_captures["train"]),
        "validation_capture_count": len(split_captures["validation"]),
        "test_capture_count": len(split_captures["test"]),
        "crop_samples": args.crop_samples,
        "noise_snr_db": list(args.noise_snr_db),
        "normalization": (
            "IQ signed-int8 values scaled by 1/128; no per-window gain "
            "normalization, preserving physical relative amplitude."
        ),
        "target_caveat": (
            "The original captures are treated as clean references, but they "
            "may contain real-world receiver noise. The reported SNR gains "
            "measure synthetic AWGN removal, not verified field-noise "
            "suppression or signal fidelity under known ground truth."
        ),
        "selection_metric": "best validation enhanced SNR",
        "best_validation_epoch": best_epoch,
        "best_validation_enhanced_snr_db": best_validation_snr,
        "test_metrics": {
            **test_metrics,
            "identity_baseline_mse": test_metrics["input_mse"],
            "mse_reduction_fraction": (
                (
                    test_metrics["input_mse"]
                    - test_metrics["enhanced_mse"]
                )
                / test_metrics["input_mse"]
                if test_metrics["input_mse"] > 0
                else 0.0
            ),
        },
        "test_snr_bins": test_snr_bins,
        "elapsed_seconds": time.monotonic() - started,
    }
    save_training_results(
        output,
        models[0],
        torch,
        MODEL_CONFIG,
        report,
        history,
    )
    print(f"Best checkpoint and reports written to {output}")
    print(
        f"Held-out synthetic test SNR improvement: "
        f"{test_metrics['snr_improvement_db']:.3f} dB"
    )
    print(
        f"Test MSE: input={test_metrics['input_mse']:.6g}, "
        f"enhanced={test_metrics['enhanced_mse']:.6g}",
        flush=True,
    )
    print("Test SNR-bin results:", flush=True)
    for metrics in test_snr_bins.values():
        print(
            f"  {metrics['target_snr_db']:4.0f} dB target: "
            f"input={metrics['actual_input_snr_db']:.3f} dB, "
            f"enhanced={metrics['enhanced_snr_db']:.3f} dB, "
            f"gain={metrics['snr_improvement_db']:+.3f} dB, "
            f"MSE reduction={100.0 * metrics['mse_reduction_fraction']:.2f}%",
            flush=True,
        )


def denoise_raw_file(args, torch, nn, device):
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required with --denoise-input.")
    if args.denoise_output is None:
        raise SystemExit("--denoise-output is required with --denoise-input.")
    source = args.denoise_input.expanduser().resolve()
    destination = args.denoise_output.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"IQ input does not exist: {source}")
    if source == destination:
        raise SystemExit("Input and output IQ files must be different.")
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {destination}")
    sidecar_path = destination.with_suffix(".json")
    if sidecar_path.exists():
        raise SystemExit(f"Refusing to overwrite existing sidecar: {sidecar_path}")
    if args.inference_chunk_samples < 1 or args.inference_context < 0:
        raise SystemExit(
            "--inference-chunk-samples must be positive and "
            "--inference-context non-negative."
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Cannot load checkpoint {checkpoint_path}: {exc}") from exc
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise SystemExit("Checkpoint does not contain a valid model_config.")
    minimum_context = int(model_config["stem_kernel_size"]) // 2 + sum(
        (int(model_config["kernel_size"]) - 1) * int(dilation)
        for dilation in model_config["dilations"]
    )
    if args.inference_context < minimum_context:
        raise SystemExit(
            f"--inference-context must be at least {minimum_context} samples "
            "for this model's receptive field."
        )
    model = build_model(torch, nn, model_config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    file_size = source.stat().st_size
    if file_size % 2:
        raise SystemExit("IQ input has an odd byte count; expected complete I/Q pairs.")
    sample_count = file_size // 2
    context = args.inference_context
    chunk_samples = args.inference_chunk_samples

    def decode_iq(raw_bytes):
        values = np.frombuffer(raw_bytes, dtype=np.int8).astype(np.float32)
        return np.stack(
            (values[0::2] / 128.0, values[1::2] / 128.0),
            axis=0,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        with torch.inference_mode():
            for start in range(0, sample_count, chunk_samples):
                valid_samples = min(chunk_samples, sample_count - start)
                wanted_start = start - context
                wanted_end = start + chunk_samples + context
                actual_start = max(0, wanted_start)
                actual_end = min(sample_count, wanted_end)
                input_handle.seek(actual_start * 2)
                raw = input_handle.read((actual_end - actual_start) * 2)
                iq = decode_iq(raw)
                left_pad = actual_start - wanted_start
                desired_length = chunk_samples + 2 * context
                right_pad = desired_length - left_pad - iq.shape[1]
                pad_mode = "reflect" if iq.shape[1] > 1 else "edge"
                padded = np.pad(
                    iq,
                    ((0, 0), (left_pad, right_pad)),
                    mode=pad_mode,
                )
                noisy = torch.from_numpy(padded[None, ...]).to(device)
                enhanced = model(noisy)[0, :, context : context + valid_samples]
                enhanced_np = enhanced.detach().cpu().numpy()
                quantized = np.clip(
                    np.rint(enhanced_np * 128.0),
                    -128,
                    127,
                ).astype(np.int8)
                interleaved = np.empty(2 * valid_samples, dtype=np.int8)
                interleaved[0::2] = quantized[0]
                interleaved[1::2] = quantized[1]
                output_handle.write(interleaved.tobytes())

    metadata = {
        "file": destination.name,
        "format": "signed_int8_interleaved_iq",
        "sample_rate_hz": checkpoint.get("sample_rate_hz"),
        "sample_count_complex": sample_count,
        "denoised_from": str(source),
        "checkpoint": str(checkpoint_path),
        "method": "context-padded convolutional IQ denoiser",
        "note": (
            "Output is quantized to signed int8. Model was trained to remove "
            "synthetic complex AWGN; inspect quality before scientific use."
        ),
    }
    with sidecar_path.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(f"Denoised IQ written to {destination}")
    print(f"Output metadata written to {sidecar_path}")


def main():
    args = parse_args()
    if args.denoise_input is None and (
        args.denoise_output is not None or args.checkpoint is not None
    ):
        raise SystemExit(
            "--checkpoint and --denoise-output are inference options and "
            "require --denoise-input."
        )
    torch, nn = import_torch()
    devices = choose_devices(torch, args.device)
    active_devices = devices[:1] if args.denoise_input is not None else devices
    print(
        f"Using {len(active_devices)} compute device(s): "
        + ", ".join(
            f"{device} ({torch.xpu.get_device_name(device.index) if device.type == 'xpu' else torch.cuda.get_device_name(device.index) if device.type == 'cuda' else 'CPU'})"
            for device in active_devices
        ),
        flush=True,
    )
    if args.denoise_input is not None:
        denoise_raw_file(args, torch, nn, devices[0])
    else:
        train(args, torch, nn, devices)


if __name__ == "__main__":
    main()
