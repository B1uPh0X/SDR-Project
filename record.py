
import subprocess
import json
import os
import time
import signal
from datetime import datetime, timezone
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("RF_DATASET")
OUTPUT_DIR.mkdir(exist_ok=True)

TOTAL_DATA_BYTES = 4_000_000_000_000  # 4 TB (decimal), across both devices
SEGMENT_DURATION_SECONDS = 15 * 60
BYTES_PER_COMPLEX_SAMPLE = 2  # signed int8 I and Q

DEVICES = [
    {
        "name": "HackRF_1",
        "serial": "SERIAL_NUMBER_1",
        "frequency": 100_000_000,
        "sample_rate": 2_000_000,
        "lna_gain": 16,
        "vga_gain": 20,
        "amp": 0,
        "antenna_power": 0,
    },
    {
        "name": "HackRF_2",
        "serial": "SERIAL_NUMBER_2",
        "frequency": 433_920_000,
        "sample_rate": 2_000_000,
        "lna_gain": 16,
        "vga_gain": 20,
        "amp": 0,
        "antenna_power": 0,
    }
]


# ==========================================
# START RECORDING
# ==========================================

def start_recording(device, segment_number, duration_seconds):

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    folder = OUTPUT_DIR / device["name"]
    folder.mkdir(exist_ok=True)

    filename = folder / (
        f"{device['name']}_{timestamp}_segment_{segment_number:04d}.iq"
    )

    # Number of complex samples
    sample_count = device["sample_rate"] * duration_seconds

    command = [
        "hackrf_transfer",
        "-d", device["serial"],
        "-r", str(filename),
        "-f", str(device["frequency"]),
        "-s", str(device["sample_rate"]),
        "-l", str(device["lna_gain"]),
        "-g", str(device["vga_gain"]),
        "-a", str(device["amp"]),
        "-p", str(device["antenna_power"]),
        "-n", str(sample_count)
    ]

    print(f"Starting {device['name']}")
    print(f"Frequency: {device['frequency']} Hz")
    print(f"Output: {filename}")

    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True
    )

    return process, filename, sample_count


# ==========================================
# METADATA
# ==========================================

def save_metadata(device, filename, segment_number, duration_seconds,
                  sample_count):

    metadata = {
        "device": device["name"],
        "serial": device["serial"],
        "frequency_hz": device["frequency"],
        "sample_rate": device["sample_rate"],
        "lna_gain": device["lna_gain"],
        "vga_gain": device["vga_gain"],
        "segment_number": segment_number,
        "record_duration_seconds": duration_seconds,
        "expected_complex_samples": sample_count,
        "format": "signed_int8_interleaved_iq",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "file": str(filename)
    }

    metadata_file = filename.with_suffix(".json")

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)


# ==========================================
# MAIN
# ==========================================

def main():

    processes = []
    bytes_per_second = sum(
        device["sample_rate"] * BYTES_PER_COMPLEX_SAMPLE
        for device in DEVICES
    )
    if TOTAL_DATA_BYTES % bytes_per_second:
        raise ValueError(
            "TOTAL_DATA_BYTES must be divisible by the combined data rate "
            "to stop at the exact byte target using whole-second segments."
        )

    try:

        print(
            f"\nStarting dual-HackRF collection: "
            f"{TOTAL_DATA_BYTES:,} bytes total across both devices.\n"
        )

        remaining_bytes = TOTAL_DATA_BYTES
        segment_number = 1

        while remaining_bytes:
            duration_seconds = min(
                SEGMENT_DURATION_SECONDS,
                remaining_bytes // bytes_per_second,
            )
            processes.clear()

            for device in DEVICES:
                process, filename, sample_count = start_recording(
                    device, segment_number, duration_seconds
                )
                processes.append(
                    (process, device, filename, sample_count)
                )

            print(
                f"\nSegment {segment_number}: "
                f"{duration_seconds} seconds per device."
            )

            failed_devices = []
            for process, device, filename, sample_count in processes:
                _, stderr = process.communicate()
                return_code = process.returncode

                if return_code != 0:
                    failed_devices.append(device["name"])
                    print(
                        f"ERROR: {device['name']} exited with code "
                        f"{return_code}"
                    )
                    if stderr:
                        print(stderr)
                elif filename.exists():
                    save_metadata(
                        device, filename, segment_number,
                        duration_seconds, sample_count
                    )
                    print(f"Saved: {filename}")
                else:
                    failed_devices.append(device["name"])
                    print(
                        "ERROR: Expected output file was not created: "
                        f"{filename}"
                    )

            if failed_devices:
                print(
                    "\nCollection incomplete; stopping after errors from: "
                    + ", ".join(failed_devices)
                )
                break

            remaining_bytes -= duration_seconds * bytes_per_second
            segment_number += 1

        if remaining_bytes == 0:
            print("\nCollection complete.")
        else:
            print(
                f"\nStopped with {remaining_bytes:,} bytes remaining "
                "in the collection target."
            )

    except KeyboardInterrupt:

        print("\nStopping recordings...")

        for process, _, _, _ in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)

        for process, _, _, _ in processes:
            if process.poll() is None:
                process.communicate()

        print("Recording stopped.")


if __name__ == "__main__":
    main()
