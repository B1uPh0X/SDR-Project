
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

RECORD_DURATION = 30  # Seconds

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

def start_recording(device):

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    folder = OUTPUT_DIR / device["name"]
    folder.mkdir(exist_ok=True)

    filename = folder / f"{device['name']}_{timestamp}.iq"

    # Number of complex samples
    sample_count = (
        device["sample_rate"] * RECORD_DURATION
    )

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

    return process, filename


# ==========================================
# METADATA
# ==========================================

def save_metadata(device, filename):

    metadata = {
        "device": device["name"],
        "serial": device["serial"],
        "frequency_hz": device["frequency"],
        "sample_rate": device["sample_rate"],
        "lna_gain": device["lna_gain"],
        "vga_gain": device["vga_gain"],
        "record_duration_seconds": RECORD_DURATION,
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

    try:

        print("\nStarting dual-HackRF collection...\n")

        # Start both receivers
        for device in DEVICES:

            process, filename = start_recording(device)

            processes.append(
                (process, device, filename)
            )

        print("\nBoth recording processes launched.")

        # Wait for both captures to finish
        for process, device, filename in processes:

            return_code = process.wait()

            if return_code != 0:
                print(f"ERROR: {device['name']} exited with code {return_code}")

                if process.stderr:
                    print(process.stderr.read())

            elif filename.exists():
                save_metadata(device, filename)
                print(f"Saved: {filename}")

        print("\nCollection complete.")

    except KeyboardInterrupt:

        print("\nStopping recordings...")

        for process, _, _ in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)

        for process, _, _ in processes:
            process.wait()

        print("Recording stopped.")

    finally:

        for process, _, _ in processes:
            if process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    main()
