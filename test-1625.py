
import subprocess
import json
from datetime import datetime, timezone
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("RF_DATASET/HackRF_1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FREQUENCY = 162_500_000       # 162.5 MHz
SAMPLE_RATE = 20_000_000      # 20 MS/s
RECORD_DURATION = 300         # 5 minutes

SERIAL_NUMBER = "YOUR_HACKRF_SERIAL"

LNA_GAIN = 16
VGA_GAIN = 20

# ==========================================
# FILE SETUP
# ==========================================

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

filename = OUTPUT_DIR / f"capture_{timestamp}.iq"
metadata_file = filename.with_suffix(".json")

sample_count = SAMPLE_RATE * RECORD_DURATION

# ==========================================
# HACKRF COMMAND
# ==========================================

command = [
    "hackrf_transfer",
    "-d", SERIAL_NUMBER,
    "-r", str(filename),
    "-f", str(FREQUENCY),
    "-s", str(SAMPLE_RATE),
    "-l", str(LNA_GAIN),
    "-g", str(VGA_GAIN),
    "-a", "0",
    "-p", "0",
    "-n", str(sample_count)
]

# ==========================================
# METADATA
# ==========================================

metadata = {
    "device": "HackRF One",
    "serial": SERIAL_NUMBER,
    "center_frequency_hz": FREQUENCY,
    "sample_rate": SAMPLE_RATE,
    "nominal_bandwidth_hz": SAMPLE_RATE,
    "duration_seconds": RECORD_DURATION,
    "expected_complex_samples": sample_count,
    "format": "signed_int8_interleaved_iq",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "file": str(filename)
}

# ==========================================
# RECORD
# ==========================================

print("Starting HackRF IQ recording")
print(f"Frequency: {FREQUENCY / 1e6} MHz")
print(f"Sample rate: {SAMPLE_RATE / 1e6} MS/s")
print(f"Duration: {RECORD_DURATION} seconds")
print(f"Expected file size: {sample_count * 2 / 1e9:.2f} GB")

try:
    result = subprocess.run(command)

    if result.returncode == 0 and filename.exists():

        metadata["actual_file_size_bytes"] = filename.stat().st_size

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=4)

        print("\nRecording completed.")
        print(f"IQ file: {filename}")
        print(f"Metadata: {metadata_file}")

    else:
        print("Recording failed. Check HackRF connection and output.")

except KeyboardInterrupt:
    print("\nRecording interrupted.")
