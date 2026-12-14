"""
Generate a SYNTHETIC steam turbine sensor dataset for fault-detection practice.

IMPORTANT: This data is simulated. The value ranges are illustrative choices for a
grid-connected 3000 RPM (50 Hz) steam turbine. They are NOT taken from any real plant
or standard, and must not be used as operating limits.

Columns
-------
sample_id            : row number
rpm                  : shaft speed (rev/min)
vibration_mm_s       : bearing vibration velocity, RMS (mm/s)
bearing_temp_c       : journal bearing metal temperature (deg C)
steam_pressure_bar   : main steam pressure at turbine inlet (bar)
fault_type           : which fault was simulated (for analysis only - NOT a model input)
condition            : target label, "Normal" or "Fault"
"""

import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("generate_dataset")

RANDOM_SEED = 42
N_NORMAL = 4000
N_PER_FAULT = 250          # 4 fault types x 250 = 1000 fault rows (20% of data)
MISSING_FRACTION = 0.005   # 0.5% of sensor values blanked to mimic sensor dropouts
OUTPUT_FILE = "steam_turbine_sensor_data.csv"

rng = np.random.default_rng(RANDOM_SEED)


def make_normal(n):
    """Healthy operation: speed locked to grid, values vary with unit load."""
    load = rng.uniform(0.6, 1.0, n)                       # fraction of rated load
    rpm = 3000 + rng.normal(0, 2.5, n)                    # small grid-frequency wander
    pressure = 100 + 50 * load + rng.normal(0, 3, n)      # sliding pressure with load
    vibration = rng.lognormal(np.log(2.2), 0.25, n)       # healthy level, skewed right
    temp = 68 + 12 * load + rng.normal(0, 3, n)           # warmer at higher load
    return pd.DataFrame({"rpm": rpm, "vibration_mm_s": vibration,
                         "bearing_temp_c": temp, "steam_pressure_bar": pressure,
                         "fault_type": "No fault"})


def make_imbalance(n):
    """Rotor imbalance / misalignment: vibration rises, small temperature rise."""
    df = make_normal(n)
    severity = rng.uniform(0.3, 1.0, n)                   # mild to severe
    df["vibration_mm_s"] += 1.5 + 5.0 * severity
    df["bearing_temp_c"] += rng.normal(3, 2, n)
    df["fault_type"] = "Rotor imbalance / misalignment"
    return df


def make_bearing(n):
    """Bearing lubrication problem: temperature rises first, vibration rises a little."""
    df = make_normal(n)
    severity = rng.uniform(0.3, 1.0, n)
    df["bearing_temp_c"] += 6 + 18 * severity
    df["vibration_mm_s"] += rng.uniform(0.2, 1.5, n)
    df["fault_type"] = "Bearing lubrication problem"
    return df


def make_steam(n):
    """Steam supply abnormality: inlet pressure falls well below the load-expected value."""
    df = make_normal(n)
    severity = rng.uniform(0.3, 1.0, n)
    df["steam_pressure_bar"] -= 12 + 30 * severity
    df["vibration_mm_s"] += rng.uniform(0.0, 0.8, n)
    df["fault_type"] = "Steam pressure abnormality"
    return df


def make_speed(n):
    """Governor / speed control problem: speed drifts away from 3000 RPM."""
    df = make_normal(n)
    severity = rng.uniform(0.3, 1.0, n)
    direction = rng.choice([-1, 1], n)
    df["rpm"] += direction * (8 + 40 * severity)
    df["vibration_mm_s"] += rng.uniform(0.3, 2.0, n)
    df["fault_type"] = "Speed deviation (governor)"
    return df


def main():
    logger.info("Generating synthetic data with seed %d", RANDOM_SEED)
    parts = [make_normal(N_NORMAL), make_imbalance(N_PER_FAULT), make_bearing(N_PER_FAULT),
             make_steam(N_PER_FAULT), make_speed(N_PER_FAULT)]
    data = pd.concat(parts, ignore_index=True)
    data["condition"] = np.where(data["fault_type"] == "No fault", "Normal", "Fault")

    # Shuffle rows so normal and fault rows are mixed
    data = data.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Blank a few sensor readings to mimic real sensor dropouts
    sensor_cols = ["rpm", "vibration_mm_s", "bearing_temp_c", "steam_pressure_bar"]
    for col in sensor_cols:
        mask = rng.random(len(data)) < MISSING_FRACTION
        data.loc[mask, col] = np.nan

    data[sensor_cols] = data[sensor_cols].round(2)
    data.insert(0, "sample_id", np.arange(1, len(data) + 1))

    data.to_csv(OUTPUT_FILE, index=False)
    logger.info("Saved %d rows to %s", len(data), OUTPUT_FILE)
    logger.info("Class counts:\n%s", data["condition"].value_counts().to_string())


if __name__ == "__main__":
    main()
