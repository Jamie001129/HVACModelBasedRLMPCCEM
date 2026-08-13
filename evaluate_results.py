"""Calculate the four evaluation metrics reported in Table III of the paper.

This script reads the raw ``episode-<year>.csv`` produced by ``Monitor``.  It
does not use ``episode-<year>_processed.csv`` because that file reconstructs
the reward with a formula that differs from the environment's recorded reward.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "west_temperature",
    "east_temperature",
    "ite_power",
    "hvac_power",
    "reward",
}


def episode_index(path):
    match = re.fullmatch(r"episode-(\d+)\.csv", path.name)
    return int(match.group(1)) if match else None


def csv_data_row_count(path):
    """Count data rows without loading the complete CSV into memory."""
    with path.open("rb") as csv_file:
        line_count = sum(1 for _ in csv_file)
    return max(0, line_count - 1)


def select_episode(log_dir, requested_episode=None):
    if requested_episode is not None:
        path = log_dir / "episode-{}.csv".format(requested_episode)
        if not path.is_file():
            raise FileNotFoundError("Episode file does not exist: {}".format(path))
        return path

    candidates = []
    for path in log_dir.glob("episode-*.csv"):
        index = episode_index(path)
        if index is not None:
            candidates.append((csv_data_row_count(path), index, path))

    if not candidates:
        raise FileNotFoundError("No raw episode-<year>.csv files found in {}".format(log_dir))

    # A stopped run can leave a higher-numbered, partial episode (for example,
    # episode-20.csv after PPO has completed its 20 full training years).  Use
    # the latest episode among those with the largest row count, which selects
    # the final complete simulation year without hard-coding its index.
    largest_row_count = max(item[0] for item in candidates)
    full_length_candidates = [
        item for item in candidates if item[0] == largest_row_count
    ]
    return max(full_length_candidates, key=lambda item: item[1])[2]


def remove_terminal_record(df):
    """Remove EnergyPlus's final all-zero observation, when present."""
    if df.empty:
        return df, False

    observation_columns = [
        "outside_temperature",
        "west_temperature",
        "east_temperature",
        "ite_power",
        "hvac_power",
    ]
    if all(column in df.columns for column in observation_columns):
        last_observation = df.iloc[-1][observation_columns].to_numpy(dtype=float)
        if np.allclose(last_observation, 0.0):
            return df.iloc[:-1].copy(), True

    return df, False


def calculate_metrics(df, temperature_center, temperature_tolerance):
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError("Missing required CSV columns: {}".format(sorted(missing_columns)))
    if df.empty:
        raise ValueError("No valid control records remain after loading the CSV")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required metric columns contain missing values")

    west = df["west_temperature"].to_numpy(dtype=float)
    east = df["east_temperature"].to_numpy(dtype=float)
    west_violation = np.abs(west - temperature_center) > temperature_tolerance
    east_violation = np.abs(east - temperature_center) > temperature_tolerance

    return {
        "valid_control_steps": int(len(df)),
        "average_total_power_kw": float(
            (df["ite_power"] + df["hvac_power"]).mean() / 1000.0
        ),
        "average_squared_temperature_deviation_c2": float(
            np.mean(((west - temperature_center) ** 2 +
                     (east - temperature_center) ** 2) / 2.0)
        ),
        "average_reward": float(df["reward"].mean()),
        # A time step is a violation if either zone is outside the comfort band.
        "violation_rate_percent": float(
            100.0 * np.mean(west_violation | east_violation)
        ),
    }


def make_parser():
    parser = argparse.ArgumentParser(
        description="Calculate the paper's four metrics from an experiment result directory."
    )
    parser.add_argument("--log_dir", required=True, type=Path,
                        help="experiment directory containing episode-<year>.csv")
    parser.add_argument("--episode", type=int,
                        help=("episode/year index; defaults to the latest episode "
                              "among the longest CSV files"))
    parser.add_argument("--temp_center", type=float, default=23.5)
    parser.add_argument("--temp_tolerance", type=float, default=1.5)
    parser.add_argument("--output", type=Path,
                        help="optional path at which to save the metrics as JSON")
    return parser


def main():
    args = make_parser().parse_args()
    log_dir = args.log_dir.expanduser()
    if not log_dir.is_dir():
        raise NotADirectoryError("Result directory does not exist: {}".format(log_dir))

    episode_path = select_episode(log_dir, args.episode)
    raw_df = pd.read_csv(episode_path)
    data_df, terminal_record_removed = remove_terminal_record(raw_df)
    metrics = calculate_metrics(data_df, args.temp_center, args.temp_tolerance)

    report = {
        "source_file": str(episode_path),
        "terminal_record_removed": terminal_record_removed,
        "temperature_center_c": args.temp_center,
        "temperature_tolerance_c": args.temp_tolerance,
        **metrics,
    }

    print("Source file: {}".format(report["source_file"]))
    print("Terminal all-zero record removed: {}".format(terminal_record_removed))
    print("Valid control steps: {}".format(metrics["valid_control_steps"]))
    print("Average total power (kW): {:.4f}".format(metrics["average_total_power_kw"]))
    print("Average squared temperature deviation (degC^2): {:.4f}".format(
        metrics["average_squared_temperature_deviation_c2"]
    ))
    print("Average reward: {:.4f}".format(metrics["average_reward"]))
    print("Violation rate (%): {:.2f}".format(metrics["violation_rate_percent"]))

    if args.output is not None:
        output_path = args.output.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as output_file:
            json.dump(report, output_file, indent=2)
            output_file.write("\n")
        print("Saved JSON: {}".format(output_path))


if __name__ == "__main__":
    main()
