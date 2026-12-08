"""Fit steady-state GM6020 input power from capture.py CSV segments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(path, kind):
    features = []
    watts = []
    total = 0
    targets = set()
    previous_ms = None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            total += 1
            timestamp = int(row["t_ms"])
            if previous_ms is not None and timestamp < previous_ms:
                raise ValueError(f"{path}: expected one chronological capture")
            previous_ms = timestamp
            if (int(row["state"]) != 1 or int(row["fault"]) != 0
                    or int(row["power_valid"]) != 1 or int(row["timing_valid"]) != 1):
                continue
            rpm = int(row["rpm"])
            target = int(row["target_crpm"]) / 100
            targets.add(target)
            if abs(rpm - target) > max(2, 0.05 * abs(target)):
                continue
            current = int(row["current_raw"]) / 1000
            speed = rpm / 100
            terms = [1, abs(speed)]
            if kind == "loaded":
                terms.extend([current ** 2, speed * current])
            features.append(terms)
            watts.append(int(row["vin_cv"]) * int(row["iin_ca"]) / 10000)
    if len(targets) != 1 or len(watts) < 100 or len(watts) < 0.8 * total:
        raise ValueError(f"{path}: need one target and at least 100 usable steady rows "
                         f"covering 80% of the capture (got {len(watts)}/{total})")
    return np.mean(features, axis=0), float(np.mean(watts)), len(watts), targets.pop()


def fit(training, validation, kind):
    train = [summarize(path, kind) for path in training]
    test = [summarize(path, kind) for path in validation]
    x = np.array([sample[0] for sample in train])
    y = np.array([sample[1] for sample in train])
    if len(train) <= x.shape[1]:
        raise ValueError("need more independent training captures than model coefficients")
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale == 0):
        raise ValueError("some model terms have no coverage")
    normalized = x / scale
    scaled_coefficients, _, rank, singular_values = np.linalg.lstsq(normalized, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("training captures do not independently vary the model terms")
    coefficients = scaled_coefficients / scale
    terms = ["constant", "abs(rpm/100)"]
    if kind == "loaded":
        terms.extend(["(current_raw/1000)^2", "(rpm/100)*(current_raw/1000)"])
    predictions = []
    for path, (inputs, measured, count, target) in zip(validation, test):
        predicted = float(inputs @ coefficients)
        predictions.append({
            "file": str(path), "target_rpm": target, "rows_used": count,
            "measured_w": measured, "predicted_w": predicted,
        })
    errors = np.array([item["predicted_w"] - item["measured_w"] for item in predictions])
    return {
        "coefficients": dict(zip(terms, coefficients.tolist())),
        "scaled_design_condition_number": float(singular_values[0] / singular_values[-1]),
        "training": [
            {"file": str(path), "target_rpm": sample[3], "rows_used": sample[2]}
            for path, sample in zip(training, train)
        ],
        "validation": predictions,
        "mae_w": float(np.mean(np.abs(errors))),
        "rmse_w": float(np.sqrt(np.mean(errors ** 2))),
        "max_abs_error_w": float(np.max(np.abs(errors))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["no-load", "loaded"], required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.train + args.validate]
    if len(set(paths)) != len(paths):
        parser.error("each capture must appear only once")
    try:
        result = fit(args.train, args.validate, args.kind)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
