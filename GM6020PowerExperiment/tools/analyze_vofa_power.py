import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_windows(folder):
    seen = set()
    bins = defaultdict(list)
    counts = defaultdict(int)
    for path in sorted(folder.glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != [f"I{i}" for i in range(25)]:
                raise ValueError(f"Unexpected VOFA channels: {path}")
            for row in reader:
                r = tuple(float(row[f"I{i}"]) for i in range(25))
                if r in seen:
                    continue
                seen.add(r)
                voltage = 12 if 10 <= r[7] <= 14 else 24 if 22 <= r[7] <= 26 else 0
                if not voltage:
                    continue
                good = (r[10], r[18], r[19]) == (1, 1, 0)
                counts[voltage] += good
                valid = good and abs(r[1] - r[0]) <= max(2, .05 * abs(r[0]))
                bins[voltage, path.name, int(r[20] // 1000)].append((valid, r))
    return bins, counts


def window_features(bins, voltage, min_fraction):
    windows = []
    for (rail, source, second), rows in sorted(bins.items()):
        if rail != voltage or len(rows) < 20 or len({r[0] for _, r in rows}) != 1:
            continue
        good = [r for valid, r in rows if valid]
        if len(good) < max(8, min_fraction * len(rows)):
            continue
        a = np.array(good)
        i, n = a[:, 5] / 1000, a[:, 1] / 100
        x = np.column_stack((np.ones(len(a)), abs(n), i*i, i*n, i, n*n))
        windows.append((source, second, good[0][0], x.mean(axis=0), a[:, 9].mean(), len(a)))
    return windows


def fit(x, y):
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale == 0):
        return None
    beta, _, rank, sv = np.linalg.lstsq(x / scale, y, rcond=None)
    if rank != x.shape[1]:
        return None
    return beta / scale, sv[0] / sv[-1]


def assess(windows, columns):
    targets = np.array([w[2] for w in windows])
    x = np.array([w[3] for w in windows])[:, columns]
    y = np.array([w[4] for w in windows])
    result = fit(x, y)
    if result is None:
        return
    errors, baselines, skipped = [], [], []
    print("  terms", columns, "coefficients", np.round(result[0], 6), "condition", round(result[1], 2))
    for target in np.unique(targets):
        test = targets == target
        train = ~test
        result = fit(x[train], y[train])
        if result is None:
            skipped.append(target)
            continue
        error = x[test] @ result[0] - y[test]
        errors.extend(error)
        baselines.extend(np.mean(y[train]) - y[test])
        print(f"   held out {target:g} rpm: {test.sum()} windows, MAE {np.mean(abs(error)):.2f} W")
    if skipped:
        print("   skipped rank-deficient holdouts:", ", ".join(f"{t:g}" for t in skipped))
    if errors:
        e = np.array(errors)
        print(f"   grouped MAE {np.mean(abs(e)):.2f} W; max underprediction {max(0,-min(e)):.2f} W;"
              f" mean-power baseline MAE {np.mean(np.abs(baselines)):.2f} W")


def main():
    parser = argparse.ArgumentParser(description="Exploratory fit for VOFA exports with grouped validation.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir() or not any(args.folder.glob("*.csv")):
        parser.error("folder must contain VOFA CSV files")
    print("Term IDs: 0=constant, 1=abs(rpm/100), 2=(current_raw/1000)^2, "
          "3=(rpm/100)*(current_raw/1000), 4=current_raw/1000, 5=(rpm/100)^2")
    bins, counts = load_windows(args.folder)
    for voltage in (12, 24):
        print(f"{voltage} V: {counts[voltage]} unique valid rows")
        for fraction in (.8, .4):
            windows = window_features(bins, voltage, fraction)
            grouped = defaultdict(int)
            for w in windows:
                grouped[w[2]] += 1
            print(f" {fraction:.0%} speed-window coverage: {len(windows)} windows, {dict(grouped)}")
            if len(grouped) > 1:
                assess(windows, (0, 1, 2, 3))
                assess(windows, (0, 1, 2, 3, 4, 5))


if __name__ == "__main__":
    main()
