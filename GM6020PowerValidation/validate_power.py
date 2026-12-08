"""Fit and compare GM6020 power formulas using 25-channel VOFA+ exports."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CHANNELS = [f"I{index}" for index in range(25)]
OLD_TERMS = ("1", "abs(n)", "i^2", "n*i")
NEW_TERMS = (*OLD_TERMS, "(Vin/24)*u*i", "rail_is_24V")
# Published baseline from GM6020_功率公式拟合对比.xlsx, converted to n and i.
OLD_FIXED = np.array([-0.2894662352677685, 0.5759761434597627,
                      0.21492232587136713, 1.278663258875081])


def voltage_group(vin):
    if 10 <= vin <= 14:
        return 12
    if 22 <= vin <= 26:
        return 24
    return 0


def at_target(row):
    return abs(row[1] - row[0]) <= max(2, 0.05 * abs(row[0]))


def load_exports(folder):
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise ValueError(f"no CSV files in {folder}")
    seen = set()
    valid = []
    windows = defaultdict(list)
    counts = {}
    for path in paths:
        counts[path.name] = dict.fromkeys(("raw", "duplicate", "valid_12v", "valid_24v"), 0)
        source_counts = counts[path.name]
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != CHANNELS:
                raise ValueError(f"{path}: expected VOFA+ channels I0 through I24")
            for line, fields in enumerate(reader, 2):
                source_counts["raw"] += 1
                row = tuple(map(float, fields))
                if len(row) != len(CHANNELS) or not np.isfinite(row).all():
                    raise ValueError(f"{path}:{line}: incomplete or invalid telemetry")
                if row in seen:
                    source_counts["duplicate"] += 1
                    continue
                seen.add(row)
                rail = voltage_group(row[7])
                good = (row[10], row[18], row[19]) == (1, 1, 0)
                index = None
                if good:
                    if not rail:
                        raise ValueError(f"{path}:{line}: valid sample at unsupported Vin={row[7]:g} V")
                    index = len(valid)
                    valid.append((path.name, line, rail, row))
                    source_counts[f"valid_{rail}v"] += 1
                if rail == 24:
                    windows[path.name, int(row[20] // 1000)].append((row[0], index))
    if not valid:
        raise ValueError("no valid power samples")
    return valid, windows, counts


def baseline_windows(windows, targets, reached):
    selected = []
    strict = []
    for entries in windows.values():
        if len(entries) < 20 or len({target for target, _ in entries}) != 1:
            continue
        indices = [index for _, index in entries if index is not None and reached[index]]
        if len(indices) >= max(8, 0.4 * len(entries)):
            selected.append(indices)
            if len(indices) >= 0.8 * len(entries):
                strict.append(indices)
    return selected, strict, np.array([targets[indices[0]] for indices in selected])


def fit(x, y, weights):
    weighted_x = x * weights[:, None]
    scale = np.linalg.norm(weighted_x, axis=0)
    if np.any(scale == 0):
        raise ValueError("training fold is missing an input term")
    beta, _, rank, singular = np.linalg.lstsq(weighted_x / scale, y * weights, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("training fold cannot distinguish all formula terms")
    return beta / scale, float(singular[0] / singular[-1])


def cross_validate(design, watts, weights, groups):
    predicted = np.empty_like(watts)
    for group in np.unique(groups):
        holdout = groups == group
        train = ~holdout
        beta, _ = fit(design[train], watts[train], weights[train])
        predicted[holdout] = design[holdout] @ beta
    return predicted


def metrics(error):
    return {
        "n": len(error),
        "mae_w": np.abs(error).mean(),
        "rmse_w": np.sqrt(np.mean(error ** 2)),
        "p95_abs_w": np.quantile(np.abs(error), 0.95),
        "bias_w": error.mean(),
        "max_under_w": max(0, -error.min()),
        "max_over_w": max(0, error.max()),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(path, watts, rail, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    for ax, voltage in zip(axes, (12, 24)):
        select = rail == voltage
        measured = watts[select]
        for key, label, color in (("old_original_cv", "Original 4-term", "#87664C"),
                                  ("new_cv", "New 6-term", "#176B85")):
            errors = np.abs(predictions[key][select] - measured)
            ax.plot(np.sort(errors), np.arange(1, len(errors) + 1) / len(errors) * 100,
                    label=f"{label} (MAE {errors.mean():.2f} W)", color=color, linewidth=2)
        ax.set(title=f"{voltage} V group  |  {select.sum():,} rows",
               xlabel="Absolute error (W)", ylim=(0, 102))
        ax.grid(alpha=0.18)
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("Share of samples (%)")
    fig.suptitle("GM6020 power estimation · target-speed groups held out")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(input_dir, output_dir):
    records, windows, counts = load_exports(input_dir)
    data = np.array([row for _, _, _, row in records])
    source = np.array([name for name, _, _, _ in records])
    rail = np.array([voltage for _, _, voltage, _ in records])
    target, rpm, command, current, vin, watts, time_ms = data[:, [0, 1, 3, 5, 7, 9, 20]].T
    reached = np.array([at_target(row) for row in data])
    saturated = np.abs(command) >= 25000
    n, i, u = rpm / 100, current / 1000, command / 25000
    old = np.column_stack((np.ones(len(watts)), np.abs(n), i ** 2, n * i))
    new = np.column_stack((old, vin / 24 * u * i, rail == 24))

    # Give each occupied source/second/target window total weight one.
    groups = list(zip(source, time_ms.astype(int) // 1000, target))
    group_counts = Counter(groups)
    weights = np.array([1 / np.sqrt(group_counts[group]) for group in groups])
    old_beta, old_condition = fit(old, watts, weights)
    new_beta, new_condition = fit(new, watts, weights)

    # Reproduce the original method: equal-weight means of the 24 V reached-speed windows.
    old_indices, strict_indices, old_targets = baseline_windows(windows, target, reached)
    old_x = np.array([old[indices].mean(axis=0) for indices in old_indices])
    old_y = np.array([watts[indices].mean() for indices in old_indices])
    old_weights = np.ones(len(old_y))
    old_reproduced, _ = fit(old_x, old_y, old_weights)
    old_cv = np.empty_like(watts)
    for speed in np.unique(target):
        train = old_targets != speed
        beta, _ = fit(old_x[train], old_y[train], old_weights[train])
        test = target == speed
        old_cv[test] = old[test] @ beta

    predictions = {
        "old_fixed": old @ OLD_FIXED,
        "new_fixed": new @ new_beta,
        "old_original_cv": old_cv,
        "old_same_data_cv": cross_validate(old, watts, weights, target),
        "new_cv": cross_validate(new, watts, weights, target),
        "old_same_data_file_cv": cross_validate(old, watts, weights, source),
        "new_file_cv": cross_validate(new, watts, weights, source),
    }
    masks = {"all": np.ones(len(watts), dtype=bool)}
    for voltage in (12, 24):
        voltage_rows = rail == voltage
        prefix = f"{voltage}V"
        masks[prefix] = voltage_rows
        masks[f"{prefix}_at_target"] = voltage_rows & reached
        masks[f"{prefix}_below_or_above_target"] = voltage_rows & ~reached
        masks[f"{prefix}_saturated"] = voltage_rows & saturated
        masks[f"{prefix}_unsaturated"] = voltage_rows & ~saturated
        masks[f"{prefix}_at_least_20W"] = voltage_rows & (watts >= 20)
        for speed in np.unique(target[voltage_rows]):
            masks[f"{prefix}_target_{speed:g}rpm"] = voltage_rows & (target == speed)
    for name in counts:
        masks[name] = source == name
    summary = [
        {"group": group, "model": model, **metrics(predicted[mask] - watts[mask])}
        for group, mask in masks.items() if mask.any()
        for model, predicted in predictions.items()
    ]
    for group, window_indices in (("24V_original_windows", old_indices),
                                  ("24V_strict_windows", strict_indices)):
        if window_indices:
            for model, predicted in predictions.items():
                errors = predicted - watts
                window_errors = np.array([errors[indices].mean() for indices in window_indices])
                summary.append({"group": group, "model": model, **metrics(window_errors)})

    detail = []
    original_rows = {index for indices in old_indices for index in indices}
    strict_rows = {index for indices in strict_indices for index in indices}
    for index, (name, line, voltage, row) in enumerate(records):
        entry = {
            "source": name, "source_line": line, "voltage_group_v": voltage,
            "time_ms": row[20], "target_rpm": row[0], "actual_rpm": row[1],
            "torque_current_raw": row[5], "voltage_command_raw": row[3],
            "bus_voltage_v": row[7], "bus_current_a": row[8], "measured_w": row[9],
            "at_target": int(reached[index]), "command_saturated": int(saturated[index]),
            "original_window_fit": int(index in original_rows),
            "strict_window": int(index in strict_rows),
        }
        for model, predicted in predictions.items():
            entry[f"{model}_w"] = round(predicted[index], 9)
            entry[f"{model}_error_w"] = round(predicted[index] - row[9], 9)
        detail.append(entry)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "all_samples.csv", detail)
    write_csv(output_dir / "metrics.csv", summary)
    metadata = {
        "source_counts": counts,
        "old_fixed_coefficients": dict(zip(OLD_TERMS, OLD_FIXED.tolist())),
        "old_original_training_windows": len(old_indices),
        "old_original_training_rows": sum(map(len, old_indices)),
        "old_original_reproduced_coefficients": dict(zip(OLD_TERMS, old_reproduced.tolist())),
        "old_same_data_coefficients": dict(zip(OLD_TERMS, old_beta.tolist())),
        "new_coefficients": dict(zip(NEW_TERMS, new_beta.tolist())),
        "scaled_condition_number": {"old_same_data": old_condition, "new": new_condition},
        "sample_ranges": {
            str(voltage): {
                name: [float(values[rail == voltage].min()), float(values[rail == voltage].max())]
                for name, values in (("actual_rpm", rpm), ("torque_current_raw", current),
                                     ("bus_voltage_v", vin), ("voltage_command_raw", command),
                                     ("measured_w", watts))
            }
            for voltage in (12, 24)
        },
    }
    (output_dir / "coefficients.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_comparison(output_dir / "error_comparison.png", watts, rail, predictions)
    for group in ("all", "12V", "24V", "24V_at_target", "24V_at_least_20W"):
        print(group)
        for result in summary:
            if result["group"] == group:
                print(f'  {result["model"]:23} n={result["n"]:5} '
                      f'MAE={result["mae_w"]:.3f} W  RMSE={result["rmse_w"]:.3f} W  '
                      f'max under={result["max_under_w"]:.3f} W')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="folder with the original VOFA+ CSVs")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if args.input_dir.resolve() == args.output.resolve():
        parser.error("input and output directories must differ")
    try:
        run(args.input_dir, args.output)
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
