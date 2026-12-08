"""Average every metric across seeds and report it as mean +/- std.

For each result file, the copies that differ only in their seed (for example
2.3_seed42_results.json, 2.3_seed789_results.json and 2.3_seed256_results.json) are
merged into one summary file with the same structure, in which every metric becomes

    "rmse": {"mean": 16.31, "std": 0.21, "n": 3, "mean ± std": "16.3100 ± 0.2100",
             "values": [16.47, 16.08, 16.38], "seeds": [42, 789, 256]}

How each kind of value is merged:
  * floats (every metric): mean, std, n and the per-seed values. Lists of floats, such as
    explained-variance ratios or reconstruction-error curves, are averaged element by element.
  * whole numbers that are the same in every seed (k, d, p, number of points): kept as they are.
  * text that is the same in every seed (model, city, part): kept as it is. Text that
    differs, such as plot paths that contain the seed, becomes a list with one entry per seed.
  * list items are matched by position. All seeds run the same code on the same data, so
    cities and models come in the same order; the script checks the 'model' and 'city'
    names and warns if they ever disagree.

Two outputs, grouped by problem number like group_results.py:
  results_summary/<problem>/<original sub-folders>/<name>_mean-std.json
  results_summary/results_summary.csv   one row per metric, for building report tables

The std is the sample standard deviation (ddof=1) by default, the usual choice when
reporting over 3 seeds; pass --ddof 0 for the population std (what np.std gives).
Files present for fewer seeds than the most complete set are still summarized; their n
shows how many seeds went in, and they are listed at the end.

The results/ folder is only read, never changed.

It works on either input:
  --src results              (default) one summary file per original result file
  --src results_by_problem   the compiled files from group_results.py: one summary file per problem

Usage:
    python aggregate_seeds.py
    python aggregate_seeds.py --src results --dst results_summary --ddof 1 --clean
"""
import argparse
import csv
import json
import os
import re
import shutil
import time
from collections import defaultdict

import numpy as np

SEED_IN_NAME = re.compile(r"_seed(\d+)_results\.json$")
IDENTITY_KEYS = ("model", "city", "training city", "target city")   # checked for alignment
LABEL_KEYS = ("training city", "target city", "city", "model", "k")    # used to name CSV rows
warnings = []


def problem_id(file_name):
    parts = file_name.split("_")
    if parts[0] == "3" and len(parts) > 1:
        return f"3_{parts[1]}"
    return parts[0]


def load_json_with_retry(path, attempts=4, wait=3.0):
    """OneDrive downloads online-only files on first open, which can time out (WinError 426)."""
    for attempt in range(1, attempts + 1):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(wait * attempt)


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def summarize_numbers(values, seeds, ddof):
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=ddof)) if len(arr) > ddof else None
    return {
        "mean": mean,
        "std": std,
        "n": len(arr),
        "mean ± std": f"{mean:.4f} ± {std:.4f}" if std is not None else f"{mean:.4f} (1 seed)",
        "values": [float(v) for v in arr],
        "seeds": seeds,
    }


def merge(values, seeds, ddof, where):
    """Merge the same position from every seed's JSON (values[i] came from seeds[i])."""
    present = [(v, s) for v, s in zip(values, seeds) if v is not None]
    if not present:
        return None
    vals, sds = [v for v, _ in present], [s for _, s in present]
    first = vals[0]

    if all(isinstance(v, dict) for v in vals):
        for key in IDENTITY_KEYS:
            names = {v.get(key) for v in vals if key in v}
            if len(names) > 1:
                warnings.append(f"{where}: '{key}' differs between seeds {sorted(map(str, names))}")
        keys = list(first.keys()) + [k for v in vals[1:] for k in v if k not in first]
        return {k: merge([v.get(k) for v in vals], sds, ddof, f"{where}/{k}") for k in keys}

    if all(isinstance(v, list) for v in vals):
        lengths = {len(v) for v in vals}
        if len(lengths) > 1:
            warnings.append(f"{where}: list lengths differ between seeds {sorted(lengths)}; kept per seed")
            return {"per seed": dict(zip(map(str, sds), vals))}
        return [merge([v[i] for v in vals], sds, ddof, f"{where}[{i}]") for i in range(len(first))]

    if all(is_number(v) for v in vals):
        if all(isinstance(v, int) for v in vals) and len(set(vals)) == 1:
            return first                                    # settings such as k, d, p
        return summarize_numbers(vals, sds, ddof)

    if all(isinstance(v, str) for v in vals):
        return first if len(set(vals)) == 1 else vals      # e.g. per-seed plot paths

    warnings.append(f"{where}: mixed value types between seeds; kept per seed")
    return {"per seed": dict(zip(map(str, sds), vals))}


def csv_rows(obj, context, metric_path, rows):
    """Yield one row per summarized metric, labelled by the city/model/k it belongs to."""
    if isinstance(obj, dict) and "mean" in obj and "values" in obj:
        rows.append((" | ".join(context), " / ".join(metric_path), obj))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k != "per seed":
                # 'results' is only a wrapper level; leaving it out keeps the metric names short
                csv_rows(v, context, metric_path if k == "results" else metric_path + [k], rows)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            label = None
            if isinstance(item, dict):
                parts = [f"{k}={item[k]}" for k in LABEL_KEYS if isinstance(item.get(k), (str, int))]
                label = ", ".join(parts) if parts else None
            if label:
                csv_rows(item, context + [label], metric_path, rows)
            else:
                csv_rows(item, context, metric_path + [f"[{i}]"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="results", help="folder the problem functions write to (default: results)")
    parser.add_argument("--dst", default="results_summary", help="folder to create (default: results_summary)")
    parser.add_argument("--ddof", type=int, default=1, choices=[0, 1], help="1 = sample std (default), 0 = population std")
    parser.add_argument("--clean", action="store_true", help="delete --dst first")
    args = parser.parse_args()

    if os.path.abspath(args.dst).startswith(os.path.abspath(args.src) + os.sep):
        parser.error("--dst must not be inside --src")
    if args.clean and os.path.isdir(args.dst):
        shutil.rmtree(args.dst)

    # Group the copies of each result file that differ only in their seed
    groups = defaultdict(dict)
    for root, _, files in os.walk(args.src):
        for name in files:
            m = SEED_IN_NAME.search(name)
            if m:
                key = os.path.join(os.path.relpath(root, args.src), SEED_IN_NAME.sub("", name))
                groups[key][int(m.group(1))] = os.path.join(root, name)

    max_seeds = max(len(g) for g in groups.values())
    incomplete, csv_out, unreadable = [], [], []
    for key in sorted(groups):
        seed_files = groups[key]
        data, seeds = [], []
        for s in sorted(seed_files):
            try:
                data.append(load_json_with_retry(seed_files[s]))
                seeds.append(s)
            except OSError as e:
                unreadable.append((seed_files[s], e))   # left out of the mean; listed at the end
        if not data:
            continue
        merged = merge(data, seeds, args.ddof, key)
        if isinstance(merged, dict):
            merged.pop("seed", None)          # compiled files from group_results.py carry their seed
            merged = {"seeds": seeds, "std ddof": args.ddof, **merged}
        if len(seeds) < max_seeds:
            incomplete.append((key, seeds))

        rel_dir, stem = os.path.split(key)
        sub_dir = rel_dir.split(os.sep, 1)[1] if os.sep in rel_dir else ""
        pid = problem_id(stem)
        out_dir = os.path.join(args.dst, pid, sub_dir)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{stem}_mean-std.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=4, ensure_ascii=False)

        rows = []
        csv_rows(merged, [], [], rows)
        source = os.path.join(sub_dir, stem) if sub_dir else stem
        for context, metric, s in rows:
            csv_out.append([pid, source, context, metric, s["mean"], s["std"], s["n"], s["mean ± std"],
                            " ".join(map(str, s["seeds"]))])

    os.makedirs(args.dst, exist_ok=True)
    csv_path = os.path.join(args.dst, "results_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig so Excel shows ±
        writer = csv.writer(f)
        writer.writerow(["problem", "source", "context", "metric", "mean", "std", "n", "mean ± std", "seeds"])
        writer.writerows(csv_out)

    print(f"Summarized {len(groups)} result files ({max_seeds} seeds at most) into {args.dst}/")
    print(f"Wrote {len(csv_out)} metric rows to {csv_path}")
    if incomplete:
        print(f"\n{len(incomplete)} file(s) have fewer than {max_seeds} seeds (n is lower for these):")
        for key, seeds in incomplete[:20]:
            print(f"   {key}  seeds {seeds}")
        if len(incomplete) > 20:
            print(f"   ... and {len(incomplete) - 20} more")
    if unreadable:
        print(f"\n{len(unreadable)} file(s) could not be read and were left out (run again, or make the "
              f"results folder 'Always keep on this device' in OneDrive):")
        for path, error in unreadable:
            print(f"   {path}: {error}")
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings[:20]:
            print("  ", w)


if __name__ == "__main__":
    main()
