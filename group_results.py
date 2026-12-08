"""Compile every result JSON into one complete result file per problem, kept separate by seed.

    results_by_problem/1.1/1.1_seed42_results.json
    results_by_problem/3.2.1/3.2.1_seed42_results.json
    ...

Each compiled file holds every result file of that problem and seed. The folder path below
the top-level ProblemX_Y folder, then the part of the file name after the problem number,
become nested keys, so nothing overwrites anything else:

    results/Problem3_2/PCA/d2/Same-City/amhst/3.2.1_amhst_seed42_results.json
 -> results_by_problem/3.2.1/3.2.1_seed42_results.json
        {"problem": "3.2.1", "seed": 42,
         "results": {"PCA": {"d2": {"Same-City": {"amhst": <contents of that file>}}}}}

A problem that has only one result file (1.1, 1.2, 2.x) keeps that file's contents as
"results". The problem number comes from the start of each file name (1.1, 1.2, 2.1, ...,
3.1.1, 3.2.3, 4.1, 5.2); the two Problem 3 extras are "3_recon-vs-d" and "3_tsne".

The original results/ folder is only read, never changed, so this is safe to run while
another seed is still writing into it. Run it again at any time to refresh the files.

The compiled files can be averaged across seeds with
    python aggregate_seeds.py --src results_by_problem
which then writes one mean +/- std file per problem.

Usage:
    python group_results.py                       # results/ -> results_by_problem/
    python group_results.py --src results --dst results_by_problem --clean
"""
import argparse
import json
import os
import re
import shutil
import time
from collections import defaultdict

SEED_PATTERN = re.compile(r"_seed\(?(\d+)\)?_results\.json$")


def load_json_with_retry(path, attempts=4, wait=3.0):
    """The project lives in OneDrive: a file that is only stored online is downloaded when it is
    first opened, and that can time out (WinError 426). Retry a few times before giving up."""
    for attempt in range(1, attempts + 1):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(wait * attempt)


def problem_id(file_name):
    """'3.2.1_amhst_seed42_results.json' -> '3.2.1';  '3_tsne_Sky-Condition_seed42...' -> '3_tsne'."""
    parts = file_name.split("_")
    if parts[0] == "3" and len(parts) > 1:       # Problem 3 extras: 3_recon-vs-d, 3_tsne
        return f"3_{parts[1]}"
    return parts[0]


def key_path(sub_dir, file_name, pid):
    """Nested keys for one file: its folders below ProblemX_Y, then the rest of its name.
    'PCA/d2/Same-City/amhst' + '3.2.1_amhst_seed42_results.json' -> ['PCA','d2','Same-City','amhst']"""
    keys = [p for p in sub_dir.split(os.sep) if p] if sub_dir else []
    stem = SEED_PATTERN.sub("", file_name)
    rest = stem[len(pid):].lstrip("_") if stem.startswith(pid) else stem
    if rest and (not keys or keys[-1].lower() != rest.lower()):
        keys.append(rest)                        # e.g. the city in '3.1.1_amhst', or the task name
    return keys


def insert(tree, keys, value):
    """Put value at tree[k0][k1]...; returns False if that spot is already taken."""
    node = tree
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict) or "__file__" in node:
            return False
    if keys[-1] in node:
        return False
    node[keys[-1]] = value
    return True


def find_result_files(src):
    for root, _, files in os.walk(src):
        for name in files:
            if name.endswith("_results.json"):
                yield root, name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="results", help="folder the problem functions write to (default: results)")
    parser.add_argument("--dst", default="results_by_problem", help="folder to create (default: results_by_problem)")
    parser.add_argument("--clean", action="store_true", help="delete --dst first, so files from older runs don't linger")
    args = parser.parse_args()

    if os.path.abspath(args.dst).startswith(os.path.abspath(args.src) + os.sep):
        parser.error("--dst must not be inside --src")
    if args.clean and os.path.isdir(args.dst):
        # Delete the files only and leave the folders: Windows refuses to remove a folder that is open
        # in Explorer/VS Code or being synced by OneDrive. Empty folders are reused when writing.
        for root, _, files in os.walk(args.dst):
            for f in files:
                try:
                    os.remove(os.path.join(root, f))
                except OSError as e:
                    print(f"Could not delete {os.path.join(root, f)} ({e}); it will be overwritten")

    # (problem, seed) -> list of (nested keys, path)
    groups, skipped = defaultdict(list), []
    for root, name in find_result_files(args.src):
        seed = SEED_PATTERN.search(name)
        if seed is None:
            skipped.append(os.path.join(root, name))
            continue
        rel_dir = os.path.relpath(root, args.src)
        sub_dir = rel_dir.split(os.sep, 1)[1] if os.sep in rel_dir else ""   # below ProblemX_Y
        pid = problem_id(name)
        groups[(pid, int(seed.group(1)))].append((key_path(sub_dir, name, pid), os.path.join(root, name)))

    counts, failed, clashes = {}, [], []
    for (pid, seed), entries in sorted(groups.items()):
        entries.sort(key=lambda e: [k.zfill(4) if k.lstrip("d").isdigit() else k for k in e[0]])
        loaded = []
        for keys, path in entries:
            try:
                loaded.append((keys, path, load_json_with_retry(path)))
            except OSError as e:
                failed.append((path, e))

        if len(loaded) == 1 and not loaded[0][0]:
            results = loaded[0][2]                       # single-file problem: keep it as it is
        else:
            results = {}
            for keys, path, data in loaded:
                if not keys or not insert(results, keys, data):
                    flat = os.path.relpath(path, args.src).replace(os.sep, "/")
                    results[flat] = data                 # never lose a file; listed at the end
                    clashes.append(path)

        out_dir = os.path.join(args.dst, pid)
        os.makedirs(out_dir, exist_ok=True)
        compiled = {"problem": pid, "seed": seed, "results": results}
        with open(os.path.join(out_dir, f"{pid}_seed{seed}_results.json"), "w", encoding="utf-8") as f:
            json.dump(compiled, f, indent=4, ensure_ascii=False)
        counts[(pid, seed)] = len(loaded)

    seeds = sorted({s for _, s in counts})
    print(f"Compiled {sum(counts.values())} result files into {len(counts)} files in {args.dst}/")
    print("files per problem".ljust(20) + "".join(f"seed{s}".rjust(10) for s in seeds))
    for pid in sorted({p for p, _ in counts}):
        print(pid.ljust(20) + "".join(str(counts.get((pid, s), 0)).rjust(10) for s in seeds))
    if skipped:
        print(f"\nSkipped {len(skipped)} file(s) with no seed in the name:")
        for path in skipped:
            print("  ", path)
    if clashes:
        print(f"\n{len(clashes)} file(s) were stored under their full path because their nested key was taken:")
        for path in clashes:
            print("  ", path)
    if failed:
        print(f"\n{len(failed)} file(s) could not be read and were left out (run again, or make the results "
              f"folder 'Always keep on this device' in OneDrive):")
        for path, error in failed:
            print(f"   {path}: {error}")


if __name__ == "__main__":
    main()
