"""Evaluate the authors' final policies and compare with the "Sim" columns of Tables III and IV."""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from glob import glob

import numpy as np

from metrics import episode

# method: (folder, order, reward mean, reward std, distance or grasp success, continuity cost)
PAPER = {
    "reacher": {
        "CDR-NLT": ("continual", "NLT", -140.59, 15.21, 0.06, 0.00),
        "CDR-TLN": ("continual", "TLN", -140.37, 15.15, 0.06, 0.00),
        "CDRO-NLT": ("continual_online", "NLT", -128.82, 4.88, 0.02, 0.00),
        "CDRO-TLN": ("continual_online", "TLN", -130.97, 4.26, 0.03, 0.00),
        "FT-NLT": ("finetuning", "NLT", -119.57, 0.29, 0.00, 0.01),
        "FT-TLN": ("finetuning", "TLN", -121.86, 1.09, 0.01, 0.00),
        "Ideal": ("ideal", "", -119.27, 0.38, 0.00, 0.01),
        "Randomized": ("randomized", "", -129.16, 1.94, 0.02, 0.00)},
    "grasper": {
        "CDR-NLT": ("continual", "NLT", -25.84, 15.10, 0.40, 0.06),
        "CDR-TLN": ("continual", "TLN", -27.63, 20.25, 0.40, 0.08),
        "CDRO-NLT": ("continual_online", "NLT", -12.74, 6.34, 0.78, 0.05),
        "CDRO-TLN": ("continual_online", "TLN", -44.81, 32.47, 0.23, 0.08),
        "FT-NLT": ("finetuning", "NLT", -12.96, 5.99, 0.59, 0.07),
        "FT-TLN": ("finetuning", "TLN", -42.88, 35.37, 0.33, 0.08),
        "Ideal": ("ideal", "", -12.43, 7.69, 0.77, 0.06),
        "Randomized": ("randomized", "", -28.42, 6.00, 0.20, 0.04)}}
SEEDS = {"reacher": 10, "grasper": 5}  # seeds behind each mean of the paper
SECOND = {"reacher": "distance", "grasper": "grasp"}
# tolerances: reward floor, second metric, continuity
TOLERANCE = {"reacher": (1.5, 0.01, 0.01), "grasper": (2.0, 0.10, 0.02)}


def final_model(task, method, run):
    """Last policy of the training sequence (NLT ends with torque, TLN with noise)."""
    folder, order = PAPER[task][method][:2]
    root = "experiments/{}/experiment/{}/run{}".format(task, folder, run)
    if order:
        flags = "RT1_RN0_RL0" if order == "NLT" else "RT0_RN1_RL0"
        level = "/EL5000" if task == "grasper" else ""
        name = "{}/{}/Model/model_*_{}_S*_PM1--000".format(level, order, flags)
    else:
        name = "/Model/model_*_PM1--{}".format("002" if task == "reacher" else "003")
    found = glob(root + name + "/rl_model_*_steps.zip")
    if len(found) != 1:
        raise RuntimeError("expected one model, found {}".format(found))
    return found[0]


def rollout(task, model, target, headless, limit):
    """One policy in a fresh simulator; the whole process group is stopped afterwards."""
    command = [sys.executable, "docker/demo/record_rollout.py", "--task", task, "--model", model, "--out", target]
    with open(target[:-4] + ".log", "w") as log:
        process = subprocess.Popen(command + (["--headless"] if headless else []),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=limit)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def summarize(task, values):
    """Print our rows next to the paper; return the numbers of complete rows and of those inside the tolerance.

    A row is judged only if all seeds of the paper were run.
    """
    inside = complete = 0
    print("\n{:<11}{:>3} {:>18} {:>17} {:>15} {:>15}  ok".format(
        task, "n", "reward", "paper", SECOND[task] + "/paper", "contin./paper"))
    for method, runs in values.items():
        paper = PAPER[task][method][2:]
        ours = np.array(runs)
        mean = ours.mean(axis=0)
        std = ours.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(3)
        floor, second, cont = TOLERANCE[task]
        good = (abs(mean[0] - paper[0]) <= max(floor, 0.5 * paper[1])
                and abs(mean[1] - paper[2]) <= second and abs(mean[2] - paper[3]) <= cont)
        judged = len(runs) == SEEDS[task]
        complete += judged
        inside += good and judged
        spread = "{:6.2f}".format(std[0]) if len(runs) > 1 else "     -"
        print("{:<11}{:>3} {:>9.2f} +-{} {:>8.2f} +-{:>5.2f} {:>8.3f}/{:.2f} {:>9.3f}/{:.2f}  {}".format(
            method, len(runs), mean[0], spread, paper[0], paper[1], mean[1], paper[2], mean[2], paper[3],
            ("yes" if good else "NO") if judged else "not judged"))
    if complete < len(values):
        print("not judged: the paper gives the mean of {} seeds, and one seed can be far from it.".format(SEEDS[task]))
    return complete, inside


def ordered(task, values):
    """Ordering between the methods that the paper describes, on the means over the seeds."""
    reward, second = ({m: np.mean(r, axis=0)[i] for m, r in values.items()} for i in (0, 1))
    if task == "reacher":
        groups = (("Ideal", "FT-NLT", "FT-TLN"), ("Randomized", "CDRO-NLT", "CDRO-TLN"), ("CDR-NLT", "CDR-TLN"))
        return all(min(reward[m] for m in high) > max(reward[m] for m in low)
                   for high, low in zip(groups, groups[1:]))
    best = {"Ideal", "CDRO-NLT", "FT-NLT"}
    return (all(set(sorted(v, key=v.get)[-3:]) == best for v in (reward, second))
            and second["CDRO-NLT"] > second["CDRO-TLN"] and second["FT-NLT"] > second["FT-TLN"]
            and "Randomized" in sorted(second, key=second.get)[:2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["demo", "all"], default="demo")
    parser.add_argument("--tasks", nargs="+", default=["reacher", "grasper"])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--runs", nargs="+", type=int)
    parser.add_argument("--out", default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per policy")
    parser.add_argument("--budget", type=int, default=3300, help="start no policy after this many seconds")
    args = parser.parse_args()
    out = args.out or tempfile.mkdtemp()
    start, errors, pending, results = time.time(), 0, 0, {}

    for task in args.tasks:
        methods = args.methods or (["Ideal", "Randomized", "CDRO-NLT"] if args.set == "demo" else list(PAPER[task]))
        runs = args.runs or ([1] if args.set == "demo" else range(1, SEEDS[task] + 1))
        results[task] = {}
        for run in runs:
            for method in methods:
                target = "{}/{}_{}_run{}.npz".format(out, task, method, run)
                if not os.path.exists(target):
                    if time.time() - start > args.budget:
                        pending += 1
                        continue
                    code = rollout(task, final_model(task, method, run), target, args.headless, args.timeout)
                    if code or not os.path.exists(target):
                        errors += 1
                        print("ERROR {} code {}".format(target, code))
                        continue
                values, data = episode(target, task)
                row = [values[k].mean() for k in ("reward", SECOND[task], "continuity")]
                results[task].setdefault(method, []).append(row)
                print(json.dumps({
                    "task": task, "method": method, "run": run, "reward": round(row[0], 3),
                    "env_std": round(values["reward"].std(), 4), "author_reward": round(float(data["author_reward"]), 3),
                    SECOND[task]: round(row[1], 4), "continuity": round(row[2], 4),
                    "failed": round(values["failed"].mean(), 2), "seconds": round(float(data["seconds"]), 1)}))
    if pending:
        print("{} policies pending: run the same command again with the same --out".format(pending))
        return 0 if not errors else 1
    rows = {task: summarize(task, values) for task, values in results.items()}
    complete, inside = ({task: row[i] for task, row in rows.items()} for i in (0, 1))
    if args.set == "all" and not args.methods:
        needed = {"reacher": 7, "grasper": 6}
        order = {task: ordered(task, values) for task, values in results.items()}
        print("rows inside the tolerance: {}, ordering as in the paper: {}".format(inside, order))
        passed = not errors and all(order[t] and inside[t] >= needed[t] for t in results)
        checked = "ordering of the methods, and rows inside the tolerance (at least {})".format(
            {task: needed[task] for task in results})
    elif all(complete[task] == len(results[task]) for task in results):
        passed = not errors and inside == complete
        checked = "all selected rows, with all seeds, inside the tolerance"
    else:
        # a single seed is not comparable with the table: only check that the reacher reaches its target
        passed = not errors and all(r[1] < 0.15 for runs in results.get("reacher", {}).values() for r in runs)
        checked = "all policies ran, and every reacher policy stays within 0.15 m of its target; not Tables III and IV"
    print("[demo] RESULT: {} (checked: {})".format("PASS" if passed else "FAIL", checked))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
