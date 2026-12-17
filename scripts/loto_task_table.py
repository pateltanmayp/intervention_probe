"""Dataset size and per-task LOTO performance of train_detector.py runs, averaged over seeds.

Episodes kept are the run's: successes plus failures of kinds not in --drop-kinds (no_event / excluded episodes
are never scored). Per task (= LOTO fold) and pooled over tasks, at +-k s: episode counts tp / tn / fp / fn as
train_detector.outcomes (tp = first alarm within k of t_int, tn = success without an alarm, fn = failure
without an alarm, fp = any other alarm), then accuracy, F1, precision tp/(tp+fp), recall tp/(tp+fn) (as in the
paper), on-time tp/failures, success false-alarm rate, balanced (tn/successes + tp/failures)/2 and the
never-alarm accuracy (= success share of the scored episodes; policy_success_rate = successes / every episode
collected for the task; success_rate_scored = successes / scored episodes). Tasks get paper names (NAMES; task_id
keeps the RoboLab / dataset name). Metrics are computed per seed and averaged over all seeds of all runs given (sd = over
seeds); pooled = counts summed over tasks within a seed. With --calibrate N, the N calibration successes of each
held-out task are counted in the dataset columns but not in the metrics (never_alarm included).

    third_party/RoboLab/.venv/bin/python scripts/loto_task_table.py output/detector/sim9/release_slip \
        output/detector/sim9/release_slip_s2 --out output/detector/sim9/task_table_k1.csv
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

COUNTS = ("tp", "tn", "fp", "fn")


def metrics(c, n_succ, n_fail):
    tp, tn, fp, fn = (c[..., i] for i in range(4))
    n = n_succ + n_fail
    return {"accuracy": (tp + tn) / n, "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1),
            "precision": tp / np.maximum(tp + fp, 1), "recall": tp / np.maximum(tp + fn, 1),
            "on_time": tp / max(n_fail, 1), "success_false_alarm": 1 - tn / max(n_succ, 1),
            "balanced": (tn / max(n_succ, 1) + tp / max(n_fail, 1)) / 2, "never_alarm": n_succ / n + 0 * tp}


# paper names: the two CannedFoodInBinTask collections differ only in the instruction ("specific": "Put the small
# canned tuna in the grey bin"; "default": "Put the canned food in the grey bin"); other tasks drop the Task suffix
NAMES = {"CannedFoodInBinTask": "TunaInBin", "CannedFoodInBinTask_default": "CannedFoodInBin"}
paper_name = lambda t: NAMES.get(t, t.removesuffix("Task"))


def load(runs, data=None):
    """(run args, tasks, per-seed fold results, episodes, rows per episode) of train_detector runs that differ only
    in their seeds."""
    R = [json.loads((Path(r) / "results.json").read_text()) for r in runs]
    a = R[0]["args"]
    for r in R[1:]:
        assert {k: v for k, v in r["args"].items() if k not in ("seeds", "out")} == \
               {k: v for k, v in a.items() if k not in ("seeds", "out")}, "runs have different settings"
    d = np.load(data or a["data"])
    E = json.loads(str(d["episodes"]))
    return a, R[0]["tasks"], [fold for r in R for fold in r["seeds"].values()], E, np.bincount(d["episode"], minlength=len(E))


def task_table(a, tasks, seeds, E, rows, k, report=None):
    """One row per held-out task (in `report`, default all) and a pooled ALL row at +-k s; see the module docstring."""
    key = f"k{float(k):g}"
    kept_kinds = sorted({e["failure_kind"] for e in E if e["outcome"] == "failure"} - set(a["drop_kinds"]))
    shown = [t for t in tasks if not report or t in report or paper_name(t) in report]
    assert not report or len(shown) == len(report), f"--report: unknown task among {report}"
    out = []
    for t in shown + ["ALL"]:
        mine = [i for i, e in enumerate(E) if e["task"] in (shown if t == "ALL" else [t])]   # ALL = the reported tasks
        kept = [i for i in mine if E[i]["outcome"] == "success" or
                (E[i]["outcome"] == "failure" and E[i]["failure_kind"] in kept_kinds)]
        kinds = collections.Counter(E[i]["failure_kind"] for i in kept if E[i]["outcome"] == "failure")
        n_succ = sum(E[i]["outcome"] == "success" for i in kept)
        n_fail = len(kept) - n_succ
        folds = shown if t == "ALL" else [t]
        n_cal = a.get("calibrate", 0) * len(folds)   # --calibrate: successes per held-out task used, not tested
        c = np.array([[sum(s[f][key][q] for f in folds) for q in COUNTS] for s in seeds], float)
        assert np.all(c.sum(1) == len(kept) - n_cal), "episode counts differ from the run's"
        m = metrics(c, n_succ - n_cal, n_fail)
        row = {"task": paper_name(t), "task_id": t, "collected": len(mine),   # every episode run, incl. dropped kinds, excluded, no_event
               "policy_success_rate": n_succ / len(mine),
               "success_rate_scored": n_succ / len(kept),          # successes / (successes + kept-kind failures)
               "episodes": len(kept), "successes": n_succ, "failures": n_fail,
               **{f"fail_{k}": kinds[k] for k in kept_kinds},
               "near_miss_episodes": sum(bool(E[i]["near_miss_steps"]) for i in kept),
               "decision_steps": int(rows[kept].sum()),
               "left_out": len(mine) - len(kept),
               "calibration_successes": n_cal,
               **{q: float(c[:, j].mean()) for j, q in enumerate(COUNTS)}}
        for name, v in m.items():
            row[name], row[name + "_sd"] = float(np.mean(v)), float(np.std(v))
            row[name + "_seeds"] = v
        out.append(row)
    return out, kept_kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--k", default="1")
    ap.add_argument("--data", type=Path, help="default: the run's --data")
    ap.add_argument("--report", nargs="+", help="only these held-out tasks (dataset or paper names) in the rows and "
                    "the pooled ALL row; the models are still the run's (trained on all its other tasks)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    a, tasks, seeds, E, rows = load(args.runs, args.data)
    print(f"{len(seeds)} seeds; data {a['data']}; dropped kinds {a['drop_kinds']}; features {a['features']}; "
          f"ensemble {a['ensemble']}; norm {a['norm']}; +-{args.k} s")
    out, kept_kinds = task_table(a, tasks, seeds, E, rows, args.k, args.report)
    out = [{k: v for k, v in r.items() if not k.endswith("_seeds")} for r in out]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    hdr = f"{'task':20s} {'coll':>5s} {'SRall':>5s} {'SRkpt':>5s} {'eps':>5s} {'succ':>5s} {'fail':>5s} " + " ".join(f"{k[:5]:>5s}" for k in kept_kinds) + \
          f" {'steps':>6s} |  {'acc':>11s} {'F1':>11s} {'prec':>5s} {'rec':>5s} {'ontm':>5s} {'bal':>5s} {'never':>5s} {'sFA':>5s}"
    print(hdr)
    for r in out:
        print(f"{r['task']:20s} {r['collected']:5d} {r['policy_success_rate']:5.2f} {r['success_rate_scored']:5.2f} {r['episodes']:5d} {r['successes']:5d} {r['failures']:5d} " +
              " ".join(f"{r['fail_' + k]:5d}" for k in kept_kinds) + f" {r['decision_steps']:6d} | "
              f"{r['accuracy']:.3f}±{r['accuracy_sd']:.3f} {r['f1']:.3f}±{r['f1_sd']:.3f} {r['precision']:.3f} {r['recall']:.3f} "
              f"{r['on_time']:.3f} {r['balanced']:.3f} {r['never_alarm']:.3f} {r['success_false_alarm']:.3f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
