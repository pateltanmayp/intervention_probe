"""Per-seed real-robot metrics at k = 1 s and warning lead times (t_fail - first alarm) behind the paper's numbers:
mean and sd over the 6 seeds of accuracy, F1, precision, recall, on-time, success false alarms, the share of failures
warned >= 1, 2, 3 s ahead and the median lead. Recovered from the session scratchpad (real_sd.py).

    third_party/RoboLab/.venv/bin/python scripts/real_lead_times.py
"""
import csv, json, sys
import numpy as np
sys.path.insert(0, "scripts")
from train_detector import FPS
runs = ["output/detector/real_cup3/nonear_ks", "output/detector/real_cup3/nonear_ks_s2"]
E = json.loads(str(np.load("data/real_cup3_nonear.npz")["episodes"]))
t_fail = {e["run"]: e["failure_step"] for e in E if e["outcome"] == "failure"}
M, F = {}, {}
for r in runs:
    R = json.load(open(f"{r}/results.json"))
    for s, folds in R["seeds"].items():
        c = np.array([[folds[f]["k1"][q] for q in ("tp", "tn", "fp", "fn")] for f in folds], float)
        F[s] = [(x[0] + x[1]) / x.sum() for x in c] , [2*x[0]/(2*x[0]+x[2]+x[3]) for x in c]
        tp, tn, fp, fn = c.sum(0)
        n_s = sum(e["outcome"] == "success" for e in E); n_f = len(E) - n_s
        M[s] = dict(acc=(tp+tn)/(tp+tn+fp+fn), f1=2*tp/(2*tp+fp+fn), prec=tp/(tp+fp), rec=tp/(tp+fn),
                    on_time=tp/n_f, succ_fa=1-tn/n_s)
    for row in csv.DictReader(open(f"{r}/per_episode.csv")):
        if row["metric"] == "k1" and row["failure_kind"]:
            a = int(row["alarm_step"])
            M[row["seed"]].setdefault("lead", []).append((t_fail[row["run"]] - a) / FPS if a >= 0 else -np.inf)
for s in M:
    L = np.array(M[s].pop("lead"))
    M[s].update(ge1=(L >= 1).mean(), ge2=(L >= 2).mean(), ge3=(L >= 3).mean(), med=np.median(L), n_fail=len(L))
print("n episodes", len(E), "seeds", list(M))
for k in M["42"]:
    v = np.array([M[s][k] for s in M])
    print(f"{k:8s} mean {v.mean():.4f}  sd {v.std():.4f}  sd(ddof1) {v.std(ddof=1):.4f}  min {v.min():.4f} max {v.max():.4f}")
acc = np.concatenate([F[s][0] for s in F]); f1 = np.concatenate([F[s][1] for s in F])
print(f"over 30 seed-folds: acc sd {acc.std():.3f}, F1 sd {f1.std():.3f}; fold means then sd over 5 folds:",
      np.std(np.mean([F[s][0] for s in F], 0)).round(3), np.std(np.mean([F[s][1] for s in F], 0)).round(3))
