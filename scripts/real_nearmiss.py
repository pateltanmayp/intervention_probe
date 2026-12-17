"""Copy of a cup labels file with every success whose hand comes within half the plate-centre distance (22 cm) of the
pink centre, between the final grasp and the release, set to kind near_miss (build_real_dataset.py leaves those out).
This made labels/cup_in_plate_plates_farther_apart_full_nonear.json, the 287-episode real set in the paper (31 near
misses). Recovered from the session scratchpad (cup3/nearmiss.py).

    third_party/RoboLab/.venv/bin/python scripts/real_nearmiss.py labels/cup_in_plate_plates_farther_apart_full.json \
        labels/cup_in_plate_plates_farther_apart_full_nonear.json
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from real_labels import executed, releases, OPEN
from cup_labels import SCENES
ROOT = Path(__file__).resolve().parent.parent
sc = SCENES["cup_in_plate_plates_farther_apart"]; G, P = np.array(sc["gray"]), np.array(sc["pink"]); HALF_D = np.linalg.norm(G - P) / 2
L = json.load(open(sys.argv[1])); out = []
for e, v in L.items():
    if v["kind"] != "success": continue
    t, p, g = executed(np.load(ROOT / f"data/real/cup_in_plate_plates_farther_apart_full/{e}/episode_{e}_policy_features.npz"))
    r = releases(t, g)[-1]; c = max(i for i in range(r) if g[i] < OPEN) + 1
    if (np.linalg.norm(p[c:r + 1, :2] - P, axis=1) < HALF_D).any(): v["kind"] = "near_miss"; out.append(e[9:])
json.dump(L, open(sys.argv[2], "w"), indent=1); print(len(out), "successes set to near_miss:", out)
