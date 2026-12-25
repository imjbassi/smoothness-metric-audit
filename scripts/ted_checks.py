"""How TED's detection results depend on the rotation fix and on the contact
rule, which the rinse paper does not specify.

    python scripts/ted_checks.py --can-mg F --can-mh F --square-mh F --lift-mg F

Prints, for the released rotation-vector version, the corrected version,
positions only, and fixed gripper-width thresholds: AUROC against success on
can/mg (pooled, within checkpoint, successes in the kept half) and lift/mg,
and better-vs-worse AUROC plus correlation with episode length on can/mh and
square/mh (full set and tightest duration band).
"""
import argparse, os, sys
from multiprocessing import Pool
import h5py, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import ted, ted_rotvec  # noqa: E402

THRESH = [0.04, 0.05, 0.06, 0.07]


def one(job):
    k, p, q, g, s = job
    row = {"demo": k, "i": int(k.split("_")[1]), "T": len(p), "success": s,
           "rotvec (released)": ted_rotvec(p, q, g), "corrected": ted(p, q, g),
           "positions only": ted(p, q, g, w_ori=0.0)}
    row.update({f"width < {t:.2f} m": ted(p, q, g, thresh=t) for t in THRESH})
    return row


def load(path, tiers=False):
    jobs, skill = [], {}
    with h5py.File(path, "r") as f:
        for k in f["data"]:
            o = f[f"data/{k}/obs"]
            jobs.append((k, o["robot0_eef_pos"][:], o["robot0_eef_quat"][:],
                         o["robot0_gripper_qpos"][:],
                         float(f[f"data/{k}/rewards"][-1] > 0)))
        if tiers:
            for name, v in (("worse", 0), ("okay", 1), ("better", 2)):
                skill.update({d.decode(): v for d in f[f"mask/{name}"][:]})
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        d = pd.DataFrame(pool.map(one, jobs, chunksize=8))
    if tiers:
        d["skill"] = d.demo.map(skill)
    return d


def variants(d):
    return [c for c in d if c not in ("demo", "i", "T", "success", "skill", "ckpt")]


def mg(name, d):
    print(f"\n{name}: AUROC vs success, within checkpoint, successes in kept half")
    d = d.sort_values("i").reset_index(drop=True)
    d["ckpt"] = np.arange(len(d)) // 300
    for v in variants(d):
        w, n = [], []
        for _, g in d.groupby("ckpt"):
            s = g.success.sum()
            if min(s, len(g) - s) >= 20:
                w.append(auc(g.success, -g[v]))
                n.append(s * (len(g) - s))
        kept = int(d.nsmallest(len(d) // 2, v).success.sum())
        print(f"  {v:18s} {auc(d.success, -d[v]):.3f}  "
              f"{np.average(w, weights=n):.3f}  {kept}")


def mh(name, d, band):
    print(f"\n{name}: better vs worse, full set, T in {band}, corr with T (all)")
    bw = d[d.skill != 1]
    t = bw[bw["T"].between(*band)]
    for v in variants(d):
        print(f"  {v:18s} {auc(bw.skill == 2, -bw[v]):.3f}  "
              f"{auc(t.skill == 2, -t[v]):.3f}  "
              f"{np.corrcoef(d[v], d['T'])[0, 1]:+.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("can-mg", "can-mh", "square-mh", "lift-mg"):
        p.add_argument("--" + a)
    a = p.parse_args()
    if a.can_mg:
        mg("can/mg", load(a.can_mg))
    if a.lift_mg:
        mg("lift/mg", load(a.lift_mg))
    if a.can_mh:
        mh("can/mh", load(a.can_mh, True), (140, 175))
    if a.square_mh:
        mh("square/mh", load(a.square_mh, True), (200, 240))
