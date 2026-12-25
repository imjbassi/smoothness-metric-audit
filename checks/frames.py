"""The paper's formula, unchanged, on the same motion written in other fixed
reference axes.  A smoothness score should not care.  Position is kept in the
original axes (its residual does not depend on them), so only the rotation
vector changes.  World-side change: q' = g q.  Tool-side change: q' = q h."""
import numpy as np
from lib import *

D = Data("mg")
H = Data("mh")
y = D.success
op = H.demo // 50
tier = np.array([2, 0, 1, 2, 0, 1])[op]
bw = tier != 1
yy = (tier[bw] == 2).astype(int)


def flips(rv, D):
    st = np.zeros(len(rv))
    st[1:] = np.linalg.norm(rv[1:] - rv[:-1], axis=1)
    st[~D.has_prev] = 0
    return np.bincount(D.roll, st > np.pi, minlength=D.N)


def axis(v, deg):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    a = np.radians(deg) / 2
    return np.concatenate([v * np.sin(a), [np.cos(a)]])


def run(label, g=None, h=None):
    out = []
    for X in (D, H):
        q = unit(X.q)
        if g is not None:
            q = qmul(np.broadcast_to(g, q.shape), q)
        if h is not None:
            q = qmul(q, np.broadcast_to(h, q.shape))
        rv = rotvec_principal(q)
        s = ted_batch(X, np.hstack([X.pos, 0.25 * rv]))
        out.append((s, flips(rv, X)))
    (sm, fm), (sh, fh) = out
    a = auroc(y, sm)
    af = auroc(y, fm) if fm.std() > 0 else np.nan
    b = auroc(yy, sh[bw])
    rT = np.corrcoef(sh, H.T)[0, 1]
    top = np.argsort(sm, kind="stable")[:1950]
    print(f"{label:34s} mg AUROC {a:.3f}  flips/rollout {fm.mean():5.2f}  flip-count AUROC {af:.3f}  kept succ {y[top].sum():3d}  mean {sm.mean():.4f}"
          f" | mh AUROC {b:.3f}  flips {fh.mean():5.2f}  corr T {rT:+.2f}  mean {sh.mean():.4f}")
    return a, fm.mean(), af, b, fh.mean()


print("world turned about the vertical (same gravity, robot facing another way)")
for d in [0, 15, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330, 345]:
    run(f"  world z {d:3d} deg", g=axis([0, 0, 1], d))
print("other tool conventions (same world axes)")
run("  tool x 180 (fingers-up axis)", h=axis([1, 0, 0], 180))
run("  tool y 180", h=axis([0, 1, 0], 180))
run("  tool z  90", h=axis([0, 0, 1], 90))
run("  tool z 180", h=axis([0, 0, 1], 180))
run("  tool z -90", h=axis([0, 0, 1], -90))
run("  tool z  45", h=axis([0, 0, 1], 45))
print("random fixed world axes")
rng = np.random.default_rng(7)
R = []
for i in range(40):
    g = unit(rng.normal(size=4))
    R.append(run(f"  random {i:2d}", g=g))
R = np.array(R)
print("random axes: mg AUROC range %.3f to %.3f, median %.3f; corr(mg AUROC, flip-count AUROC) %.3f" %
      (R[:, 0].min(), R[:, 0].max(), np.median(R[:, 0]), np.corrcoef(R[:, 0], R[:, 2])[0, 1]))
print("mh AUROC range %.3f to %.3f, median %.3f" % (R[:, 3].min(), R[:, 3].max(), np.median(R[:, 3])))
few = R[:, 1] < 0.1
print("frames with <0.1 flips per mg rollout:", few.sum(), "AUROC", np.round(np.sort(R[few, 0]), 3))
