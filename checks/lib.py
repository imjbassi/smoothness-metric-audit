"""Shared helpers. Everything here is written from scratch; scipy is used only
for ranks. Quaternions are xyzw as in robosuite."""
import ctypes
import os
import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(CR, "sma", "results")

_lib = ctypes.CDLL(os.path.join(HERE, "tedlib.so"))
_dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_lp = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_lib.ted_batch.argtypes = [_dp, ctypes.c_int, _lp, ctypes.c_int, _ip, _lp,
                           ctypes.c_double, ctypes.c_int, ctypes.c_int,
                           ctypes.c_double, ctypes.c_int, _dp, _dp]
_lib.ted_envelope.argtypes = [_dp, ctypes.c_int, ctypes.c_int, _ip, ctypes.c_int,
                              ctypes.c_double, ctypes.c_int, ctypes.c_int,
                              ctypes.c_double, _dp]
_lib.ted_exact.restype = ctypes.c_double
_lib.ted_exact.argtypes = [_dp, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                           ctypes.POINTER(ctypes.c_int)]


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, name):
        z = np.load(os.path.join(HERE, f"raw_{name}.npz"))
        self.name = name
        self.pos = z["robot0_eef_pos"]
        self.q = z["robot0_eef_quat"]
        self.grip = z["robot0_gripper_qpos"]
        self.wvel = z["robot0_eef_vel_ang"]
        self.vvel = z["robot0_eef_vel_lin"]
        self.jpos = z["robot0_joint_pos"]
        self.jvel = z["robot0_joint_vel"]
        self.obj = z["object"]
        self.act = z["actions"]
        self.demo = z["demo"]
        self.h5order = z["h5order"]
        self.T = z["len"]
        self.off = np.concatenate([[0], np.cumsum(self.T)]).astype(np.int64)
        self.N = len(self.T)
        self.success = (z["rlast"] > 0).astype(int)
        self.success_any = (z["rany"] > 0).astype(int)
        self.z = z
        self.roll = np.repeat(np.arange(self.N), self.T)
        # rows that have a predecessor in the same rollout
        self.has_prev = np.ones(len(self.roll), bool)
        self.has_prev[self.off[:-1]] = False
        self.segs, self.segoff = segments_all(self)

    def sl(self, i):
        return slice(self.off[i], self.off[i + 1])


def width(grip):
    return np.abs(grip[:, 0] - grip[:, 1])


def seg_from_closed(closed):
    """(start,end) pairs of constant runs of a boolean vector"""
    c = np.asarray(closed).astype(int)
    ch = np.flatnonzero(c[1:] != c[:-1]) + 1
    b = np.concatenate([[0], ch, [len(c)]])
    return np.stack([b[:-1], b[1:]], 1).astype(np.int32)


def segments_all(D, rule="midpoint", thr=None):
    out, off = [], [0]
    w_all = width(D.grip)
    for i in range(D.N):
        s = D.sl(i)
        w = w_all[s]
        if rule == "midpoint":
            c = w < 0.5 * (w.max() + w.min())
        elif rule == "fixed":
            c = w < thr
        elif rule == "none":
            c = np.zeros(len(w), bool)
        elif rule == "command":
            c = D.act[s][:, 6] > 0
        else:
            raise ValueError(rule)
        g = seg_from_closed(c)
        out.append(g)
        off.append(off[-1] + len(g))
    return np.concatenate(out).astype(np.int32).copy(), np.array(off, np.int64)


# ------------------------------------------------------------- rotations
def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(np.broadcast_to(a, np.broadcast(a, b).shape), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.broadcast_to(b, np.broadcast(a, b).shape), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotvec_from(q):
    """rotation vector of the quaternion as given, with NO choice of sign:
    angle = 2 atan2(|v|, w) lies in [0, 2 pi]."""
    v = q[..., :3]
    s = np.linalg.norm(v, axis=-1)
    ang = 2 * np.arctan2(s, q[..., 3])
    k = np.where(s > 1e-12, ang / np.where(s > 1e-12, s, 1), 2.0)
    return v * k[..., None]


def rotvec_principal(q):
    """what scipy returns: the shorter of the two equal rotation vectors"""
    sg = np.where(q[..., 3:4] < 0, -1.0, 1.0)
    return rotvec_from(q * sg)


def continuous_quat(q, off):
    """flip signs so that consecutive quaternions in a rollout are close"""
    q = q.copy()
    d = (q[1:] * q[:-1]).sum(1)
    s = np.where(d < 0, -1.0, 1.0)
    s = np.concatenate([[1.0], s])
    s[off[:-1]] = 1.0
    # cumulative product inside each rollout
    neg = (s < 0).astype(int)
    c = np.cumsum(neg)
    roll = np.repeat(np.arange(len(off) - 1), np.diff(off))
    base = c[off[:-1]] - neg[off[:-1]]
    par = (c - base[roll]) % 2
    return q * np.where(par == 1, -1.0, 1.0)[:, None]


def matrix(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def geo(a, b):
    """rotation angle between unit quaternions a and b"""
    d = np.abs((a * b).sum(-1))
    v = qmul(qconj(a), b)
    return 2 * np.arctan2(np.linalg.norm(v[..., :3], axis=-1), d)


# ------------------------------------------------------------------ score
def ted_batch(D, Z, segs=None, segoff=None, r=0.2, k0=10, mref=20, lam=0.1,
              radius=1, steps=False):
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    if segs is None:
        segs, segoff = D.segs, D.segoff
    score = np.empty(D.N)
    res = np.empty(len(Z))
    _lib.ted_batch(Z, Z.shape[1], D.off, D.N, np.ascontiguousarray(segs), segoff,
                   r, k0, mref, lam, radius, score, res)
    return (score, res) if steps else score


# ------------------------------------------------------------------ stats
def auroc(y, badness):
    """P(success has the lower badness), ties count one half"""
    y = np.asarray(y).astype(bool)
    r = rankdata(-np.asarray(badness))
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_iid(y, s, B=2000, seed=1):
    g = np.random.default_rng(seed)
    n = len(y)
    out = []
    for _ in range(B):
        i = g.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        out.append(auroc(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def boot_cluster(y, s, cl, B=2000, seed=1):
    g = np.random.default_rng(seed)
    u = np.unique(cl)
    rows = [np.flatnonzero(cl == c) for c in u]
    out = []
    for _ in range(B):
        i = np.concatenate([rows[k] for k in g.integers(0, len(u), len(u))])
        if y[i].min() == y[i].max():
            continue
        out.append(auroc(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def within(y, s, cl, mincount=1):
    """pair-weighted AUROC using only pairs from the same checkpoint"""
    num = den = 0.0
    for c in np.unique(cl):
        m = cl == c
        a, b = y[m].sum(), (1 - y[m]).sum()
        if a < mincount or b < mincount:
            continue
        num += auroc(y[m], s[m]) * a * b
        den += a * b
    return num / den


_lib.rinse_batch.argtypes = [_dp, _dp, _lp, ctypes.c_int, _ip, _lp,
                             ctypes.c_double, ctypes.c_int, ctypes.c_double,
                             ctypes.c_int, ctypes.c_double, _dp]
_lib.ted_batch_exact.argtypes = [_dp, ctypes.c_int, _lp, ctypes.c_int, _ip, _lp,
                                 ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_double, _dp]


def rinse(D, q, segs=None, segoff=None, win=4, wori=0.25, mode=0, budget=0.005, r=0.2):
    if segs is None:
        segs, segoff = D.segs, D.segoff
    out = np.empty(D.N)
    _lib.rinse_batch(np.ascontiguousarray(D.pos), np.ascontiguousarray(q), D.off, D.N,
                     np.ascontiguousarray(segs), segoff, r, win, wori, mode, budget, out)
    return out


def ted_exact(D, Z, segs=None, segoff=None, r=0.2, k0=10, mref=20, lam=0.1):
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    if segs is None:
        segs, segoff = D.segs, D.segoff
    out = np.empty(D.N)
    _lib.ted_batch_exact(Z, Z.shape[1], D.off, D.N, np.ascontiguousarray(segs), segoff,
                         r, k0, mref, lam, out)
    return out


def segs_from_flags(D, flag):
    """contact segments from a per-frame boolean"""
    out, off = [], [0]
    for i in range(D.N):
        g = seg_from_closed(flag[D.sl(i)])
        out.append(g)
        off.append(off[-1] + len(g))
    return np.concatenate(out).astype(np.int32).copy(), np.array(off, np.int64)


_lib.rinse_env_batch.argtypes = [_dp, _dp, _dp, _lp, ctypes.c_int, _ip, _lp,
                                 ctypes.c_int, ctypes.c_double, _dp]


def rinse_env(D, env, q, segs=None, segoff=None, win=4, wori=0.25):
    if segs is None:
        segs, segoff = D.segs, D.segoff
    out = np.empty(D.N)
    _lib.rinse_env_batch(np.ascontiguousarray(D.pos), np.ascontiguousarray(env),
                         np.ascontiguousarray(q), D.off, D.N, np.ascontiguousarray(segs),
                         segoff, win, wori, out)
    return out
