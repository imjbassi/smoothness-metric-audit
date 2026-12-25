"""Copy the raw arrays I need out of the two hdf5 files (opened read-only)
into npz files in my own folder. Nothing is computed here."""
import os
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = {
    "mg": "/root/data/can/mg/low_dim_sparse_v141.hdf5",
    "mh": "/root/data/can/mh/low_dim_v141.hdf5",
}
OBS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
       "robot0_eef_vel_ang", "robot0_eef_vel_lin", "robot0_joint_pos",
       "robot0_joint_vel", "object"]

for name, path in SRC.items():
    out = {}
    with h5py.File(path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        idx = np.array([int(k.split("_")[1]) for k in keys])
        h5order = np.array([int(k.split("_")[1]) for k in f["data"].keys()])
        lens = []
        acc = {o: [] for o in OBS}
        acc["actions"] = []
        rlast, rany = [], []
        for k in keys:
            g = f["data"][k]
            for o in OBS:
                acc[o].append(g["obs"][o][:].astype(np.float64))
            acc["actions"].append(g["actions"][:].astype(np.float64))
            r = g["rewards"][:]
            rlast.append(r[-1])
            rany.append(r.max())
            lens.append(len(r))
        for o, v in acc.items():
            out[o] = np.concatenate(v, axis=0)
        masks = {}
        for m in f["mask"]:
            masks["mask_" + m] = np.array(
                [int(x.decode().split("_")[1]) for x in f["mask"][m][:]])
        out.update(masks)
    out["demo"] = idx
    out["h5order"] = h5order
    out["len"] = np.array(lens)
    out["rlast"] = np.array(rlast)
    out["rany"] = np.array(rany)
    np.savez(os.path.join(HERE, f"raw_{name}.npz"), **out)
    print(name, len(idx), "rollouts", out["robot0_eef_pos"].shape,
          "len", out["len"].min(), out["len"].max(),
          "success(last>0)", int((out["rlast"] > 0).sum()),
          "success(any>0)", int((out["rany"] > 0).sum()),
          "demo", idx[0], idx[-1])
