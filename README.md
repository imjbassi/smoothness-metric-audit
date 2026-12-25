# Smoothness Ranks Skill, Not Success

**Curation Metrics Are a Post-Training Decision: Auditing Trajectory Smoothness for Adapting Robot Foundation Models** was accepted as a poster at the NeurIPS 2026 RoboPAD workshop ([OpenReview](https://openreview.net/forum?id=wj9Kj3hsJs)). It builds on the base preprint in this repository, *Smoothness Ranks Skill, Not Success: An Audit of Published Trajectory-Smoothness Curation Metrics Under Episode-Length Controls* ([arXiv:2610.17427](https://arxiv.org/abs/2610.17427)).

An audit of published trajectory-smoothness curation metrics (SAL and TED,
from *rinse*, arXiv:2604.23000) under episode-length controls, on real
robomimic operator labels and task-success labels.

**Correction.** Earlier versions of this repository and of both papers
reported that TED is inverted against task success on can/mg (0.376) and that
curating by it costs a third of downstream success. Both results came from an
error in our implementation: it treated the rotation vector as ordinary
coordinates, so the score counted 2-pi wraps of the representation as motion.
With rotations compared as rotations, TED is near chance on can/mg (0.464) and
a TED-curated pool trains as well as a random one (0.366 vs. 0.360, 10 seeds
each). On can/mh TED mostly follows episode length; on square/mh it keeps its
skill signal at matched duration (0.905). Results for the other metrics are
unchanged. `ted_rotvec` in `scripts/metrics.py` and in the score files keeps
the old version so the earlier numbers can be reproduced. The rinse paper does not
say how gripper contact is detected, and TED's success numbers depend on that
rule (`scripts/ted_checks.py`, `results/ted_checks.txt`). Of the files in
`paper/`, only `paper.tex` is corrected; the older submission variants and
`figures/fig_qual_pair` still show the withdrawn result.

**Headline results**

| setting | jerk | SAL | TED | episode length |
|---|---|---|---|---|
| can/mh, no length control (skill) | 0.584 | 0.952 | 0.848 | 0.957 |
| can/mh, duration-matched (skill)  | 0.896\* | 0.628 | 0.545 | 0.485 |
| can/mg, T fixed at 150 (success)  | 0.706 | 0.454 | 0.464 | 0.500 |

Detection AUROC. Above 0.500 = ranks quality correctly; below = inverted.

\* This value does not show that jerk ranks skill better than SAL. It comes
almost entirely from one pair of operators: of the 40 demonstrations compared
(better and worse operators only, 140 to 175 steps long), 28 of the 33
better-operator ones are from one person, and all 7 worse-operator ones are
from another. Across the four better/worse operator pairs, with no length
control, jerk's AUROC ranges from 0.28 to 0.97 (`results/reanalysis.txt`).

Downstream (GMM-BC, 10 seeds): none of SAL, TED, jerk, or path length
produces a policy distinguishable from a random subset of the same size after
correction (TED 0.366 vs. 0.360 and 0.380 for two independent random 50%
draws). The second draw is called `nocuration` in
the configs and CSVs; it is not the full 3900-demonstration pool.

## Layout

```
scripts/     metric implementations, scoring, analysis, figures
paper/       LaTeX source
figures/     generated figures (PDF for LaTeX, PNG for preview)
results/     scored CSVs and analysis output
configs/     robomimic training configs (35 = 7 conditions x 5 seeds)
```

## Environment

Windows is not viable for this stack (robosuite has no official Windows
support, `egl_probe` has no Windows build). Use WSL2 or Linux.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision
pip install "mujoco==2.3.2"          # install BEFORE robosuite
pip install "robosuite==1.4.1"
pip install -e .                     # robomimic, cloned separately
pip install h5py scipy pandas scikit-learn fastdtw matplotlib
export MUJOCO_GL=egl
```

Python 3.12+ will not work: `mujoco` 2.x ships no wheels for it, and
`robosuite` 1.4.1 asserts against MuJoCo 3.x joint-type enums.

The policies were trained on Python 3.11 with torch 2.13, robomimic 0.5.0, and
diffusers 0.11.1. The later runs in `results/train_results_v2.csv` used Python
3.10 and torch 2.14.1.

The commands below use robomimic's v1.4.1 data files (`*_v141.hdf5`). The
download script in robomimic 0.5.0 fetches the v1.5 files instead, so step 1 uses
the direct links from the
[robomimic v0.3 docs](https://robomimic.github.io/docs/v0.3/datasets/robomimic_v0.1.html).

## Reproducing

```bash
# 1. data
for f in mh/low_dim_v141 mg/low_dim_sparse_v141 paired/low_dim_v141; do
    curl -fL --create-dirs -o datasets/can/$f.hdf5 \
        http://downloads.cs.stanford.edu/downloads/rt_benchmark/can/$f.hdf5
done

# 2. score all demonstrations, write filter keys into the hdf5
python scripts/score.py --hdf5 datasets/can/mg/low_dim_sparse_v141.hdf5 --keep 0.5 \
    --out results/scores_mg.csv
python scripts/score.py --hdf5 datasets/can/mh/low_dim_v141.hdf5 --keep 0.5 \
    --out results/scores_mh.csv

# 3. detection analysis
python scripts/skill.py results/scores_mh.csv datasets/can/mh/low_dim_v141.hdf5
python scripts/band.py  results/scores_mh.csv datasets/can/mh/low_dim_v141.hdf5 140 175

# 4. training grid (35 runs, ~27h on one GPU)
python scripts/gen_configs.py --hdf5 datasets/can/mg/low_dim_sparse_v141.hdf5
nohup bash run_all.sh > train_log.txt 2>&1 &

# 5. collect and plot
python scripts/collect.py
python scripts/figure.py
python scripts/qualfig2.py --hdf5 datasets/can/mg/low_dim_sparse_v141.hdf5 \
    --success demo_1832 --failure demo_753
```

`resume.sh` reruns only incomplete runs, for when the grid is interrupted.

## Caveats

TED is reimplemented from the *rinse* appendix, not the authors' released
code. SAL follows the published formula. Both are in `scripts/metrics.py`
and should be checked against reference implementations if those become
available.

## Data

All datasets are public robomimic (Mandlekar et al., 2021). No proprietary
or employer data is used anywhere in this project.
