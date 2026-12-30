# An Audit of RINSE's Smoothness Curation Metrics

**Curation Metrics Are a Post-Training Decision: Auditing Trajectory Smoothness for Adapting Robot Foundation Models** was accepted as a poster at the NeurIPS 2026 RoboPAD workshop ([OpenReview](https://openreview.net/forum?id=wj9Kj3hsJs)). It builds on the base preprint in this repository, *An Audit of RINSE's Smoothness Curation Metrics Under Episode-Length, Operator, and Checkpoint Controls* ([arXiv:2610.17427](https://arxiv.org/abs/2610.17427); version 1 was titled *Smoothness Ranks Skill, Not Success*).

An audit of published trajectory-smoothness curation metrics (SAL and TED,
from *rinse*, arXiv:2604.23000) under episode-length controls, on real
robomimic operator labels and task-success labels.

**Correction.** Earlier versions of this repository and of both papers
reported that TED is inverted against task success on can/mg (0.376) and that
curating by it costs a third of downstream success. Both results came from an
error in our implementation: it treated the rotation vector as ordinary
coordinates, so the score counted 2-pi wraps of the representation as motion.
With rotations compared as rotations, a TED-curated pool is not
distinguishable from a random one (0.366 vs. 0.360, difference +0.006, 95% CI
-0.044 to +0.054, 10 seeds each). On square/mh TED keeps its skill signal at
matched duration (0.905); on can/mh the matched comparison is inconclusive. Results for the other metrics are
unchanged. `ted_rotvec` in `scripts/metrics.py` and in the score files keeps
the old version so the earlier numbers can be reproduced.

**No claim about TED and task success.** The rinse paper does not say how
gripper contact is detected, and the result depends on it. Across the rules we
tried, TED's AUROC runs from 0.14 to 0.83 on can/mg and from 0.24 to 0.76 on
lift/mg: 0.464 and 0.388 with the midpoint rule used for the training pool, and
0.81 to 0.83 and 0.75 to 0.76 with true two-finger contact replayed from the
simulator states. Part of the latter is simply whether the object was grasped.
See `results/ted_checks.txt` and `results/ted_sim_contact.txt`.

## Superseded paper variants

Of the files in `paper/`, only `paper.tex` (and the `paper.pdf` built from it)
is corrected. The older submission variants (`paper_4page.*`, `paper_oopsie.*`,
`paper_robopad.*`, and the copies under `paper/submissions/`) and the figure
`figures/fig_qual_pair.*` still show the withdrawn TED inversion and
downstream-harm result and must not be cited as current. See
[`paper/README.md`](paper/README.md) for the file-by-file status.

**Headline results**

| setting | jerk | SAL | TED | episode length |
|---|---|---|---|---|
| can/mh, no length control (skill) | 0.584 | 0.952 | 0.848 | 0.957 |
| can/mh, duration-matched (skill)  | 0.896\* | 0.628 | 0.545 | 0.485 |
| can/mg, T fixed at 150 (success)  | 0.706 | 0.454 | 0.464\*\* | 0.500 |

Detection AUROC. Above 0.500 = ranks quality correctly; below = inverted.

\* This value does not show that jerk ranks skill better than SAL. It comes
almost entirely from one pair of operators: of the 40 demonstrations compared
(better and worse operators only, 140 to 175 steps long), 28 of the 33
better-operator ones are from one person, and all 7 worse-operator ones are
from another. Across the four better/worse operator pairs, with no length
control, jerk's AUROC ranges from 0.28 to 0.97 (`results/reanalysis.txt`).

\*\* Midpoint contact rule; 0.14 to 0.83 across the rules we tried.

Downstream (GMM-BC, 10 seeds) depends on the setting, and the two results point
in different directions:

- **can/mg** (success labels; TED under the midpoint contact rule): none of
  SAL, TED, jerk, or path length produces a policy distinguishable from a
  random subset of the same size after correction (TED 0.366 vs. 0.360 and
  0.380 for two independent random 50% draws). The second draw is called
  `nocuration` in the configs and CSVs; it is not the full
  3900-demonstration pool.
- **can/mh** (operator-skill labels; every demonstration succeeds): the null
  above does **not** hold. Curating by SAL beats a random half (0.854 vs.
  0.650) and so does curating by episode length alone (0.878 vs. 0.650), both
  at p < 1e-6 after correction (`results/train_results_v2.txt`). SAL does not
  beat the length baseline (0.854 vs. 0.878, p = 0.20), so on this data the
  curation gain is reproduced by the trivial length filter.

The "no downstream gain" conclusion is therefore specific to the can/mg
experiment; the can/mh result is a positive result for SAL and for length, not
evidence that smoothness curation is useless.

## Layout

```
scripts/     metric implementations, scoring, analysis, figures
paper/       LaTeX source
figures/     generated figures (PDF for LaTeX, PNG for preview)
results/     scored CSVs and analysis output
checks/      independent TED implementation, simulator-contact replay, rotated-frame check
data/        training logs (ted-corrected-logs.tar.gz: the ten corrected-TED runs)
configs/     robomimic training configs (35 = 7 conditions x 5 seeds)
tests/       offline pytest suite (synthetic data only; no datasets or robomimic needed)
Makefile     builds checks/tedlib.so and runs the checks/tests
requirements.txt        pinned analysis/checks/test environment
requirements-train.txt  optional training stack (includes the robomimic checkout)
```

## Environment

Linux or WSL2 is what the reported runs used; Windows is not viable for the
training stack (robosuite has no official Windows support, `egl_probe` has no
Windows build). Python 3.11 was used for the analysis and the training runs.

### Analysis, checks and tests

The analysis code, the C checks, and the pytest suite need only the pinned
packages in `requirements.txt` and a C compiler; they do not need torch,
robomimic, a GPU, or any dataset.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # pinned numpy/scipy/pandas/sklearn/h5py/fastdtw/matplotlib/pytest
make tedlib                          # builds checks/tedlib.so from checks/tedlib.c (needs cc or gcc)
make test                            # pytest; C tests skip automatically if tedlib.so is absent
make check                           # tests plus byte-compile of scripts/ and checks/
```

`checks/tedlib.so` is built locally and is not committed. Build it after any
change to `checks/tedlib.c`; a stale library will be used otherwise. If `make`
is unavailable, the equivalent compile command is
`cc -O2 -Wall -shared -fPIC -o checks/tedlib.so checks/tedlib.c -lm`.

The versions in `requirements.txt` are the ones the checks and tests were last
run with (December 2026). They are not the training stack.

### Training stack (optional, only to reproduce the training grids)

The training grid runs through robomimic's own `train.py`; none of the code in
this repository imports torch, robomimic, robosuite, or mujoco. To reproduce
the downstream runs, install the training stack in the same Python 3.11 venv:

```bash
# robomimic 0.5.0 is a source checkout, not a PyPI package; the README's
# earlier `pip install -e .` referred to this checkout.
git clone https://github.com/ARISE-Initiative/robomimic.git robomimic
git -C robomimic checkout ae5799f0fae05c4559ee1f9645b0f77eb5251929   # tag v0.5.0

pip install torch==2.13.0 torchvision   # original-grid versions; v2 runs used torch 2.14.1
pip install -r requirements-train.txt   # mujoco==2.3.2, robosuite==1.4.1, diffusers==0.11.1, -e ./robomimic
export MUJOCO_GL=egl
```

`requirements-train.txt` installs robomimic from the local `robomimic/`
checkout, so clone it first. torch/torchvision are installed separately because
the wheel must match the host CUDA driver; the reported original grid used torch
2.13 on Python 3.11, and the later `results/train_results_v2.csv` runs used
Python 3.10 and torch 2.14.1. robomimic 0.5.0 and diffusers 0.11.1 were used for
the original grid.

Python 3.12+ will not work for the training stack: `mujoco` 2.x ships no wheels
for it, and `robosuite` 1.4.1 asserts against MuJoCo 3.x joint-type enums.

The commands below use robomimic's v1.4.1 data files (`*_v141.hdf5`). The
download script in robomimic 0.5.0 fetches the v1.5 files instead, so step 1 uses
the direct links from the
[robomimic v0.3 docs](https://robomimic.github.io/docs/v0.3/datasets/robomimic_v0.1.html).

## Reproducing

```bash
# 1. data
for f in mh/low_dim_v141 mg/low_dim_sparse_v141 paired/low_dim_v141; do
    curl -fL --create-dirs -o datasets/can/$f.hdf5 \
        https://downloads.cs.stanford.edu/downloads/rt_benchmark/can/$f.hdf5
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
# qualfig2.py draws the withdrawn figure; it is kept only for the record
python scripts/qualfig2.py --hdf5 datasets/can/mg/low_dim_sparse_v141.hdf5 \
    --success demo_1832 --failure demo_753
```

`resume.sh` reruns only incomplete runs, for when the grid is interrupted.

Steps 2 and `scripts/prep_grids_v2.py` add filter keys to the HDF5 files in
append mode **in place**. Work on copies of the downloaded files if you need
to preserve the originals. The download links above are fetched over HTTPS
without a pinned checksum; compare the files against a trusted robomimic
release if integrity matters.

## Caveats

TED is reimplemented from the *rinse* appendix, not the authors' code. Its
envelope simplifies Algorithm 1 (see the paper, Section 3.2). SAL follows the published formula. Both are in `scripts/metrics.py`
and should be checked against reference implementations if those become
available.

## Data

All datasets are public robomimic (Mandlekar et al., 2021). No proprietary
or employer data is used anywhere in this project.

## Licensing

- **Code** (`scripts/`, `checks/`, `tests/`, `Makefile`): MIT, see
  [`LICENSE`](LICENSE).
- **Papers, figures, results, configs, and training logs** (`paper/`,
  `figures/`, `results/`, `configs/`, `configs_dp/`, `data/`, and the
  documentation): CC BY 4.0, see [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0).
- **Third-party:** the NeurIPS style files in `paper/` keep their own terms;
  the robomimic datasets are not redistributed here and remain under their own
  terms.

See [`LICENSING.md`](LICENSING.md) for the per-path table. Copyright (c) 2026
Jaiveer Bassi for the first two rows.
