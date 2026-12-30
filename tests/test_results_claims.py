"""Guard the README's headline claims against the committed result files.

These tests read only committed CSV/TXT data; they do not rerun training. They
exist because the downstream claim in the README previously over-generalised:
the "no metric beats random after correction" statement is true for the
can/mg corrected-TED experiment, but on can/mh both SAL and episode length
beat a random half (with SAL not beating length). The README must keep both
sides, and the superseded paper variants must stay marked as withdrawn.
"""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _means():
    df = pd.read_csv(ROOT / "results" / "train_results_v2.csv")
    return df.groupby(["task", "condition"])["best"].mean()


def _gmm_bc_means():
    df = pd.read_csv(ROOT / "results" / "train_results_all.csv")
    df = df[df["arch"] == "GMM-BC"]
    return df.groupby("condition")["best"].mean()


def test_can_mg_downstream_numbers_match_readme():
    means = _means()
    baseline = _gmm_bc_means()
    assert means[("mg", "ted")] == pytest.approx(0.366, abs=5e-4)
    # The two can/mg random draws are the original-grid "random" and
    # "nocuration" conditions; they predate train_results_v2.csv.
    assert baseline["random"] == pytest.approx(0.360, abs=5e-4)
    assert baseline["nocuration"] == pytest.approx(0.380, abs=5e-4)


def test_can_mh_positive_sal_and_length_result_matches_readme():
    means = _means()
    assert means[("mh", "sal")] == pytest.approx(0.854, abs=5e-4)
    assert means[("mh", "length")] == pytest.approx(0.878, abs=5e-4)
    assert means[("mh", "random")] == pytest.approx(0.650, abs=5e-4)


def test_train_results_v2_text_reports_surviving_can_mh_tests():
    text = (ROOT / "results" / "train_results_v2.txt").read_text(encoding="utf-8")
    surviving = [line for line in text.splitlines() if "SURVIVES" in line]
    assert any("sal" in line and "random" in line for line in surviving)
    assert any("length" in line and "random" in line for line in surviving)


def test_readme_scopes_the_no_downstream_gain_claim_to_can_mg():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The can/mg null result must stay tied to that experiment...
    assert "can/mg" in readme and "can/mh" in readme
    for number in ("0.366", "0.360", "0.380"):
        assert number in readme
    # ...and the can/mh positive SAL/length result must not be omitted.
    assert "0.854" in readme and "0.878" in readme and "0.650" in readme


def test_readme_marks_superseded_paper_variants():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("paper_4page", "paper_oopsie", "paper_robopad", "fig_qual_pair"):
        assert name in readme
    assert "withdrawn" in readme.lower()


def test_paper_readme_is_explicit_about_which_files_are_current():
    paper_readme = (ROOT / "paper" / "README.md").read_text(encoding="utf-8")
    assert "paper.tex" in paper_readme
    assert "superseded" in paper_readme.lower() or "withdrawn" in paper_readme.lower()
    for name in ("paper_4page", "paper_oopsie", "paper_robopad", "submissions"):
        assert name in paper_readme
