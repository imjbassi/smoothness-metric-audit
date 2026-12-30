# Paper files: what is current and what is superseded

**Current:** [`paper.tex`](paper.tex) and the [`paper.pdf`](paper.pdf) built from
it. Both include the December 2026 correction to the TED orientation term and
the associated rewrite of the downstream claims.

**Superseded — do not cite as current.** The following older submission
variants are retained only so the earlier versions remain reproducible. They
still contain the withdrawn claim that TED is inverted against task success on
can/mg (AUROC 0.376) and the downstream "curating by TED costs a third of
success" result. Those numbers came from an implementation error that treated
the rotation vector as ordinary coordinates and counted 2-pi wraps as motion.
They were withdrawn after TED was reimplemented with rotations compared as
rotations; the corrected can/mg value is 0.464 (midpoint contact rule) and a
TED-curated pool is not distinguishable from a random one (0.366 vs. 0.360 and
0.380).

| File | Status |
|------|--------|
| `paper_4page.tex` / `paper_4page.pdf` | Superseded. Contains the withdrawn TED result. |
| `paper_oopsie.tex` / `paper_oopsie.pdf` | Superseded. Contains the withdrawn TED result. |
| `paper_robopad.tex` / `paper_robopad.pdf` | Superseded. Contains the withdrawn TED result. |
| `submissions/paper_4page.*`, `submissions/paper_oopsie.*`, `submissions/paper_robopad.*` | Superseded copies of the above, with the withdrawn result. |
| `neurips_2026.tex` | Unmodified NeurIPS 2026 style template, not a paper. |
| `neurips_2026.sty`, `submissions/neurips_2026.sty` | Third-party NeurIPS style file, redistributed unmodified. |

Likewise, the figure `figures/fig_qual_pair.*` was drawn from the old
qualitative TED analysis and still shows the withdrawn result.

If you need a citation, use the corrected `paper.tex`/`paper.pdf` and the
journal/arXiv version linked from the top-level [`README.md`](../README.md).
See [`LICENSING.md`](../LICENSING.md) for the license of these files (CC BY 4.0,
except the third-party style file).
