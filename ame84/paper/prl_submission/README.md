# PRL submission package — "Almost AME(8,4)"

Prepared 2026-12-08.  The layout follows the reference PRL + Supplemental
Material format: an APS two-column Letter (`revtex4-2`) and a separate
article-class Supplemental Material.

## Contents

- `main.tex` / `main.pdf` — 4-page PRL-format main text (APS two-column,
  revtex4-2), with title, author, abstract, figures, table, and references.
- `supplemental.tex` / `supplemental.pdf` — 21-page Supplemental Material
  (independent title page, numbered sections 1–4 and appendices A–B).
- `main_supplemental.pdf` — combined 25-page PDF (main + SM), matching the
  reference PRL.pdf layout.
- `figures/` — `fig_spectrum.pdf`, `fig_deviations.pdf`, `fig_loss.pdf`.
- `gates_appendix.tex`, `cuts_table.tex` — inputs used by the SM.
- Ancillary files (separate archive): `near_solution_gates.npz`, `scripts/`,
  `ANCILLARY_README.txt`.

## Compile

```
pdflatex main.tex        # twice, for references
pdflatex supplemental.tex  # twice
pdfunite main.pdf supplemental.pdf main_supplemental.pdf
```

The bibliography is embedded in both `.tex` files; no `.bib` file is needed.

## Submission notes

- **arXiv**: upload the main source (the `main.tex` package with figures) as the
  primary LaTeX submission; arXiv compiles the designated main file into the
  4-page Letter.  Upload `supplemental.tex`/`supplemental.pdf` and the ancillary
  archive as ancillary files, or use the combined PDF if a single PDF is
  required.  A first `quant-ph` submission usually needs an endorsement.
- **APS/PRL**: upload `main.pdf` and `supplemental.pdf` separately, together
  with the source files; the SM is submitted through the Supplemental Material
  slot.
- Author: Yihao Hu, Independent Researcher, huyihao@westlake.edu.cn.
- The paper reports a numerical near-solution and structured no-go results; it
  does not claim a construction of AME(8,4) or a nonexistence proof.
- Before submission, verify the abbreviated bibliographic entries against the
  published papers.
