# Unified submission package — "Almost AME(8,4)"

Prepared 2026-12-08.  This is a single self-contained manuscript: the former
Supplemental Material has been merged into the main text, and the paper is
written as one coherent narrative.  There is no separate SM.

## Contents

- `ame84_unified.tex` / `ame84_unified.pdf` — 21-page manuscript.
- `figures/` — `fig_spectrum.pdf`, `fig_deviations.pdf`, `fig_loss.pdf`.
- `gates_appendix.tex`, `cuts_table.tex` — data appendices.
- Ancillary files (separate archive): `near_solution_gates.npz`, `scripts/`,
  `ANCILLARY_README.txt`.

## Structure

1. Introduction
2. Setup and known facts
3. Quadratic phases cannot give a stabilizer solution
4. Numerical search (method; the AME(4,4) block; two blocks coupled by local
   gates; other structured families)
5. Further obstructions and structural bounds (superposition and rank bounds;
   structural bounds; multi-copy SDP hierarchies; structured families;
   tensor-product Hadamards; party-level tensor products; Hadamard bases)
6. Moment relaxation (block decomposition, constraints, the phase-carrying
   identity, fast transform, conditioning, numerical attempts, Farkas dual)
7. Variational reformulation and Clifford phases
8. Discussion and outlook
- Appendices: near-solution data, numerical gate data, cut deviations table.

## Compile

```
pdflatex ame84_unified.tex   # twice
```

The build is clean: 21 pages, no overfull boxes, no undefined references, no
multiply-defined labels.  The bibliography is embedded.

## Submission notes

- **arXiv**: upload `ame84_unified_arxiv_source.tar.gz`; the main file is
  `ame84_unified.tex`.  Upload the ancillary archive separately.  A first
  `quant-ph` submission usually needs an endorsement.
- Author: Yihao Hu, Independent Researcher, huyihao@westlake.edu.cn.
- The paper reports a numerical near-solution and structured no-go results; it
  does not claim a construction of AME(8,4) or a nonexistence proof.
- Verify the abbreviated bibliographic entries against the published papers
  before submission.
