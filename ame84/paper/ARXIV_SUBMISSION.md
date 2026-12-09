# arXiv submission package — "Almost AME(8,4)" (v59)

> **Note (2026-12-08):** A unified 21-page manuscript (no separate SM, all
> content in the main text) is in `unified/`; see `unified/README.md` and the
> archives `ame84_unified_submission.zip` / `ame84_unified_arxiv_source.tar.gz`.
> A PRL-format split package (4-page Letter + 21-page SM, `revtex4-2`) is also
> available in `prl_submission/`.  The instructions below describe the earlier
> single-article package.

Prepared 2026-12-08.  The submission cannot be completed automatically: arXiv
requires the author's account login, license acceptance, and (for a first
quant-ph submission) endorsement.  The files and metadata below are ready for
upload through the arXiv web form.

## Files to upload

Main LaTeX source (source package, upload as one archive):

- `arxiv_submit_v59/ame84_note.tex` (main file)
- `arxiv_submit_v59/gates_appendix.tex`
- `arxiv_submit_v59/cuts_table.tex`
- `arxiv_submit_v59/figures/fig_spectrum.pdf`
- `arxiv_submit_v59/figures/fig_deviations.pdf`
- `arxiv_submit_v59/figures/fig_loss.pdf`

Packed as: `ame84_note_v59_arxiv.tar.gz` (~60 KB).

Ancillary files (upload in the "ancillary files" step):

- `ame84_note_v59_ancillary.zip` (~161 KB compressed) containing
  `near_solution_gates.npz`, `scripts/`, and `ANCILLARY_README.txt`.

The compiled PDF (`ame84_note_v59.pdf`, 23 pages) is for reference only; arXiv
compiles the source itself.  A clean-directory `pdflatex` build of the source
package was run twice and produced 23 pages with exit code 0.

## Metadata

**Title**

Almost AME(8,4): numerical searches for an eight-ququart absolutely maximally entangled state

**Authors**

Yihao Hu

**Abstract (plain text)**

We report a computational exploration of the open problem of the existence of an absolutely maximally entangled state of eight ququarts, AME(8,4). We review the known obstructions: no stabilizer [[8,0,5]]_4 code exists, any solution must have more than 4^4 nonzero amplitudes in every local product basis, and the shadow inequalities do not exclude the parameter set. We search structured tensor-network ansätze by gradient descent on the four-party marginal deviation. The best state found satisfies 34 of the 35 independent four-party conditions to numerical precision; the remaining bipartition is, to numerical accuracy, uniform on a 64-dimensional subspace, with squared deviation 3/256. A 512-parameter phase orbit of the Sylvester Hadamard reaches 32 of the 35 conditions exactly, with three rank-64 failures whose squared deviations sum to 9/256. We exclude the quadratic-phase and canonical Z_4 graph-state families, all party-level tensor products and all grid tensor products of Hadamard factors, and all codeword-stabilized and union-stabilizer codes in the qudit Heisenberg–Weyl framework, and show that several further natural families—two AME(4,4) blocks coupled by local gates, percolation graph-product states, phase-twisted Hadamard states, cubic polynomial phases, and random six-perfect-tensor networks—do not close the gap. The existence of AME(8,4) remains open. No construction or nonexistence proof is claimed.

**Comments**

23 pages, 3 figures. Computational exploration; the existence of AME(8,4) remains open; no construction or nonexistence proof is claimed.

**Primary category**

quant-ph

**Cross-lists (optional)**

math-ph, math.QA

**License**

Choose the arXiv non-exclusive distribution license (default) or another
license as appropriate.

## Steps

1. Log in at <https://arxiv.org/user/login>.
2. Start a new submission at <https://arxiv.org/submit>.
3. Choose primary category `quant-ph` (cross-lists optional).
4. Upload `ame84_note_v59_arxiv.tar.gz` as the LaTeX source; select
   `ame84_note.tex` as the main file if asked.
5. Upload `ame84_note_v59_ancillary.zip` in the ancillary-files step.
6. Paste the metadata above; verify the author list and abstract.
7. Select the license and agree to the submission terms.
8. Check the arXiv-compiled PDF preview before the final submission.
9. First-time submitters to `quant-ph` usually need an endorsement.  If the
   form asks for an endorsement code, request one via the arXiv endorsement
   form or from a colleague who has submitted to `quant-ph`.

## Pre-submission checklist

- The author block is filled: Yihao Hu, Independent Researcher,
  huyihao@westlake.edu.cn.
- Bibliography: some entries in the embedded `thebibliography` are abbreviated;
  verify them against the actual papers before submission (see `README.md`).
- The paper reports a numerical near-solution and structured no-go results; it
  does not claim a construction of AME(8,4) or a nonexistence proof.
- The ancillary archive matches the paper's Data availability statement.
