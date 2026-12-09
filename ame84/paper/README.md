# Almost AME(8,4) 鈥?LaTeX note

This directory contains a self-contained LaTeX manuscript and its numerical data.

## Files

- `ame84_note.tex` 鈥?the manuscript (pdflatex-compatible, embedded bibliography).
- `figures/fig_spectrum.pdf`, `figures/fig_deviations.pdf` 鈥?figures used by the paper
  (PNG copies are included for convenience; the LaTeX uses the PDFs).
- `ancillary/near_solution_gates.npz` 鈥?the four optimized two-ququart gates of the
  near-solution (`gates`, shape `(4,16,16)`; `party_pairs`; `loss = 3/256`;
  `failing_cut`).
- `ancillary/scripts/` 鈥?the Python/PyTorch scripts used to produce the numerical
  results and the figures.

## Unified manuscript (2026-12-08, current)

Per the follow-up request, the Supplemental Material content has been merged
into a single self-contained main text, with the overfull formulas fixed and the
duplicate label removed.  The 21-page manuscript is in `unified/`:

- `ame84_unified.tex` / `ame84_unified.pdf` — 21 pages, sections 1–8 plus
  appendices; no overfull boxes, no undefined references, no duplicate labels.
- Archives in this directory: `ame84_unified_submission.zip` (source + PDF),
  `ame84_unified_arxiv_source.tar.gz` (arXiv source), and
  `ame84_unified_ancillary.zip` (gate data and scripts).

The earlier PRL two-column + SM split remains available in `prl_submission/`
as an alternative.

## PRL-format submission package (2026-12-08)

A submission package in the format of the reference PRL + Supplemental Material
is in `prl_submission/`:

- `main.tex` / `main.pdf` — 4-page APS two-column Letter (`revtex4-2`).
- `supplemental.tex` / `supplemental.pdf` — 21-page Supplemental Material.
- `main_supplemental.pdf` — combined 25-page PDF (main + SM).
- Archives in this directory: `ame84_prl_submission.zip` (source + PDFs),
  `ame84_prl_arxiv_source.tar.gz` (arXiv source), and
  `ame84_prl_ancillary.zip` (gate data and scripts).

## Compiling

A local PDF was built with MiKTeX 25.12 (private installation).  The current
23-page version is `ame84_note_v59.pdf`; the canonical `ame84_note.pdf` has also
been refreshed from it (numbered job names were used while an open PDF viewer
held the default output locked during earlier revisions).
The MiKTeX package repository was set to the TUNA CTAN mirror.  Any of the following
also works:

- Overleaf: create a project, upload `ame84_note.tex` and the `figures/` directory,
  set the compiler to pdfLaTeX, and compile.
- arXiv: upload `ame84_note.tex` and `figures/` (plus `ancillary/` as ancillary
  files); arXiv compiles with pdfLaTeX. Compile twice for the cross-references.
- Local: `pdflatex ame84_note.tex` twice.

## Before submitting

1. The author block is filled in (Yihao Hu, Independent Researcher,
   huyihao@westlake.edu.cn); adjust if needed before submission.
2. Verify the bibliography. Some entries are abbreviated (author lists / journal
   details) and should be completed against the actual papers.
3. Suggested arXiv categories: `quant-ph` (primary), cross-list `math-ph` and/or
   `math.QA`. A first submission to arXiv usually needs an endorsement for the
   category; ask a colleague who has submitted there, or use the arXiv endorsement
   request form.
4. The note is deliberately honest: it reports a numerical near-solution, negative
   results for structured ansaetze, and two no-go results---for grid tensor products
   of Hadamard factors, and for codeword-stabilized and union-stabilizer codes in the
   qudit Heisenberg--Weyl framework. It also reports that the n=7 Sp(2,Z4) wr S7
   moment (Gamma) relaxation is numerically feasible at the levels that are
   computable (C0-C4 plus Krawtchouk/KL, and with the single-letter part of the
   pure-zero condition A), so those levels are inconclusive; the remaining locked
   constraints (difference-weight zeros and Eq. 65) require the full forward map.
   The text now also shows that the phase-carrying moment identity
   Gamma_{A,A-B}=[phi(A,A-B)/phi(A,B)]Gamma_{AB} for non-commuting pairs is a
   valid additional linear constraint (the chi=langle E_A rangle factors cancel;
   det S = 1 mod 4 makes the phase symmetry-invariant), absent from the
   commutation-conditional set.  The block-space involution is now explicitly
   implemented through a fast factorized orbit-to-block transform (~2.4e8
   complex multiplications per application, stable SVD/Givens substitution,
   explicit adjoint), and on the physical AME(4,4) state the phase relation
   holds exactly at the orbit level.  The local involution mixes the three
   Wedderburn components (off-component norm comparable to on-component
   norm), so no site-by-site product formula exists and the full transform
   is required.  The phase-augmented (full ell=2) level was
   implemented and attacked numerically, but all first-order methods tried
   (oblique POCS, Chambolle-Pock, split-dual CP, row-space CG) stall or diverge
   on the residual conditioning (balanced-coordinate norm 57.5 but cond(T) >~
   6e4), so that level remains undecided.  A 1,640-row extension that also
   imposes 432 of the 1,911 difference-weight-2 zeros stays numerically
   feasible (normalized residual 4.8e-6, block eigenvalues >~ -1.4e-15);
   1,479 weight-2 and 6,825 weight-3 orbits and Eq. 65 remain unimplemented.
   It states explicitly that AME(8,4) remains open.
   It does not claim a construction or a general nonexistence proof. It is not a
   PRL-style result.

## Reproducing the numbers

The scripts require `numpy`, `scipy`, `torch`, and `matplotlib`, and were run with
Python 3.13. The main runs are `ame_opt3.py` (shared gate), `ame_opt4.py` (four
independent gates), `ame_opt5.py` (longer refinement), `ame_fix.py` (extra gate),
`ame_matchings.py`, `ame_twostage.py` (shifted matchings), `ame_graph.py`,
`ame_peredge.py`, `ame_phase.py`, `ame_polyphase.py`, `ame_network3.py`, and
`make_figs.py`. The single-gate stability sweep in the revised text is
`ame_sweep_near.py`, and the two- and three-gate combinations are
`ame_twogate_near.py`; both import `ame_fullopt.py` (the two-block state
reconstruction and the loss). The superposition test of the Discussion is
`ame_perm_super.py`; the fixed-subspace $U(64)$ optimization of the Structural bounds
subsection is `ame_u64_fixedV.py`; the global $4$-uniform stabilizer-subspace sampling
is `ame_globalsample.py`; the non-stabilizer constrained sampling is
`ame_nonstab_sample.py`; the $O_{16}$ tensor-network scan and bond optimization are
`ame_o16_net.py` and `ame_o16_opt.py`; the leave-one-out and LU tests on the stabilizer
subspace are `ame_loo.py` and `ame_lu_test.py`; the Singer difference-set Hadamard
test is `ame_singer.py`; the mixed-block ($\mathrm{GF}(4)$/$O_{16}$) two-block
comparison is `ame_mixedblock.py`, and the Hessian rigidity diagnostic on the
$34$-cut variety is `ame_variety_hess.py`. The exhaustive CSP excluding the additive
$(7,4^4,4)_4$ MDS code used in the codeword-stabilized no-go is
`z4_additive_mds_csp.py`; the continuous-family $\AME(4,4)$ network scan and its
optimization are `p16_family.py`, `net_scan.py`, `opt_torch.py`, `run_opt.py`, and
`run_opt16.py`; the enphased and generic $\AME(4,4)$ two-block tests are
`ame_enphased_twoblock.py` and `ame_generic_twoblock.py`; the
permutation-invariant ansatz is `ame_symmetric_ansatz.py`; the full-amplitude
L-BFGS and damped Newton--CG optimizers are `ame_lbfgs.py` and `ame_newton.py`; the
power-law and smooth-maximum loss experiments (defect spreading, scale invariance)
are `ame_pnorm.py`; the weighted search on the $34$-cut variety is `ame_focus.py`;
and the rank-$128$ constrained search (isometric factorization of the flattening)
is `ame_rank128.py`; the random-Stiefel Adam search and the deflation search are
`rank128_adam.py` and `rank128_deflate.py`; the fixed-support amplitude search is
`ame_support.py`; the twisted cyclic-symmetry ansatz is `ame_twist.py`; the
union-stabilizer state searches and the exact phase-parity screen are
`union_stab.py`, `union_screen.py`, `union_L3.py`, `union_L4_screen.py`,
`union_L4.py`, `union_gf4_structured.py`, `union_broad.py`, and `verify_L2.py`;
the qudit (Z4-Weyl) union screen and its L=3,4 check are `z4_union_screen.py`
and `z4_union_l34.py`; the phase-aware SDP test and its baseline solver log are
`phase_moment_test.py` and `sdp_baseline_log.txt`; the symmetry-reduction
orbit counts for the SDP route are `orbit_counts.py`; and the full-rank barrier
search and the independent rank/scaling verification are `barrier_search.py`
and `verify_rank_scaling.py`; the explicit PSD block spectrum of the
Sp(2,Z4) wr S7 reduction is `sdp_stage9_blocks.py` with the independent local
multiplicity check `sdp_stage9_verify_local.py`; and the exact covariance laws
Gamma'_{AB}=Gamma_{S^{-1}A,S^{-1}B} used in the Discussion are verified by
`verify_gamma_covariance_controls.py` and `verify_gamma_covariance_ame44.py`;
the constraint validation on the AME(4,4) control (KL/Krawtchouk weight
enumerator and the Eq. (65) six-partner equalities) is
`sdp_control_KL_check.py` and `sdp_control_eq65_check.py`, and the n=2 block
spectrum ground truth is `sdp_n2_ground_truth.py`. The fast orbit-to-block
transform, the stable substitution and adjoint, the balanced-coordinate
feasibility runs and the f1 validations are in the `sdp_stage9` directory
(`n7_fast_map.py`, `n7_subst_stable.py`, `n7_cp_balanced.py`,
`n7_cp_split.py`, `n7_lin_cg.py`), with the run record in
`sdp_stage9/results_gate2_status.txt`.
Paths inside the scripts point to
`D:/lefttosolve/oma-research/`; adjust them if you move the files.

The near-solution is obtained by:

1. building the AME(4,4) block from GF(4) orthogonal Latin squares,
2. taking two copies and applying four unitaries on the pairs `(i, 4+i)`,
3. optimizing the loss `sum_S ||rho_S - I/256||_F^2` over the 35 independent
   four-party cuts.

The saved gates reproduce loss `3/256`; 34 cuts are at numerical zero and the cut
`{0,2,3,5}` is rank deficient.





































