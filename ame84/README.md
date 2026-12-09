# AME(8,4)

**Problem.** Does there exist a pure state of eight ququarts,
`|ψ⟩ ∈ (C^4)^{⊗8}`, whose reduction to every four parties is maximally mixed,
`ρ_S = I_256/256` for every 4-subset `S`? Equivalent formulations: a rank-8
perfect tensor with bond dimension 4, a pure `[[8,0,5]]_4` quantum MDS code, or
a `((7,4,4))_4` quantum code.

**Status: open.** No construction and no nonexistence proof is known. Stabilizer
codes (Ball–Moreno–Simoens), canonical graph states, and minimally supported
states are excluded; any solution must be non-stabilizer and full-support.

## What this project contains

- A numerical near-solution: 34 of the 35 independent four-party cuts are
  maximally mixed to below `1e-10`; one cut has a rank-64 defect and loss
  exactly `3/256`.
- A rigorous rank/loss bound: a rank-`r` marginal has deviation
  `≥ 1/r − 1/256`; a loss below `3/256` requires every four-party marginal to
  have rank at least 65.
- Structured no-go results: quadratic phases, grid tensor products of Hadamard
  factors, party-level tensor products, codeword-stabilized and
  union-stabilizer codes, and several tensor-network families.
- A symmetry-reduced moment (Lovász) relaxation: feasible at the locked levels;
  the phase-carrying identity is valid and implemented through a fast factorized
  transform; the phase-augmented level remains undecided because of numerical
  conditioning.

The manuscript is explicit about the status: it reports a near-solution and
no-go results, not a solution.

## Layout

- `paper/` — main manuscript (`ame84_note.tex` / `.pdf`), the unified 21-page
  manuscript (`unified/`), the PRL-format split (`prl_submission/`), figures,
  ancillary gate data, and version PDFs.
- `code/` — source code for the structured searches and the SDP pipeline
  (`nonstab_pueb/sdp_stage*`, `mult_unitary`, `flat_orbit_search`,
  `hadamard_families`, `sdp_cert`, `sdp_code_bounds`, `tensor_code`,
  `oma_research`), with small data files.
- `data/` — `MANIFEST.md` and `large_files.csv`: 64 files (14.0 GB) of
  intermediate data not stored in Git, with regeneration notes.
- `notes/` — status records, handoff notes, run logs, and the OMA notes/briefs.

## Reproduce

- Paper: `cd paper/unified && pdflatex ame84_unified.tex` (twice), or build the
  PRL split in `paper/prl_submission/`.
- Near-solution data: `paper/ancillary/near_solution_gates.npz` (gates of shape
  `(4,16,16)`, `party_pairs`, `loss = 3/256`, `failing_cut`).
- SDP/search code: see `code/` and `notes/results_gate2_status.txt`. Large
  intermediate files are listed in `data/MANIFEST.md`.

## Reference

The manuscript is prepared for arXiv/PRL submission; see
`paper/ARXIV_SUBMISSION.md` and `paper/README.md`.
