# Restarting the decisive f1-level CP (n=7)

The balanced-coordinate Chambolle-Pock run was stopped by the system
memory-pressure reaper. Per the system instruction it is restarted only
when asked. This file is the turnkey procedure.

## Command

```powershell
cd D:\lefttosolve\agents\nonstab_pueb\sdp_stage9
$env:PYTHONIOENCODING='utf-8'
python n7_cp_balanced.py 100
```

Resume from a checkpoint (saved every 25 iterations):

```powershell
$env:CP_RESUME='1'
python n7_cp_balanced.py 100
```

## What it does

Chambolle-Pock feasibility for
  x = T~ c~,  c~ = P~ c~  (f1),  A x = b (R1+W1 Gram rows),
  x PSD blockwise,  P_int x = 0 (support),
with proj_K by Dykstra and proj_{fix P~} = (I+P~)/2.

- T~ = B D_b^{-1} E Lambda^{1/2},  ||T~|| ~ 53 (power iteration).
- T~^dag validated to 8e-16; P~ amplification on the W1 point 0.79.
- sigma = tau = 0.9/L, L >= 60 at startup.

## Reading the log (n7_cp_balanced.log)

Line format every 5 iterations:

  it k: rank res eq mineig supp f1 |x| |ct| t

- rank res = ||x - T~ c~|| / ||x|| (primal consistency).
- eq = max |A x - b|; mineig = block minimum eigenvalue;
  supp = support leakage; f1 = ||c~ - P~ c~||/||c~||.
- FEASIBLE criterion in the script: eq<1e-6, mineig>-1e-8, supp<1e-5,
  rank<1e-3, f1<1e-3.

## Decision rules (fixed in advance)

- Convergence to FEASIBLE: the f1-level (full ell=2) relaxation is
  feasible; this level CANNOT prove nonexistence of AME(8,4).
- Stalling / divergence: suggestive only, NOT a proof.
- A proof of nonexistence requires a Farkas certificate from the dual
  variables (y, z, M), i.e. b.y > 0 with the block sum negative
  semidefinite; the inverse-free dual stationarity is
      T^dag M = T^dag A^dag y + (I - P^dag) z,   M >= 0 blockwise.

## Memory

The run loads the local transforms (largest R_0(7) 6433x6435, ~0.66 GB)
and the stable substitution precomps, peaking around 3-4 GB RSS. Run it
when the machine has ample free memory and the session is not idle, or
set CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1 in the environment if
the user wants the background-pressure reaper disabled.

## Prerequisites (all validated)

- n7_local_R{alpha}_c{c}.npz and _inv.npy (code Q basis).
- n4_wedderburn_basis.npz (U, V).
- n7_w1_* rows/Gram/ineq and n7_w1_gram_solution.npy (start point).
- n7_f1_perm.npz (f1 permutation and phases).
- n7_pint.pkl (support projectors).
