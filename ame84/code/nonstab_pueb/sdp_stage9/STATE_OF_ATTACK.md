# AME(8,4): state of the attack (2026-12-07)

Problem: decide whether an absolutely maximally entangled state of 8 ququarts
exists. Equivalently: a pure [[8,0,5]]_4 code, a ((7,4,4))_4 quantum MDS code,
or a rank-8 perfect tensor of bond dimension 4. Status in the literature:
OPEN (no construction, no nonexistence proof; stabilizer, graph-state,
minimal-support routes excluded; shadow inequalities insufficient).

## Verified results of this project

1. Best explicit state: 34/35 four-party cuts exact, one rank-64 defect,
   loss 3/256. No better construction found in extensive searches (two-block
   AME(4,4), percolation networks, phase families, union-stabilizer, etc.).

2. The Sp(2,Z4) wr S7-reduced Gamma moment relaxation (arXiv:2408.10323):
   815 PSD blocks, sum m^2 = 170,544, max block 72; 109,055 free components
   after the locked reductions.
   - R0 (C0,C1,C2,C3,C4, KL; no pure zeros, no Eq. 65): NUMERICALLY
     FEASIBLE. Certified point: normalized eq residual 6.6e-16, block
     eigenvalues >= -6.9e-16; Farkas dual optimum exactly 0.
   - R1 (+ single-letter condition A, P_int Gamma = 0): NUMERICALLY
     FEASIBLE. Eq residual 8.6e-10, min eigenvalue -9.4e-16, support 1.6e-17.
   - R1 + ALL 364 difference-weight-1 pure zeros: NUMERICALLY FEASIBLE.
     Joint-Gram POCS (n7_pocs_w1_gram.py): residual 11.6 -> 9.6e-8, block
     eigenvalues >= -8.7e-16; max raw weight-1 orbit coefficient 1.3e-9.
     Solution: n7_w1_gram_solution.npy.
   - R1 + W1 + 432 cheap non-commuting weight-2 zeros (the 48 non-commuting
     u,v type pairs times the 9 diagonal multisets with a type repeated >=4
     times; 65,142 arrangements): the extended system (1,640 rows, Gram
     condition 1.4e19) was built (n7_build_w2.py) and the joint POCS reached
     residual 4.75e-6 at iteration 310 before a system memory-pressure stop
     (checkpoint at iteration 275).  The checkpoint already has max raw
     orbit coefficients: W1 6.1e-8, W2cheap 4.7e-9, Hermiticity 5.2e-16,
     min eigenvalue -8.7e-16.  Resume with
       W1_PREFIX=n7_w2 W1_START=n7_w1_gram_solution.npy W1_RESUME=1 \
       python n7_pocs_w1_gram.py run 400
     (expected to cross 1e-7 in ~10-15 min of CPU).

3. Condition A splits: Eq. 65 (commuting pairs) + the single-letter
   condition imply all COMMUTING difference zeros; only the non-commuting
   ones are independent. Counts:
     weight 1: 364 orbits = 224 commuting + 140 non-commuting (all imposed)
     weight 2: 1911 = 903 + 1008
     weight 3: 6825 = 2730 + 4095
   Remaining independent pure zeros: 1008 + 4095 = 5103 non-commuting orbits
   (~7.09e6 arrangement terms).

4. Eq. 65 itself: ~6.1e4 orbit-coefficient equalities; their blocks require
   the full orbital forward map (the original compute-blocked object).

5. PHASED MULTIPLICATION IDENTITY f1 (2026-12-07): VALID AND QUANTIFIED.
   The identity   Gamma_{A,A-B} = i^{<A,B>} Gamma_{AB},   with
   <A,B> = sum_s (x_A z_B - z_A x_B) mod 4, is confirmed VALID:
   - Derivation, in the SOURCE paper's own definition: arXiv:2408.10323
     Eq. (56) defines Gamma_ab = <E_a^dag><E_b><E_a E_b^dag>, i.e. the
     factors are the state's single-letter expectations chi_C = <E_C>
     (same as the project convention in stage9_gamma_check.py and
     check_gamma_ame44_correct.py):
       Gamma_{AB}     = phi(A,B) chi_A^* chi_B chi_{A-B},
       Gamma_{A,A-B}  = phi(A,A-B) chi_A^* chi_{A-B} chi_B,
     so all state-dependent chi factors cancel and the ratio is
     phi(A,A-B)/phi(A,B), independent of the state.  The note itself
     (ame84_note.tex line 873) states this general moment identity.
   - Orbit-level validity: every S in Sp(2,Z4) has det = 1 mod 4 (all 48
     elements checked), hence sym(Sa,Sb)=sym(a,b); the phase is
     G-invariant, and the averaged relation c_{f(o)}=i^{sym(o)} c_o is a
     valid linear constraint on the symmetry-reduced Gamma.
   - Verified on the AME(4,4) control with 25 genuine nonzero pairs:
     ratio exactly 1, i, -1, -i for <A,B> = 0,1,2,3.
   - ORBIT-LEVEL VALIDATION ON THE PHYSICAL STATE (2026-12-07): the
     group-averaged AME(4,4) Gamma orbit-coefficient vector
     (n4_ame44_gamma_avg.npy, 1453 nonzeros) satisfies c[perm]=phase*c
     EXACTLY (relative residual 0.0) with phase=i^{sym}; the conjugate
     phase leaves 1.25e-3.  The raw unsymmetrized vector does not
     (5.6e-1), as expected.  This directly confirms the orbit-level f1
     constraint on a genuine state.
   - At the W1 feasible point, violated with order-one relative violations
     (0.39-1.68) on 8 sampled cheap allowed weight-4 orbits, including
     commuting (sym=0) pairs -- the W1 system omitted Eq65.
   - EQ65 IS THE sym=0 PART OF f1; the locked relaxation (Eq65 commuting
     only) is strictly weaker than the physical constraint set.  Global
     strength: U_global=U_s^{otimes 7} on A=Sym^7(A_1) has Tr_A(U)=1100,
     so ker(U-1) has dimension 85,822 in A (complex dimension 170,544);
     f1 codim = 84,722.  (The real Hermitian orbit space has the same
     dimension 170,544 = C(22,7), and the f1 system is conjugation-
     consistent, so the count transfers to the relaxation variables.)
     The locked commutation-conditional reduction (Eq65 plus the
     triple-permutation and other linear identities) has codim 61,489;
     the non-commuting phased relations add 23,233 further independent
     constraints at this level.  f1 alone leaves 85,822 free components,
     so the relaxation with f1 AND the locked set has at most 85,822 free
     components (the locked set can only reduce further).
   - Local structure (n4_f1_local.npz): R:X->X o t maps the 16 local
     algebra basis elements by R(L_t)=L_{f1tab[t]}, f1tab =
     [0,1,2,4,3,6,5,10,9,8,7,13,12,11,14,15], with unit phases; D is
     diagonal with lambda=[1,1,1,1,1,1,1,-i,-1,-1,i,1,1,1,-1,1];
     U=D^{-1}R is an involution with local spectrum 10x(+1), 6x(-1).
     R is NOT an algebra automorphism and U_s does NOT preserve the local
     Wedderburn blocks (relative leakage 1.3-4.3), so f1 has no simple
     block-permutation implementation.
     Re-confirmed post-v58 with b[mu]=sum_t V[mu,t] L[t] (residual 3e-15)
     and rank groups [0-8]=M3 (rank 1), [9-12]=M2 (rank 2),
     [13-15]=scalars (rank 3), cond(V)=6.45: the transported local map
     has off-component norm 1.9-2.6 vs on-component 1.0-3.2 (relative
     1.3-4.3), so no site-by-site product form; paper v59 states this.
   - BREAKTHROUGH ON THE OBSTRUCTION (2026-12-07): the orbit<->block
     transform FACTORIZES and was validated at n=4.  With the local
     Wedderburn basis b_mu (M3/M2 matrix units + scalar idempotents),
     U=V^{-1} (L_t=sum_mu U[mu,t] b_mu), and ord(m)=n!/prod m_t!:
        c_b = ord^{-1} o Sub_{M=U^T} o ord (c_L),
        x   = c_b^T R_b,
     where Sub is a linear polynomial substitution implemented by
     Gaussian-elimination shears (256 elementary maps for dim 16), and
     R_b is block-diagonal over site-count sectors.  Validated at n=4:
     substitution vs exact tensor matching <=1e-13; end-to-end factored
     transform vs direct block_of_orbit <=1.6e-10; factored vs the
     explicit all-orbit matrix n4_T.npy on 20 random orbits <=1.1e-8
     (the shear substitution's rounding level).
     INVERSE CAVEAT: the wedge raw-sum basis is NOT orthogonal in the block
     pairing (R_b R_b^dagger has off-diagonal norm 95.6 at n=4), so the
     naive dual formula c_nu=<R_b[nu],x>/ord(nu) fails (round-trip error
     0.81).  The inverse must be built from the local transforms
     R_alpha(c) (sizes <=6435) and their LU inverses, applied as the
     tensor product over counts sectors.  The LOCAL TRANSFORMS ARE NOW
     CONSTRUCTIBLE: the outer-product sequence sum builds R_0(c) exactly
     (validated at c=4 to 3e-16, cond 4.7; timing c=5 1.8 s, c=7 est.
     ~13 min); a background build of R_0(c), R_1(c), c=0..7 is running.
     The remaining task is the global assembly bookkeeping: blocks with
     equal counts are non-contiguous in the code's enumeration, and the
     raveled block matrix uses the Kronecker row/column ordering rather
     than the mixed-radix of local flat indices, so an explicit row/column
     permutation per block is required (no new mathematics).  The assembly
     permutations are now IMPLEMENTED and validated at n=4 (190 tests,
     worst 1.1e-16): gather G (global b-index -> product index), scatter P
     (product index -> the code's block offsets), with the
     Kronecker-vs-mixed-radix row/column conversion per block.
     n=7 FAST MAP (n7_fast_map.py): 330 sectors; construction 0.9 s;
     forward 0.8 s, inverse 0.4 s; round trip 2.5e-16 (after fixing the
     inverse gather to cb=out[G]).  Local inverses R_0(7) cond_est 1.7e4,
     inversion 14 s.
     BASIS: the first n=7 uniform-orbit check against the code's
     orbit_blocks FAILED (rel 1.4) because the dense-SVD Young bases differ
     by orthogonal transformations from the code's n7_setup.pkl Q bases
     used to build the R1/W1 rows.  The local transforms are being rebuilt
     with the code's 75 Qs (n7_local_build_codebasis.py, background); the
     uniform-orbit check will be repeated in that basis, then the general
     L->b substitution and the f1 permutation are integrated into the POCS.
     Cost at n=7: substitution ~6e7 complex ops; R_b application ~1.8e8
     (sectors compositions of 7 into 5 parts; largest local transform
     R_0(7) is 6435-dimensional), 100-1000x below the team's forward-map
     estimate.
     n=7 CODE-BASIS VALIDATION (2026-12-07): after rebuilding the local
     transforms with n7_setup.pkl Qs, uniform orbits match the direct
     product formula to 5e-15 (t=0,4,7,13,15), and the full chain matches
     direct orbit_blocks for (0^6,1) 5.9e-16, (0^5,1,1) 9.2e-16, and
     (4,4,5,5,7,7,8) 1.5e-9.  Vectorized substitution (n7_subst.py,
     pair-multiplicity blocks) is op-by-op exact vs the slow maps and
     0.3 s per dense application after ~7 s precomputation.
     NUMERICAL CONDITIONING: Sub is Sym^7(U), cond(Sym^7(U))=6.455^7=4.67e5.
     The naive elementary-shear realization had uncontrolled growth and
     failed dense round trips (1e3-8e8).  RESOLVED (2026-12-07) by the
     stable SVD+Givens substitution (n7_subst_stable.py): M=U_s S Vh,
     unitary factors as norm-preserving Givens rotations, S as exact
     monomial weights; substitutions apply first-leftmost (U_s, S, Vh).
     Validation: uniform forward vs ord*PiU 9.6e-15; sparse vs shear
     3.9e-14; substitution round trip 1.5e-14; full chain round trip
     2.2e-11; uniform forward vs B_b(PiU) 1.2e-14; 4.7 s per transform.
     The block-space f1 involution T P T^{-1} is numerically usable, and
     its involution/projection checks pass to 1e-14.
     F1-POCS RESULT (30 iters, from the verified R1+W1 point): DIVERGES,
     joint eq 9.6e-8 -> 5.7e4, mineig -> -6e4.  Cause: (I+U)/2 is an
     OBLIQUE projection (T is not unitary); on the W1 point
     ||U x||/||x||=293 and the projection amplifies ~1e2 per application,
     so cyclic projections are not nonexpansive.  This is an algorithm
     failure, NOT evidence of infeasibility.  Correct approaches: the
     orthogonal projection onto T(fix P) needs the normal equations with
     Gram T^dag T (cond ~ cond(T)^2, ill-conditioned), or a primal-dual /
     convex feasibility optimization using T and its adjoint T^dag with
     c=(I+P)c/2 enforced exactly, or PSD-preserving block congruences to
     equilibrate the metric.
     ADJOINT T^dag NOW IMPLEMENTED (2026-12-07): the pair-substitution
     adjoint is the conjugate transpose of the symmetric-power matrix per
     split block; unitary adjoints apply D^dag then the pair adjoints in
     reverse order.  Validated: <Sc,x>=<c,S^dag x> 3.1e-15;
     B-adjoint 1.9e-15; <Tc,x>=<c,T^dag x> 1.2e-14 (T^dag ~2.6 s).
     This enables metric-correct primal-dual feasibility methods (CP with
     separate duals for affine/PSD/support and c=(I+P)c/2 exact) or a
     Farkas dual-certificate search, both using only T and T^dag.
     INVERSE-FREE FARKAS DUAL (2026-12-07): for the primal x=Tc,
     c in fix(P), Ax=b, x in PSD, x in support S0, the Lagrangian gives
     the dual feasibility
         T^dag M = T^dag A^dag y + (I - P^dag) z,   M >= 0 blockwise,
     with objective b.y.  Only T and T^dag appear (no T^{-1});
     z lies in the -1 eigenspace of P^dag (dim 84722).  A certificate
     search is a conic feasibility problem in (y,z,M) and is the
     inverse-free route for a future run (not executed here).
     NORM ESTIMATE (power iteration): ||T|| >= 4.34e6 (true norm likely
     ~1e7), cond(T) >= ~1e10.  Chambolle-Pock step sizes must satisfy
     sigma*tau < 1/||T||^2 ~ 5e-14, so first-order primal-dual or
     gradient/dual-ascent methods need a prohibitive number of iterations.
     Therefore a decisive f1-level (full ell=2) run REQUIRES
     PRECONDITIONING: PSD-preserving block congruences X->DXD and
     coefficient scalings c->Ec (f1 becomes an involution projection for
     E^{-1}PE; rows transform consistently), with D,E chosen to equilibrate
     T'=DTE via sampled rows/columns computed with T and T^dag.
     COLUMN-NORM EXPERIMENT (2026-12-07): uniform-orbit column norms
     ||T e_{t^7}|| span 1.0 to 2.52e4 over t=0..15 (~4 orders).  The
     multiplicative model ||T e_o||~prod_s f(t_s) FAILS on mixed orbits
     (actual/model = 2.65, 4.58, 42.5, 2.54, 1.47): the symmetric
     projection/arrangement structure matters, so a simple per-site
     diagonal E is crude, and per-orbit equilibration is too costly
     (~1-5 s x 170k).
     LOCAL EQUILIBRATION FAILS (2026-12-07): the block congruence
     D_rho=1/sqrt(diag(x0)) (normalizing the W1 point's PSD diagonals)
     gives a preconditioned involution amplification of 4.55e11 versus
     3.57e2 unpreconditioned -- WORSE by 1e9, because tiny diagonal
     entries make D huge and amplify off-diagonal parts.  This diagonal
     choice is unusable; a good preconditioner remains an open research
     problem (the multiplicative model also failed, up to x42).
     STATUS: full ell=2 (R1+W1+f1) feasibility UNDECIDED.  The transform
     is algebraically validated but numerically ill-scaled (||T||>=4.3e6);
     the oblique POCS diverges and simple equilibration fails.  AME(8,4)
     remains OPEN; no claim of solution or of impossibility.  A decisive
     computation requires a better preconditioned or dual formulation
     than those implemented here.
     NON-NORMALITY FINDING (2026-12-07): U=V^{-1} is diagonalizable
     (residual 2.5e-15) with eigenvalue moduli in [1.7385,3.5157]
     (spread 2.022; 2.022^7=138.3) and eigenvector-matrix condition 5.68,
     while its singular-value spread is 6.455 (6.455^7=4.67e5).  The
     substitution Sym^7(U) is STRONGLY NON-NORMAL: the enormous
     amplification/conditioning comes from the eigenbasis changes, not
     from the eigenvalue magnitudes.  Concrete preconditioning avenue:
         T = (B D_b^{-1} E) Lambda (E^{-1} D_L),  E=Sym^7(W),
     with Lambda diagonal of spread ~138.
     BALANCED-COORDINATE RESULTS (2026-12-07): with the eigenfactorization
     S=W Lambda W^{-1} (validated 2.1e-14; cond W=5.68) and balanced
     coordinates c~=Lambda^{-1/2}E^{-1}c, the transformed forward map is
     T~=B D_b^{-1}E Lambda^{1/2} with ||T~|| ~ 53 by power iteration
     (0.50 -> 48.3 -> 53.0), versus ||T||>=4.3e6.  T~^dag is validated to
     7.9e-16, and the f1 involution P~=Lambda^{-1/2}E^{-1}PE Lambda^{1/2}
     amplifies by only 0.79 on the W1 point (vs 293 in block coordinates).
     Chambolle-Pock with sigma=tau~0.9/L is therefore viable;
     n7_cp_balanced.py (proj_K by Dykstra, proj_W~=(I+P~)/2) was launched
     for 100 iterations; it was then stopped by the system memory-pressure
     reaper and, per the system instruction, is not restarted without an
     explicit request.  Decision: convergence -> f1-level feasible (no
     no-go); stalling -> suggestive only; a dual certificate is needed for
     a proof.
     LOW-MEMORY n=4 VALIDATION (2026-12-07): the genuine PSD witness is
     x_avg=c_avg@T4 (Hermitian 5.3e-16, PSD mineig -3.45e-16, c[0]=1; the
     older n4_ame44_state_blocks.npy is NOT the witness, mineig -20.9).
     The f1-augmented POCS (f1 projection, c[0]=1, PSD via T4/solve) from
     a 10% perturbation converges monotonically: f1 residual
     8.4e-3 -> 1.5e-4, c0 deviation 4.2e-3 -> 1.1e-4 over 39 iterations,
     mineig ~ -1e-16, ||x|| stable.  This validates the f1-augmented
     alternating-projection machinery in the well-conditioned regime
     (cond T4=4e3; n=7 conditioning is addressed by the balanced
     eigencoordinates ||T~||~53).  AME(8,4) remains OPEN; the n=7
     f1-level feasibility is still UNDECIDED.  Whether the full relaxation with f1 is infeasible remains
     undecided; AME(8,4) remains OPEN.

## Why the full ell=2 relaxation is not completed

The remaining requirements are Eq65/f1 and the difference zeros.  The
product-form per-orbit estimates (weight-2 ~20-50 CPU hours, weight-3
~weeks, Eq65 ~1e10+ operations per forward application) are superseded by
the fast factorized transform above: one full transform application costs
~2.4e8 complex operations (substitution ~6e7 + structured R_b ~1.8e8), and
the code-basis algebra is validated.  However, the transform is
ill-conditioned numerically: cond(Sym^7(U))=(cond U)^7=4.67e5, the dense
round trip fails, and the f1 involution TPT^{-1} squares the conditioning.
The ell=2 f1-POCS therefore requires a numerically stable formulation
(equilibrated basis, extended precision, or a primal-dual scheme avoiding
T^{-1}) before it can decide feasibility.  The qubit (7,1,4)_2 no-go of
arXiv:2408.10323 is proved at this same ell=2 level; the ququart ell=2
level remains UNDECIDED.

## Code inventory (all in this directory)

- Gate 1 (n=4 control): n4_local_and_schur.py, n4_blocks_test.py,
  n4_sdp_constraints.py, n4_sdp_solve*.py; validated block formula and SDP.
- n=7 blocks and Schur bases: n7_setup.py (815 blocks, 75 Q_lambda bases),
  youngq.py (sparse Young symmetrizers + range finding).
- Constraint elements (product formula): n7_build_constraints.py (validated
  by exact traces: Tr M2 = Tr D = 1, Tr M0 = delta, Tr C4 = 16^7).
- R0/R1 feasible points: n7_pocs.py, n7_verify_pocs.py,
  n7_pocs_purezero.py (single-letter support projection), n7_pint.py.
- Difference-zero diagnostics: n7_check_diffzeros.py.
- Weight-1 orbit blocks: n7_w1_orbits.py -> n7_w1_orbits.npy (364 x 170544).
- Joint-Gram W1 POCS: n7_pocs_w1_gram.py (build / run), rows memmap
  n7_w1_rows.dat, Gram n7_w1_G.npy, Ginv n7_w1_Ginv.npy,
  solution n7_w1_gram_solution.npy. Verification: n7_verify_w1.py.
- Sequential (slow) variants: n7_pocs_w1.py, n7_pocs_w1_lean.py.
- Dual/Farkas scripts: n4_dual_sdp_test.py (validated, optimum 0 on the
  feasible control), n7_dual_sdp.py (R0).
- Variational parent route: parent_projection_search.py (AME(8,7) RS code
  state; p_max = 8.0e-6 vs sufficient target 0.1066).
- Results: results_gate2_status.txt (sections 1-15), paper
  ../../paper/ame84_note_v56.pdf (22 pages).

## Resume points

- Cheapest next strengthening: weight-2 orbits with small arrangement
  counts (e.g. {u,v,d^5}, {u,v,d^4 d'}: 48 non-commuting u,v pairs times 9
  diagonal multisets = 432 orbits, 15,120 arrangements; a few CPU hours),
  then extend the joint-Gram system.
- Decisive (but currently out of reach): all 5,103 non-commuting zeros plus
  Eq. 65, or a fast forward/inverse Wedderburn transform for the orbit
  coefficients.
- The variational route requires a parent AME(8,d) (d>4) with a
  scalar-compression projection for every 4-cut
  (Pi_A U_A Pi_{A^c}^T U_A^dag Pi_A proportional to Pi_A); no such parent is
  known; the RS(8,7) parent fails the maximal-probability sufficient test.

## Honest bottom line

AME(8,4) remains OPEN. This project proved that the computable relaxation
levels (R0, R1, R1 + all weight-1 zeros) are feasible, so they cannot
certify nonexistence; the full ell=2 level is undecided and currently
beyond the implementation. No construction and no nonexistence proof exist.
