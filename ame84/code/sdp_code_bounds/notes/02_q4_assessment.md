# Applicability of arXiv:2408.10323 to [[8,0,5]]_4 = AME(8,4)

## 1. What changes for q=4 (local dimension D=4)

- Error basis: Heisenberg-Weyl operators P_a = X^{a_1}Z^{b_1} (x) ...,
  a_i,b_i in Z_4. There are Q^n = (D^2)^n = 16^8 labels.
- The letters are unitary, not Hermitian: e_a^* = e_{a^{-1}}, e_a^* e_a = 1,
  but e_a^4 = 1 and e_a e_b = i^{B(a,b)} e_b e_a with B(a,b) in Z_4.
  They are not quasi-Clifford generators (which require alpha_i^2 = k_i and
  pairwise commutation/anticommutation with signs +/-1).
- The swap identity and MacWilliams normalization change:
  (1,2) = D^{-n} sum_E E (x) E^dag, purity normalization (D^n/K)^{m-1},
  and B_j = D^{-n} sum_i K_j(i;n,Q) A_i with Q = D^2 = 16 Krawtchouk
  polynomials. This was verified numerically on random states for D=4,n=2
  (scripts/qudit_macwilliams_check.py; differences ~1e-15).
- Completeness: the sufficiency proof uses Gastineau-Hills' quasi-Clifford
  classification. It does not apply to the order-4 Heisenberg-Weyl algebra.
  The paper explicitly leaves qudit generalization open (tex line 3095).
  Hence for q=4 only the relaxation direction (code => hierarchy feasible) is
  available, not the converse/convergence statement.

## 2. Sizes for n=8, q=4, K=1

- Pauli letters: Q^n = 16^8 = 4,294,967,296.
- Low-weight error constraints (weights 1..4): sum_w C(8,w) 15^w = 3,739,170.
- Level-1 state-monomial moment matrix: ~2*Q^n + 1 = 8,589,934,593 dimensions
  (bare letters plus expectation letters), before products of expectations.
- Level-2: products of two expectation letters alone number ~Q^{2n} = 16^16
  ~ 1.84e19; the moment matrix is impossible even to index.
- Lovasz Gamma matrix: Q^n x Q^n = 16^16 ~ 1.84e19 entries.
- The target state space is C^{D^n} = C^{65536}; the 4-party marginals are
  256 x 256. K=1 means the code projector is rank 1, but does NOT reduce the
  physical state space or the Pauli-label set.

## 3. Symmetry-reduction sizes (scripts/orbit_counts.py)

Qubit Pauli labels per site: GF(4) = Z_2^2, local symmetry GL(2,2) ~ S_3 (order 6).
  - single-label orbits: 2 (0 and the 3 nonidentity labels)
  - pair orbits: 5
  - multisets of 5 pair-orbit types of length n=7: C(11,4) = 330,
    exactly equal to |II(4,7)| = 330. This is why the qubit Terwilliger
    reduction is O(n^4) and tractable.

Ququart Pauli labels per site: Z_4^2.
  - GL(2,Z_4) order 96; Sp(2,Z_4) order 48 (the local Clifford group mod phases)
  - single-label orbits under either group: 3 (identity; 12 primitive vectors;
    3 order-2 vectors)
  - pair orbits under Sp(2,Z_4): 16
  - multisets of 16 pair-orbit types of length n=8: C(23,15) = 490,314.
  - under the larger group {S in GL(2,Z_4): S^T J S = +/- J} = GL(2,Z_4)
    (order 96): 15 pair orbits, C(22,14) = 319,770 variables.
  - so a Clifford-invariant ansatz has ~3.2e5 to ~4.9e5 free entries depending
    on the exact symmetry group (unitary vs possibly antiunitary). No block
    diagonalization is known in either case.
  - Full 16-ary Hamming scheme H(8,16) Terwilliger variables: |II(16,8)| = 495.
    This is tractable, but S_15 wr S_8 does NOT preserve the Heisenberg-Weyl
    multiplication/phases, so this reduction is not a symmetry of the qudit
    algebraic constraints. It is valid only for the weight-only relaxation.

## 4. Numerical results

Validation (qubit, scripts/terwilliger_lovasz.py and lovasz_x_scaled.py):
  - Dual Lovasz SDP for n=7, delta=4: status optimal, objective 1.0
    (artificial bound), max |y=0| residual 1.39e-15, max linear residual
    1.11e-14, min eigenvalue 3.60e-2. This is a valid numerical infeasibility
    certificate, independently reproducing the paper's refutation of
    ((7,1,4))_2. (The authors' 0.58 is a non-optimal feasible point.)
  - Full symmetry-reduced primal, n=7, delta=4, with the qubit anticommutation
    zeros x=0 for t-p odd: SCS status INFEASIBLE.
  - Same primal WITHOUT the anticommutation zeros: status optimal
    (feasible), residual 1.1e-8. Thus the anticommutation zeros are essential
    to the (7,1,4) refutation.
  - Controls: n=6, delta=4 (AME(6,2) exists) feasible; n=8, delta=5 qubit
    (AME(8,2) does not exist) infeasible.

Qudit (q=16, D=4) with the *valid* weight-only relaxation (no commutation zeros;
row sums, MacWilliams/KL, pure zeros, PSD, Terwilliger blocks):
  - n=4, delta=3 control: optimal, residual 7.6e-13.
  - n=6, delta=4 control: optimal, residual 9.2e-9.
  - n=8, delta=5 target: optimal, max equality residual 3.60e-8,
    min block eigenvalue -3.60e-8. FEASIBLE (at solver tolerance).
  - This is consistent with the rigorous feasible point below.

Rigorous feasible point for the weight-only relaxation:
  - Grassl-Gulliver (ISIT 2008): for q=2^m there exist Euclidean self-dual MDS
    codes [2k,k,k+1]_q for all k=1,...,2^{m-1}. For q=16, k=4: a self-dual
    [8,4,5]_16 code exists.
  - Explicit code found by random search and verified
    (scripts/gf16_selfdual_mds.py, scripts/verify_selfdual_code.py):
      G = [I_4 | A],
      A = [[10,13,2,4],[7,8,2,12],[6,15,13,5],[10,11,12,12]] over GF(16),
      A A^T = I, G G^T = 0,
      weight distribution A = [1,0,0,0,0,840,4620,21000,39075]
      (matches the MDS distribution), |C| = 16^4 = 65536 = D^8,
      MacWilliams fixed point holds.
  - The incidence matrix Gamma = chi chi^T is PSD, has all pure-code zeros
    (minimum Hamming distance 5), satisfies the row-sum constraints
    (|C| = D^n), the structural constraint Gamma_a0 = Gamma_aa, and the
    KL/MacWilliams constraints (self-dual weight enumerator). Averaging over
    Aut_0(16,8) preserves PSD and all these constraints, and the Terwilliger
    block diagonalization then gives PSD blocks. Hence the weight-only
    symmetry-reduced relaxation is feasible. It cannot certify nonexistence.

Invalid surrogate (NOT a valid qudit relaxation):
  - Imposing the qubit-style x=0 for t-p odd in the q=16 scheme gives
    INFEASIBLE (scaled primal, SCS). Since the Heisenberg-Weyl local
    commutator is i^{B(a_i,b_i)}, not (-1)^{[a_i != b_i]}, this condition is
    not implied by the qudit algebra and must not be used as a certificate.
    It is suggestive that a correct phase-aware refinement could be strong.

## 5. Direct 65536-dimensional formulation and Schur-Weyl (task item 4)

- The AME constraints (all 4-party marginals I/256) are linear in rho and
  invariant under local U(4)^8 and S_8. Without purity the SDP is trivially
  feasible (rho = I/65536).
- Schur-Weyl for (C^4)^{otimes 8}: 15 U(4) irreps (partitions of 8 with <=4
  parts). The commutant of U(4) is C[S_8] (dimension 8! = 40320); under S_8
  as well, 22 conjugacy-class parameters. U(4)-invariant operators have
  dimension 40320; S_8-invariant operators have dimension sum_lambda
  (dim V_lambda)^2 = 490314 (= C(23,15), scripts/schur_weyl_sizes.py).
- The linear marginal+PSD+trace SDP in this reduced space is tiny and
  feasible. The obstruction is the purity constraint tr(rho^2)=1, which is
  quadratic/nonconvex. Linearising it via two copies is precisely the
  multi-copy moment hierarchy already tested by the group: feasible at
  level 2 for (8,4) and even at level 2.5 for the nonexistent (7,2).
- Conclusion: Schur-Weyl reduction does not remove the purity obstruction;
  it only makes the linear relaxation trivially feasible.

## 6b. Equivalent ((7,4,4))_4 formulation (K=4, n=7)

AME(8,4) is equivalent (Huber-Grassl) to a pure ((7,4,4))_4 code: a
4-dimensional subspace Q of (C^4)^{otimes 7} with projector P satisfying
P E P = c(E) P for all operators E nontrivial on <=3 ququarts.  The encoding
isometry is W: C^4 -> (C^4)^{otimes 7} (16384 x 4), W^dag W = I_4, and
W^dag E W = (Tr E / 4) I_4 for all weight<=3 Pauli errors E.

The paper's hierarchy is stated for ((n,K,delta))_2 qubit codes, not
((n,K,delta))_q.  Its general SDP Eq. (sdpx_relax) and dual Eq. (dual_solall)
do support arbitrary K (the paper applies them to K=9 and K=5), but the
qubit-specific quasi-Clifford completeness and the 2^n constants remain.

Size comparison (the 7-party form is smaller in every measure):
  - Pauli labels: 16^7 = 268,435,456 vs 16^8 = 4,294,967,296 (16x)
  - Lovasz Gamma entries: 16^14 ~ 7.2e16 vs 16^16 ~ 1.84e19 (256x)
  - KL constraints (wt<=3 / wt<=4): 122,955 vs 3,739,170 (30x)
  - weight-only symmetry-reduced SDP: |II(16,7)|=330 vars, 20 blocks,
    blockdim 70, 109 free after pure zeros
    vs |II(16,8)|=495 vars, 25 blocks, blockdim 95, 112 free.
    (|II(q,n)| depends only on n, not q.)
  - full Clifford-reduced ansatz: 170,544 (Sp) / 116,280 (GL) for n=7,
    vs 490,314 / 319,770 for n=8.

I implemented the general-K weight-only relaxation (scripts/lovasz_x_K.py;
validated at K=1 against the previous results and at K=4 on the known
[[4,2,2]]_2 code, which is feasible with residual 4.5e-9).  Result for
((7,4,4))_4, q=16, D=4, K=4, delta=4: status optimal (feasible), max equality
residual 1.42e-8, min block eigenvalue -1.42e-8.  So the smaller 7-party
weight-only relaxation is also feasible and gives no certificate.
The invalid qubit-parity surrogate (x=0 for t-p odd) is again infeasible
(scaled primal, SCS), but remains invalid for qudits.

## 6c. Verdict (updated for the ((7,4,4))_4 form)

In its published form the hierarchy cannot certify nonexistence of AME(8,4):
- completeness is qubit-only (quasi-Clifford),
- no level of the direct qudit hierarchy is tractable (>=1e10 at level 1 for
  the 8-party form; 16x smaller but still ~5e8 for the 7-party K=4 form),
- the published O(n^4) Terwilliger reduction does not apply to the qudit
  Clifford group (n=7: 1.2e5-1.7e5 variables; n=8: 3.2e5-4.9e5; unknown
  block structure),
- the tractable weight-only Hamming-scheme relaxation is feasible in both
  formulations: provably via an explicit Euclidean self-dual [8,4,5]_16 MDS
  code for the 8-party K=1 form, and numerically (residual 1.4e-8) for the
  7-party K=4 form; neither gives a certificate,
- the qubit Lovasz strength comes from anticommutation zeros which have no
  straightforward qudit analogue for non-Hermitian Heisenberg-Weyl letters.

Missing ingredients for a future certificate:
(a) a valid phase-aware qudit Lovasz/moment relaxation using the symplectic
    form B(a,b) mod 4 (e.g. via Hermitian real/imaginary parts), and
(b) a symmetry reduction under Sp(2,Z_4) wr S_n (n=7: 170,544 / n=8: 490,314
    pair-orbit variables for Sp; 116,280 / 319,770 for GL; block structure
    via representation theory of Sp(2,Z_4) and S_n), and
(c) exact/rational dual certificates.
