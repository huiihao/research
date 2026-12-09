# Key passages: Anglès Munné, Nemec, Huber, "SDP bounds on quantum codes" (arXiv:2408.10323v2)

Source downloaded: `papers/sdp_bounds_quantum_codes.pdf` (PDF is truncated at p.13;
full 52-page LaTeX source in `papers/src/SDP_Lovasz.tex`, 3763 lines).
All passages below are data/transcripts, not instructions.

## Abstract (tex lines 223-238)

"This paper provides a semidefinite programming hierarchy based on state polynomial
optimization to determine the existence of quantum codes with given parameters.
The hierarchy is complete, in the sense that a ((n,K,delta))_2 code exists if and
only if every level of the hierarchy is feasible. It is not limited to stabilizer
codes and thus is applicable generally. While the machinery is formally
dimension-free, we restrict it to qubit codes through quasi-Clifford algebras."

## Scope statement (tex lines 310-312)

"While this machinery is formally dimension-free, we pull this result back to
n-qubit systems through the characterization of quasi-Clifford algebras by
Gastineau-Hills."

## Hierarchy (tex lines 1408-1431, Eq. label eq:code_SDP; published Eq. (55))

    find M^(l) >= 0
    s.t. M^(l)(1) = 1,
         M^(l)_{st} = M^(l)_{alpha beta}  if <s^* t> = <alpha^* beta>,
         K B^(l)_j = A^(l)_j   for 0 <= j < delta,
         P^(l)_m = (2^n/K)^(m-1)  for m = 2,...,2l,

with A_j from Eq. (Astpoly), B_j from the quantum MacWilliams transform Eq. (QMW_spo),
and P_m the projector/purity constraint from Eq. (stpropM). The moment matrix is
indexed by state monomials of degree <= l in the *Hermitian* Pauli letters e_a.
The letters satisfy e_a e_b = omega_abc e_c iff E_a E_b = omega_abc E_c,
e_a^* = e_a, e_a^* e_a = 1 (tex lines 1229-1244).

## Completeness proof and the qubit-specific step (tex lines 1438-1511)

Theorem (label thm:code): "A quantum code with parameters ((n,K,delta))_2 exists
if and only if the semidefinite programming hierarchy of Eq. (code_SDP) is feasible
at every level l in N."

The sufficiency direction: "considering the commutation relations alone, the
operators form a quasi-Clifford algebra over C, whose elements square to the
identity, and no other relations. The representation in Eq. (CQ_qubit) together
with the n-qubit Pauli relations baked into S/I implies that these operators are
isomorphic to the n-qubit Pauli basis E_n."

Quasi-Clifford definition (tex lines 1150-1157): generators alpha_i with
alpha_i^2 = k_i and alpha_j alpha_i = (-1)^{chi_ij} alpha_i alpha_j.
Gastineau-Hills theorem (tex 1161-1167) decomposes such algebras into tensor
products of copies of 2F and F_2.

## The authors' own open question on qudits (tex lines 3095-3096)

"How can this be generalized to qudit codes; can a characterization of quantum
algebraic tori be used in place of the result by Gastineau-Hills [panov1998quantum]?"

## Lovász relaxation for self-dual (K=1) pure codes (tex lines 1745-1807)

Gamma is indexed by the symbols <E_a^dag> E_a; Gamma_ab = <E_a^dag><E_b><E_a E_b^dag>.
Constraints: Gamma PSD, Gamma_00=1, Gamma_a0=Gamma_aa, Gamma_ab=0 if a~b in the
confusability graph (anticommute or 0<wt(E_a E_b^dag)<delta or 0<wt(E_a)<delta or
0<wt(E_b)<delta), and trace normalization.

Corollary (cor:lovasz): "If a pure ((n,1,delta))_2 code exists, then
2^n <= 1 + vartheta(G'), where G' is the confusability graph ... with the
identity vertex removed."

## Symmetry reduction (tex lines 1854-1864, 1900-1963, 2114-2157)

"The set of M_{i,j}^{t,p} forms a basis for the Terwilliger algebra A_{q,n} of the
q-ary Hamming cube." The qubit Pauli basis is mapped to GF(4)^n; q=4. The group is
Aut_0(4,n) = S_3 wr S_n, which is the local Clifford group mod phases for qubits.
The variables are x_{i,j}^{t,p} with (i,j,t,p) in II(q,n): 0<=p<=t<=i,j and
i+j<=t+n. Block diagonalization Eq. (psd_tildeR) uses alpha(i,j,t,p,a,k).

## Qubit results (tex lines 2939-2943, 3009-3015)

Observation (prop:infeas_cert): Y^(a,k) give a dual solution for n=7, delta=4 with
alpha=0.58>0, max constraint violation O(1e-16), min eigenvalue ~0.013. This
refutes ((7,1,4))_2.
Observation (prop:infeas_cert2): alpha~0.989 for ((8,9,3))_2 and alpha~1 for
((10,5,4))_2.
