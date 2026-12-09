"""Which cuts are exactly good, across the constructed families?"""
import numpy as np
import core
from bush import normalize_first_row
from bush_groups import (make_z16, make_abelian, make_d16, make_q16, make_sd16, make_modular16)
from mcfarland import (hyperplanes_gf2_4, make_G_EK, mcfarland_D, build_mcfarland_H)
from bush_groups import build_group_bush

K16 = normalize_first_row(core.sylvester_hadamard(16))


def good_cuts(H):
    L = core.losses_from_H(H)
    return tuple(S for S in core.CUT_REPS if L[S] < 1e-9), L


def show(name, H):
    g, L = good_cuts(H)
    print(f"{name}: {len(g)} good cuts")
    for S in g:
        print("   ", S)
    return g


g_syl = show("Sylvester", core.sylvester_hadamard(256))
g_dft = show("DFT", core.dft_hadamard(256))
g_sing = show("Singer cyclic", core.hadamard_from_difference_set(
    core.singer_difference_set_z255(), 255))

els, mul, inv = make_sd16()
H_bush_sd = build_group_bush(K16, els, mul, inv)
g_bush = show("Bush(SD16)", H_bush_sd)

planes = hyperplanes_gf2_4()
elsK, mulK, invK = make_sd16()
elsG, idxG, mulG, invG = make_G_EK(elsK, mulK, invK)
D = mcfarland_D(planes, elsK)
H_mcf_sd, N = build_mcfarland_H(D, elsG, idxG, mulG, invG)
g_mcf = show("McFarland(SD16)", H_mcf_sd)

print()
print("Sylvester good set == DFT good set:", set(g_syl) == set(g_dft))
print("Sylvester good set == Singer good set:", set(g_syl) == set(g_sing))
print("Sylvester good set == Bush(SD16) good set:", set(g_syl) == set(g_bush))
print("Bush(SD16) good set == McF(SD16) good set:", set(g_bush) == set(g_mcf))

# Characterize Sylvester good cuts
def pattern(S):
    # membership vector on pairs (0,4),(1,5),(2,6),(3,7)
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
    return tuple((i in S) + (j in S) for (i, j) in pairs)

print()
print("pattern of Sylvester good cuts (one party from each pair -> (1,1,1,1)):")
for S in g_syl:
    print(S, pattern(S))
