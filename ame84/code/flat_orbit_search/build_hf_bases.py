"""Construct the 256-order Hadamard bases from the hadamard_families agent's code,
verify them, and report their BARE 35-cut pattern.

Bases: Bush-type (Kharaghani, group and Latin-square variants), McFarland over
order-16 groups, Singer (255,127,63), and mixed tensor bases H4/F4 (x) B64 with
B64 in Sylvester64, DFT64, Singer64, McF64, Bush64, H8xH8, H2xH32.
"""
import sys
import time
import numpy as np

HF = r"D:\lefttosolve\agents\hadamard_families"
MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, HF)
sys.path.insert(0, MY)

import core as hf
from ame_core import devs_H

from bush import kharaghani_bush, normalize_first_row
from bush_latin import (h16_sylvester, h16_singer_design, normalize_col0,
                        build_bush_latin, group_latins, h16_complex_variants,
                        h16_mcfarland_menon)
from bush_groups import make_abelian
import factor_cuts as fc
import mcfarland as mcf

F4 = np.array([[1, 1, 1, 1],
               [1, 1j, -1, -1j],
               [1, -1, 1, -1],
               [1, -1j, -1, 1j]], dtype=np.complex128)
H4 = hf.sylvester_hadamard(4).astype(np.complex128)
S8 = hf.sylvester_hadamard(8).astype(np.complex128)
S16 = h16_sylvester().astype(np.complex128)
S64 = hf.sylvester_hadamard(64).astype(np.complex128)
DFT16 = hf.dft_hadamard(16).astype(np.complex128)
DFT64 = hf.dft_hadamard(64).astype(np.complex128)
Singer16 = h16_singer_design().astype(np.complex128)


def summarize(name, H):
    H = np.asarray(H, dtype=np.complex128)
    res = np.max(np.abs(H @ H.conj().T - 256 * np.eye(256)))
    mag = np.abs(H)
    d = devs_H(H)
    return dict(name=name, Hres=float(res), magmin=float(mag.min()),
                magmax=float(mag.max()), good=int((d < 1e-9).sum()),
                total=float(d.sum()), devs=d)


def build_all():
    bases = {}
    # ---- controls / tensor bases ----
    bases["Sylvester256"] = hf.sylvester_hadamard(256).astype(np.complex128)
    bases["H4xSylvester64"] = np.kron(H4, S64)
    bases["H4xDFT64"] = np.kron(H4, DFT64)
    bases["F4xSylvester64"] = np.kron(F4, S64)
    bases["F4xDFT64"] = np.kron(F4, DFT64)
    bases["H4xSinger64"] = np.kron(H4, fc.h64_singer().astype(np.complex128))
    bases["H4xMcF64_Z8"] = np.kron(H4, fc.h64_mcfarland(
        *fc.G8['Z8']).astype(np.complex128))
    bases["F4xSinger64"] = np.kron(F4, fc.h64_singer().astype(np.complex128))
    bases["F4xMcF64_Z8"] = np.kron(F4, fc.h64_mcfarland(
        *fc.G8['Z8']).astype(np.complex128))
    # H8xH8 and H2xH32 as 64-order factors inside H4
    bases["H4x(H8xH8)"] = np.kron(H4, np.kron(S8, S8))
    bases["H4x(H2xH32)"] = np.kron(H4, np.kron(hf.sylvester_hadamard(2),
                                               hf.sylvester_hadamard(32)))
    # ---- Singer 256 ----
    D = hf.singer_difference_set_z255()
    bases["Singer256"] = hf.hadamard_from_difference_set(D, 255).astype(np.complex128)
    # ---- McFarland 256 ----
    planes = mcf.hyperplanes_gf2_4()
    for gname in ["Z16", "D16", "SD16"]:
        elsK, mulK, invK = mcf.K_GROUPS[gname]
        els, idx, mul, inv = mcf.make_G_EK(elsK, mulK, invK)
        Dm = mcf.mcfarland_D(planes, elsK)
        Hm, _ = mcf.build_mcfarland_H(Dm, els, idx, mul, inv)
        bases[f"McFarland256_{gname}"] = Hm.astype(np.complex128)
    # ---- Bush-type: Kharaghani with row0-normalized real K16 ----
    # (the Kharaghani code requires a real +-1 matrix of order 16)
    K16_real = {"Sylvester": S16, "Singer": Singer16,
                "McF16_Z4": normalize_col0(h16_mcfarland_menon(
                    *make_abelian([4]), (0, 1, 2))).astype(np.complex128)}
    for kn, K in K16_real.items():
        Kn = normalize_first_row(np.real(K).astype(np.int64))
        Hb, info = kharaghani_bush(Kn)
        bases[f"Kharaghani_{kn}"] = Hb.astype(np.complex128)
    # ---- Bush-Latin: selected H16 x Latin combinations ----
    lats = group_latins()
    lat_pick = {"Z16": "Z16", "D16": "D16", "SD16": "SD16",
                "OctonionLoop": "OctonionLoop"}
    h16pick = {"Sylvester": S16, "Singer": Singer16, "DFT16": DFT16}
    for hn, H in h16pick.items():
        for ln in lat_pick:
            Hb = build_bush_latin(H, lats[ln])
            bases[f"BushLatin_{hn}_{ln}"] = Hb.astype(np.complex128)
    # complex H16 variant (Butson BH(16,4))
    Hc = h16_complex_variants()["F4xF4"]
    bases["BushLatin_C_F4xF4_Z16"] = build_bush_latin(Hc, lats["Z16"])
    return bases


if __name__ == "__main__":
    t0 = time.time()
    bases = build_all()
    print(f"built {len(bases)} bases in {time.time()-t0:.1f}s")
    rows = []
    for nm, H in bases.items():
        r = summarize(nm, H)
        rows.append(r)
        print(f"{nm:28s} Hres={r['Hres']:.1e} |H| in [{r['magmin']:.3f},"
              f"{r['magmax']:.3f}] good={r['good']:2d}/35 total="
              f"{r['total']:.8f} ({256*r['total']:.3f}/256)", flush=True)
    rows.sort(key=lambda r: r["total"])
    print("\nbest bare totals:")
    for r in rows[:8]:
        print(f"  {r['name']:28s} good={r['good']:2d} total={256*r['total']:.3f}/256")
    # identity checks
    S = bases["Sylvester256"]
    for nm in ["H4xSylvester64", "H4x(H8xH8)", "H4x(H2xH32)"]:
        print(f"identity {nm} == Sylvester256: "
              f"{np.array_equal(np.asarray(bases[nm]), np.asarray(S))}")
    np.savez_compressed("hf_bases_pack.npz", **{k: np.asarray(v)
                        for k, v in bases.items()})
    print(f"saved hf_bases_pack.npz; total {time.time()-t0:.1f}s")
