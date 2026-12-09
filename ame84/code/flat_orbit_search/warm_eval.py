"""Evaluate two phase warm starts on every packed Hadamard base, without optimization.

  direct : H = e^{i alpha*} B e^{i beta*}  (phases learned on Sylvester)
  matched: iterative rank-1 phase alignment of H* conj(B) to the 32/35 state H*,
           i.e. the phases that make D1 B D2 closest (entrywise) to H*.
"""
import sys
import numpy as np

MY = r"D:\lefttosolve\agents\flat_orbit_search"
sys.path.insert(0, MY)
from ame_core import devs_H

pack = np.load(MY + r"\hf_bases_pack.npz")
z = np.load(MY + r"\best_syl_refined.npz")
A = np.asarray(z["alpha"]); Bph = np.asarray(z["beta"])
Hstar = np.asarray(z["H"], dtype=np.complex128)


def match_phases(B, Hstar, iters=12):
    """Best rank-1 phase approximation e^{i(a_r+b_c)} ~ Hstar * conj(B)."""
    M = Hstar * np.conj(B)
    a = np.zeros(256); b = np.zeros(256)
    for _ in range(iters):
        a = np.angle((M * np.exp(-1j * b)[None, :]).sum(axis=1))
        b = np.angle((M * np.exp(-1j * a)[:, None]).sum(axis=0))
    return a, b


rows = []
for name in pack.files:
    base = np.asarray(pack[name], dtype=np.complex128)
    d0 = devs_H(base)
    Hw = np.exp(1j * A)[:, None] * base * np.exp(1j * Bph)[None, :]
    dw = devs_H(Hw)
    am, bm = match_phases(base, Hstar)
    Hm = np.exp(1j * am)[:, None] * base * np.exp(1j * bm)[None, :]
    dm = devs_H(Hm)
    rows.append(dict(name=name, bare_good=int((d0 < 1e-9).sum()),
                     bare_tot=float(d0.sum()),
                     warm_good=int((dw < 1e-9).sum()),
                     warm_tot=float(dw.sum()),
                     match_good=int((dm < 1e-9).sum()),
                     match_tot=float(dm.sum()),
                     am=am, bm=bm,
                     match_H=Hm, match_devs=dm))
    print(f"{name:32s} bare g{int((d0<1e-9).sum()):2d} {256*d0.sum():7.2f} | "
          f"direct g{int((dw<1e-9).sum()):2d} {256*dw.sum():7.2f} | "
          f"matched g{int((dm<1e-9).sum()):2d} {256*dm.sum():7.2f}", flush=True)

rows.sort(key=lambda r: -max(r["warm_good"], r["match_good"]))
print("\nBest warm starts:")
for r in rows[:8]:
    print(f"  {r['name']:32s} direct g{r['warm_good']} {256*r['warm_tot']:.2f} "
          f"| matched g{r['match_good']} {256*r['match_tot']:.2f}")
np.savez_compressed(MY + r"\hf_warm_starts.npz",
                    **{f"{r['name']}__a": r["am"] for r in rows},
                    **{f"{r['name']}__b": r["bm"] for r in rows})
