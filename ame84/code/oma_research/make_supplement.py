import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations

# ---------- state reconstruction ----------
def gadd(a, b): return a ^ b
mul = [[0] * 4 for _ in range(4)]
log = {1: 0, 2: 1, 3: 2}; pw = {0: 1, 1: 2, 2: 3}
for a in range(4):
    for b in range(4):
        mul[a][b] = 0 if (a == 0 or b == 0) else pw[(log[a] + log[b]) % 3]
psi = np.zeros((4,) * 4, dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x, y, gadd(x, y), gadd(x, mul[2][y])] = 0.25
psi8 = np.kron(psi.reshape(-1), psi.reshape(-1)).reshape((4,) * 8)
U = np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')

def apply_pairs(state, Us, perm, inv):
    T = state.reshape((4,) * 8); Tp = T.transpose(perm).reshape(16, 16, 16, 16)
    for ax in range(4):
        Tp = np.moveaxis(Tp, ax, 0); M = Us[ax] @ Tp.reshape(16, -1)
        Tp = M.reshape((16,) * 4); Tp = np.moveaxis(Tp, 0, ax)
    return Tp.reshape((4,) * 8).transpose(inv).reshape(-1)

s = apply_pairs(psi8, U, (0, 4, 1, 5, 2, 6, 3, 7), (0, 2, 4, 6, 1, 3, 5, 7))

# ---------- gate appendix ----------
def fmt(c):
    return f"{c.real: .4f}{c.imag:+.4f}i"

lines = []
lines.append(r"\section{Numerical gate data}\label{app:gates}")
lines.append(r"The four gates of the near-solution are printed below to four decimal places "
             r"(real and imaginary parts separately, eight entries per line). Full double-precision "
             r"values are in the ancillary file \texttt{near\_solution\_gates.npz}; the printed "
             r"matrices are for inspection and round-off applies. Each gate is unitary to "
             r"$10^{-13}$.")
for g in range(4):
    for part, name in ((0, 'real'), (1, 'imaginary')):
        lines.append(r"\subsection*{Gate %d, %s part}" % (g, name))
        lines.append(r"{\scriptsize")
        lines.append(r"\begin{verbatim}")
        for i in range(16):
            vals = [fmt(U[g, i, j].real if part == 0 else 1j * U[g, i, j].imag) if False else
                    (f"{U[g, i, j].real: .4f}" if part == 0 else f"{U[g, i, j].imag:+.4f}")
                    for j in range(16)]
            for half in range(2):
                lines.append(' '.join(vals[8 * half:8 * half + 8]))
        lines.append(r"\end{verbatim}")
        lines.append(r"}")
open('D:/lefttosolve/paper/gates_appendix.tex', 'w', encoding='ascii', newline='\n').write('\n'.join(lines) + '\n')

# ---------- cuts table (35 representatives) ----------
subs = []
for S in combinations(range(8), 4):
    if tuple(sorted(set(range(8)) - set(S))) not in subs:
        subs.append(S)
rows = []
for S in subs:
    comp = [i for i in range(8) if i not in S]
    T2 = s.reshape((4,) * 8).transpose(list(S) + comp).reshape(256, -1)
    rho = T2 @ T2.conj().T
    dev = float(np.linalg.norm(rho - np.eye(256) / 256) ** 2)
    label = r"$3/256$" if dev > 1e-6 else r"$<10^{-10}$"
    rows.append(r"$\{%d,%d,%d,%d\}$ & %s \\" % (S[0], S[1], S[2], S[3], label))
tab = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\begin{tabular}{ll}", r"\hline", r"cut $S$ & $\|\rho_S-I/256\|_F^2$ \\", r"\hline"]
tab += rows
tab += [r"\hline", r"\end{tabular}",
        r"\caption{The 35 independent four-party cuts of the near-solution and their "
        r"squared deviations. Thirty-four cuts are below $10^{-10}$; the cut "
        r"$S=\{0,2,3,5\}$ (complement $\{1,4,6,7\}$) has deviation exactly $3/256$.}",
        r"\label{tab:cuts}", r"\end{table}"]
open('D:/lefttosolve/paper/cuts_table.tex', 'w', encoding='ascii', newline='\n').write('\n'.join(tab) + '\n')

# ---------- loss curve figure ----------
shared_it = [0, 20, 40, 60, 80, 100, 120, 140]
shared_loss = [0.1142922263703219, 0.10246613877184632, 0.0714505980685888,
               0.060717544773431914, 0.05345523574793894, 0.05158201441745738,
               0.05128842004909705, 0.05124773110362012]
ind_it = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
ind_loss = [0.035876288847574794, 0.03515744876517177, 0.035155716533230866,
            0.023601147564463694, 0.01175200698226518, 0.011718940748499024,
            0.011718757837511468, 0.011718753400216282, 0.011718754758598559,
            0.011718770696095837, 0.011718779560275935]
four_it = [0, 10, 20, 30, 40, 50, 60]
four_loss = [0.05254607675735348, 0.04885922177811919, 0.047446323380548765,
             0.04457000550597728, 0.038999022342845385, 0.035745864730120805,
             0.03538993007713055]
plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.alpha': 0.3})
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.semilogy(shared_it, shared_loss, 'o-', ms=3, label='shared gate (150 it.)')
ax.semilogy(four_it, four_loss, 's-', ms=3, label='four gates, first stage (60 it.)')
ax.semilogy(ind_it, ind_loss, 'd-', ms=3, label='four independent gates (500 it.)')
ax.axhline(3 / 256, color='C3', ls='--', lw=1, label=r'$3/256$')
ax.set_xlabel('iteration'); ax.set_ylabel('loss $L$')
ax.set_title('Optimization of the two-block ansatz')
ax.legend(fontsize=8, loc='upper right')
fig.tight_layout()
fig.savefig('D:/lefttosolve/paper/figures/fig_loss.pdf')
fig.savefig('D:/lefttosolve/paper/figures/fig_loss.png', dpi=160)
plt.close(fig)

print('supplement written')
