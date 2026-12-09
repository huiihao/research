"""Reproduce known benchmarks before testing new families."""
import numpy as np
import core

print("numpy", np.__version__)
print("CUT_REPS:", core.CUT_REPS)

# 1. Sylvester H_256 = H_2^{otimes 8}
Hs = core.sylvester_hadamard(256)
assert np.array_equal(Hs @ Hs.T, 256 * np.eye(256, dtype=np.int64)), "Sylvester exact check failed"
print("Sylvester exact HH^T = 256 I: OK")
for order in ('msb', 'lsb'):
    core.summarize(Hs, f"Sylvester H2^8 (order={order})", order=order)

# 2. 256-point DFT
Hd = core.dft_hadamard(256)
print("DFT residual:", core.hadamard_residual(Hd))
for order in ('msb', 'lsb'):
    core.summarize(Hd, f"DFT_256 (order={order})", order=order)

# 3. Ququart Fourier F_4^{otimes 4} = BH(256,4)
Hf = core.fourier_ququart_power(4)
print("F4^4 residual:", core.hadamard_residual(Hf))
for order in ('msb', 'lsb'):
    core.summarize(Hf, f"F4^4 (order={order})", order=order)

# 4. Cyclic Singer (255,127,63) difference set in Z_255
D = core.singer_difference_set_z255()
print("Singer D size:", len(D))
for sign in (+1, -1):
    for tr in (False, True):
        H = core.hadamard_from_difference_set(D, 255, sign=sign, transpose=tr)
        ok = np.array_equal(H @ H.T, 256 * np.eye(256, dtype=np.int64))
        print(f"Singer sign={sign:+d} transpose={tr} exact HH^T=256I: {ok}")
        for order in ('msb', 'lsb'):
            core.summarize(H, f"Singer cyclic sign={sign:+d} T={tr} ({order})", order=order)
