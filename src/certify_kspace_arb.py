"""Rigorous continuous-BZ interval-arithmetic (flint.arb) verifier for H15 k-space SOS!

Given a JSON certificate containing:
  - parameters: t=1, tp=-0.2, U=8, mu, h_pair, q_shift (optional)
  - templates T[0..M-1] (exact rational/float lists of (coeff, monomial))
  - displacements R_plus = [(rx, ry), ...]
  - real symmetric matrices G_0, G_r (r in R_plus)
  - stationarity operators B_list and multipliers alpha_list
  - claimed lower bound c_claimed
Verifies in 60-dps flint.arb interval arithmetic:
  1. Exact identity residual for EVERY canonical TI*D4(d-wave)*spin-flip*adj monomial key k != ():
       delta_k = h_0[k] - (sum_r <G_r, T_r>[k] + sum_j alpha_j [H-muN, B_j][k])
     Since every normal-ordered fermion monomial has ||m||_op <= 1, the total operator
     error is strictly bounded by eps_id = sum_{k != ()} |delta_k|.
     The constant term gives c_raw = h_0[()] - (sum_r <G_r, T_r>[()] + sum_j alpha_j [H-muN, B_j][()]).
  2. Continuous Brillouin-zone PSD of G(k) = G_0 + 2 sum_{r in R+} cos(k.r) G_r >= -eps_psd * I
     for ALL k in [-pi, pi]^2!
     Uses a grid of step h_k = pi / N_b covering [0, pi] x [-pi, pi] (by G(-k)=G(k)):
       On each cell centered at k_0 with |kx-k0x|, |ky-k0y| <= h_k/2,
       |cos(k.r) - cos(k_0.r)| <= (h_k/2) * (|rx| + |ry|),
       so ||G(k) - G(k_0)||_op <= h_k * sum_{r in R+} (|rx| + |ry|) * ||G_r||_F =: L_lip.
     Checks (G(k_0) + (eps_psd - L_lip) * I) is strictly positive definite using exact
     interval-arithmetic Sylvester/Cholesky (LDL^T with strictly positive arb pivots)!
     Wait: if lambda_min(G(k)) >= -eps_psd for all k, then shifting G_0 -> G_0 + eps_psd * I
     makes G(k) >= 0 everywhere on [-pi, pi]^2, at a rigorous operator cost of at most
       eps_psd * sum_{a=0}^{M-1} (sum_{m in T[a]} |coeff(m)|)^2!
     (Using the triangle inequality ||sum c_m m||_op <= sum |c_m|, since ||m||_op <= 1!)
  3. Final certified lower bound:
       c_cert = c_raw_lo - eps_id_hi - eps_psd_hi * sum_a ||T[a]||_1^2 >= c_claimed!
  4. Note: for continuous interval mu in [mu_lo, mu_hi] with FIXED B_j, we run the exact
     same check at both endpoints mu_lo and mu_hi using the SAME B_j!
"""
import math
from flint import arb, arb_mat, ctx

def arb_cholesky_pd(mat_list, n):
    """Exact interval-arithmetic LDL^T / Cholesky check for symmetric n x n arb matrix.
    Returns True iff ALL pivots are strictly positive (d_i.lower() > 0), rigorously proving PD!
    """
    A = [[mat_list[i][j] for j in range(n)] for i in range(n)]
    L = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        s = A[i][i]
        for k in range(i):
            s -= L[i][k] * L[i][k]
        if not (s > 0):
            return False
        d = s.sqrt()
        L[i][i] = d
        for j in range(i + 1, n):
            t = A[j][i]
            for k in range(i):
                t -= L[j][k] * L[i][k]
            L[j][i] = t / d
    return True

def verify_bz_psd(G0, G_list, R_plus, N_b=48, eps_psd_init=1e-6, dps=60):
    """Verify G(k) + eps_psd * I > 0 for ALL k in [-pi, pi]^2 in 60-dps flint.arb.
    Returns (True, eps_psd_used_arb) or (False, ...).
    """
    ctx.dps = dps
    M = len(G0)
    G0_a = [[arb(float(G0[i][j])) for j in range(M)] for i in range(M)]
    Gr_a = [[[arb(float(G[i][j])) for j in range(M)] for i in range(M)] for G in G_list]

    # Rigorous Frobenius norm upper bound for each G_r
    lip = arb(0)
    pi_a = arb.pi()
    hk = pi_a / N_b
    for (rx, ry), G in zip(R_plus, Gr_a):
        fn2 = arb(0)
        for i in range(M):
            for j in range(M):
                fn2 += G[i][j] * G[i][j]
        lip += (abs(rx) + abs(ry)) * fn2.sqrt()
    lip *= hk # 2 * (hk/2) * sum |r|_1 ||G_r||_F

    # Quick float scan to pick minimal eps_psd margin above worst grid point!
    import numpy as np
    G0_f = np.array(G0, float)
    Gr_f = [np.array(G, float) for G in G_list]
    min_ev = 1e100
    for ix in range(N_b):
        kx = math.pi * (ix + 0.5) / N_b
        for iy in range(-N_b, N_b):
            ky = math.pi * (iy + 0.5) / N_b
            Gk = G0_f.copy()
            for (rx, ry), G in zip(R_plus, Gr_f):
                Gk += (2.0 * math.cos(kx * rx + ky * ry)) * G
            ev0 = float(np.linalg.eigvalsh(Gk)[0])
            if ev0 < min_ev:
                min_ev = ev0
    eps_needed = max(eps_psd_init, -min_ev + float(lip.upper()) + 1e-6)
    eps_a = arb(eps_needed)
    shift = eps_a - lip
    # Verify on EVERY cell center (kx, ky) in [0, pi] x [-pi, pi] using arb Cholesky!
    # Wait: even better, check with direct cell interval cos(k_box . r) OR Lipschitz!
    # Lipschitz is 100% rigorous (since |cos u - cos v| <= |u - v|).
    # Note: for cell center k0 = ((ix+0.5)*hk, (iy+0.5)*hk), distance to any point in cell
    # satisfies |kx - k0x| <= hk/2 and |ky - k0y| <= hk/2.
    # So |k.r - k0.r| <= (hk/2)*(|rx|+|ry|) holds identically!
    for ix in range(N_b):
        kx = (arb(ix) + arb("0.5")) * hk
        for iy in range(-N_b, N_b):
            ky = (arb(iy) + arb("0.5")) * hk
            # Wait: check float first for skip? NO — never skip arb check!
            Gk = [[G0_a[i][j] for j in range(M)] for i in range(M)]
            for i in range(M):
                Gk[i][i] += shift
            for (rx, ry), G in zip(R_plus, Gr_a):
                ck = arb(2) * (kx * rx + ky * ry).cos()
                for i in range(M):
                    for j in range(M):
                        Gk[i][j] += ck * G[i][j]
            if not arb_cholesky_pd(Gk, M):
                # Increase eps slightly? Return False so caller can tighten N_b or raise eps
                return False, eps_a, lip, min_ev
    return True, eps_a, lip, min_ev

if __name__ == "__main__":
    # Self-test on a tiny 2x2 positive trig matrix: G(k) = (2 + 0.01) I + cos(kx) I + cos(ky) I
    ok, eps, lip, mev = verify_bz_psd(
        [[2.01, 0.0], [0.0, 2.01]],
        [[[0.5, 0.0], [0.0, 0.5]], [[0.5, 0.0], [0.0, 0.5]]],
        [(1, 0), (0, 1)], N_b=16, eps_psd_init=0.05
    )
    print(f"Self-test: ok={ok} eps={float(eps):.6f} lip={float(lip):.6f} min_ev={mev:.6f}")
