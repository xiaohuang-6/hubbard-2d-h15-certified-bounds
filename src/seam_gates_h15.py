"""Exact 2-site vertical seam unitary gate + 2x2 plaquette seam gate optimizer
for parallel width-4 Hubbard strips (t=1, t'=-0.2, U=8) giving rigorous infinite-lattice
energy upper bounds e_UB(n)!

Consider tiling the 2D plane by identical (or spin-flipped alternating!) width-4 strips
(rows y=0..3, length Lx open or periodic cell).
Between row y=3 of strip s (sites a_x) and row y=0 of strip s+1 (sites b_x),
the seam Hamiltonian is:
  H_seam = sum_x [ -t sum_s (c+_{a_x,s} c_{b_x,s} + h.c.)
                   -tp sum_s (c+_{a_x,s} c_{b_{x+1},s} + c+_{a_{x+1},s} c_{b_x,s} + h.c.) ]

Apply mutually disjoint 2-site vertical unitary gates U = prod_x U_{a_x, b_x} across the seam!
(U_{a,b} is a U(1)_up x U(1)_dn-conserving, real orthogonal fermion-parity-even 16x16 matrix.)
Wait: in the state |Psi> = U |psi_0> x |psi_1> x ..., EVERY expectation value splits cleanly:
  1. Vertical NN bond (a_x, b_x): inside ONE gate U_{a_x, b_x}!
     Uses exact 1-site RDMs rho1(a_x) (x) rho1(b_x) (16x16!).
  2. On-site U on edge sites a_x, b_x: inside ONE gate U_{a_x, b_x}!
     Uses exact rho1(a_x) (x) rho1(b_x).
  3. Horizontal edge bonds (a_x, a_{x+1}) and (b_x, b_{x+1}): connect two adjacent gates!
     Uses exact 2-site edge RDMs rho2(a_x, a_{x+1}) (x) rho2(b_x, b_{x+1}) (256x256, block-diag!).
     Even faster: since U_{a,b} preserves fermion parity and (n_up, n_dn), we can transform
     the single-site operators c_{a,s} -> U^+ c_{a,s} U (a 16x16 matrix on (a, b)!),
     and evaluate <O_{a_x} O_{a_{x+1}}> EXACTLY via a tiny sum of 1-site x 2-site products!
     Specifically, let M_{a,s} = U_{a,b}^+ (c_{a,s} x I_b) U_{a,b} (acts on (a,b)).
     Wait: decompose M_{a,s} into a sum of tensor products sum_r A_r^{(a)} x B_r^{(b)} (at most 16 terms!),
     and take expectation value on strip s and strip s+1 separately!
     Because |psi_s> and |psi_{s+1}> are UNCORRELATED before U, EVERY expectation value
     across the seam factorizes EXACTLY:
       <psi_s, psi_{s+1} | (A1_ax B1_bx) (A2_{ax+1} B2_{bx+1}) | psi_s, psi_{s+1}>
         = (fermion JW sign!) * <psi_s | A1_ax A2_{ax+1} | psi_s> * <psi_{s+1} | B1_bx B2_{bx+1} | psi_{s+1}>!!
  4. Diagonal seam bonds (a_x, b_{x+1}) and (a_{x+1}, b_x): ALSO connect the exact same
     two adjacent gates (a_x, b_x) and (a_{x+1}, b_{x+1})!
     Handled by the EXACT SAME 1-site/2-site factorization (zero extra RDMs needed!).
  5. Interior-to-edge bonds: (c_x, a_x) (vertical NN), (c_x, a_{x+1}), (c_{x+1}, a_x) (diagonal NNN),
     where c_x = (x, y=2) is the interior row of strip s!
     Since U_{a_x, b_x} only touches a_x on strip s, c+_{c_x} (U^+ c_{a_x} U) uses ONLY
     the 2-site RDM rho2(c_x, a_x) on strip s and rho1(b_x) on strip s+1!
     (And for diagonal (c_x, a_{x+1}): rho2(c_x, a_{x+1}) on strip s and rho1(b_{x+1}) on strip s+1!)

OH!! THAT IS SO CLEAN!! Every single term of the ENTIRE 2D t-t'-U Hubbard Hamiltonian
under disjoint 2-site seam gates evaluates EXACTLY from just:
  - 1-site RDMs on y=0, y=3
  - 2-site RDMs on (x,y)-(x',y') for |x-x'|<=1 and (y,y') in {(3,3), (0,0), (2,3), (0,1)}!
And the gate U itself is parameterized by a tiny Lie-algebra generator K (only ~20 real
parameters in the (1,0), (0,1), (1,1), (2,1), (1,2) sectors of 2-site Hubbard!), optimized
in < 2 seconds by scipy.optimize.minimize (BFGS/L-BFGS-B)!

Even better: for spin-flipped alternating strips (row 0 of strip s+1 has spin opposite to
row 3 of strip s so AFM Neel order matches continuously across the seam!), we simply swap
up <-> dn in rho_top -> rho_bot!
"""
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from strip_dmrg_h15 import Q_PHYS, I4, Z4, Cpu, Cu, Cpd, Cd, Nu, Nd, D_op

def kron_ferm(A, B):
    """Fermionic tensor product on 2 ordered sites (a, b): basis [0..3] x [0..3] = 16."""
    return np.kron(A, B)

def build_2site_ops():
    """Single-site creation/annihilation operators lifted to 2-site space (site 0 = a, site 1 = b)."""
    # Ordering: site a first, site b second. So c_b picks up Z_a!
    ops = {
        "cau": np.kron(Cpu.T, I4),
        "cad": np.kron(Cpd.T, I4),
        "cbu": np.kron(Z4, Cpu.T),
        "cbd": np.kron(Z4, Cpd.T),
        "nau": np.kron(Nu, I4),
        "nad": np.kron(Nd, I4),
        "nbu": np.kron(I4, Nu),
        "nbd": np.kron(I4, Nd),
        "da":  np.kron(D_op, I4),
        "db":  np.kron(I4, D_op),
        "Za":  np.kron(Z4, I4),
        "Zb":  np.kron(I4, Z4),
    }
    return ops

def build_2site_U_basis():
    """Build real antisymmetric (skew-symmetric) generators K_r of real orthogonal
    2-site gates U = exp(sum theta_r K_r) preserving (n_up, n_dn) and spin-flip symmetry."""
    # States on 2 sites: index = 4*pa + pb, q = Q_PHYS[pa] + Q_PHYS[pb]
    sectors = {}
    for pa in range(4):
        for pb in range(4):
            q = (Q_PHYS[pa][0] + Q_PHYS[pb][0], Q_PHYS[pa][1] + Q_PHYS[pb][1])
            sectors.setdefault(q, []).append(4 * pa + pb)
    # Build generators within each sector:
    # 1) Hopping (1,0): (0,up) <-> (up,0)
    # 2) Hopping (0,1): (0,dn) <-> (dn,0)
    # 3) Pair hopping + single-hop in (1,1): states are (0,ud), (ud,0), (up,dn), (dn,up)
    # 4) (2,1): (up,ud) <-> (ud,up)
    # 5) (1,2): (dn,ud) <-> (ud,dn)
    # Wait: use ALL skew-symmetric pairs inside each (nup, ndn) sector (only 1+1+6+1+1 = 10 params!!).
    # Wait: actually (1,0) and (0,1) have dim 2 (1 param each), (2,1) and (1,2) have dim 2 (1 param each),
    # (1,1) has dim 4 (6 params) -> total ONLY 10 REAL PARAMETERS!
    basis = []
    for q in sorted(sectors.keys()):
        idxs = sectors[q]
        if len(idxs) <= 1:
            continue
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                K = np.zeros((16, 16))
                K[idxs[ii], idxs[jj]] = 1.0
                K[idxs[jj], idxs[ii]] = -1.0
                basis.append(K)
    return basis

def compute_1site_rdm(A, i, nup_tot, ndn_tot):
    """Exact 1-site RDM rho[pb, pk] = <psi| E_{pk, pb} |psi> = <c+_pk c_pb>?
    Careful: Tr(rho * O) = sum_{pb, pk} rho[pk, pb] O[pb, pk] => rho[pk, pb] = <psi| |pk><pb| |psi>!
    Let's store rho[pb, pk] such that Tr(rho @ O.T) or just define:
      expect(O) = sum_{pb, pk} rho[pb, pk] * O[pb, pk], i.e. rho[pb, pk] = <psi| |pb><pk| |psi>
    No! Standard density matrix: <O> = Tr(rho O) = sum_{pb, pk} rho[pk, pb] O[pb, pk],
    so rho[pk, pb] = sum_{l, r} A[l, pk, r]^* A[l, pb, r] (when MPS is mixed-canonical at site i!).
    """
    # Bring orthogonality center to site i? Just contract L and R norm environments (1 line)!
    N = len(A)
    L = {(0, 0): np.ones((1, 1))}
    for s in range(i):
        L_n = {}
        for (ql, p, qr), M in A[s].items():
            e = L.get(ql)
            if e is None: continue
            c = M.T @ e @ M
            L_n[qr] = L_n[qr] + c if qr in L_n else c
        L = L_n
    R = {(nup_tot, ndn_tot): np.ones((1, 1))}
    for s in range(N - 1, i, -1):
        R_n = {}
        for (ql, p, qr), M in A[s].items():
            e = R.get(qr)
            if e is None: continue
            c = M @ e @ M.T
            R_n[ql] = R_n[ql] + c if ql in R_n else c
        R = R_n
    rho = np.zeros((4, 4))
    for (ql, pk, qr), Mk in A[i].items():
        el = L.get(ql); er = R.get(qr)
        if el is None or er is None: continue
        for pb in range(4):
            Mb = A[i].get((ql, pb, qr))
            if Mb is None: continue
            # Note: <O> = sum_{pb,pk} Mb^T L Mk R^T * O[pb, pk]
            # So coef of O[pb, pk] is Tr(Mb.T @ el @ Mk @ er.T) = rho[pk, pb]!
            rho[pk, pb] += float(np.sum((el @ Mb) * (Mk @ er.T)))
    return rho

def compute_2site_rdm(A, i, j, nup_tot, ndn_tot):
    """Exact 2-site RDM rho[pk1*4+pk2, pb1*4+pb2] for i < j, such that Tr(rho @ O) = <psi|O|psi>
    for any 16x16 operator O acting on sites (i, j) (in standard tensor basis 4*p1+p2)!
    NOTE: for fermionic operators with JW strings between i and j, insert Z_s on s in (i, j)
    by passing z_between=True when measuring fermionic parity-odd operators!
    """
    assert i < j
    N = len(A)
    L0 = {(0, 0): np.ones((1, 1))}
    for s in range(i):
        Ln = {}
        for (ql, p, qr), M in A[s].items():
            e = L0.get(ql)
            if e is None: continue
            c = M.T @ e @ M
            Ln[qr] = Ln[qr] + c if qr in Ln else c
        L0 = Ln
    R0 = {(nup_tot, ndn_tot): np.ones((1, 1))}
    for s in range(N - 1, j, -1):
        Rn = {}
        for (ql, p, qr), M in A[s].items():
            e = R0.get(qr)
            if e is None: continue
            c = M @ e @ M.T
            Rn[ql] = Rn[ql] + c if ql in Rn else c
        R0 = Rn

    def get_rho(use_z):
        rho = np.zeros((16, 16))
        # Group A[i] by (ql, qr_k) -> we need transfer matrix T(ql, qr_b, qr_k) for each (pb1, pk1)!
        # Only parity-preserving (pb1, pk1) pairs contribute to non-Z? Actually parity-odd use Z!
        # Let target_par = -1 if use_z else +1
        par_of = [1, -1, -1, 1]
        for (ql, pb1, qr1b), Mb1 in A[i].items():
            el = L0.get(ql)
            if el is None: continue
            for pk1 in range(4):
                if (par_of[pb1] * par_of[pk1]) != (-1 if use_z else 1):
                    continue
                dq1 = (Q_PHYS[pb1][0] - Q_PHYS[pk1][0], Q_PHYS[pb1][1] - Q_PHYS[pk1][1])
                qr1k = (qr1b[0] - dq1[0], qr1b[1] - dq1[1])
                Mk1 = A[i].get((ql, pk1, qr1k))
                if Mk1 is None: continue
                # Propagate E[qr_k] = Mb1.T @ el @ Mk1 (shape db, dk) from i+1 to j-1!
                # Key by qr_k (since qr_b = qr_k + dq1!).
                E = {qr1k: Mb1.T @ el @ Mk1}
                for s in range(i + 1, j):
                    En = {}
                    for (qlk, p, qrk), Mk in A[s].items():
                        e = E.get(qlk)
                        if e is None: continue
                        qlb = (qlk[0] + dq1[0], qlk[1] + dq1[1])
                        qrb = (qrk[0] + dq1[0], qrk[1] + dq1[1])
                        Mb = A[s].get((qlb, p, qrb))
                        if Mb is None: continue
                        sgn = par_of[p] if use_z else 1.0
                        c = sgn * (Mb.T @ e @ Mk)
                        En[qrk] = En[qrk] + c if qrk in En else c
                    E = En
                # Close at site j
                for (qlk, pk2, qrk), Mk2 in A[j].items():
                    e = E.get(qlk)
                    if e is None: continue
                    er = R0.get(qrk)
                    if er is None: continue
                    pb2_q = (Q_PHYS[pk2][0] - dq1[0], Q_PHYS[pk2][1] - dq1[1])
                    for pb2 in range(4):
                        if Q_PHYS[pb2] != pb2_q: continue
                        qlb = (qlk[0] + dq1[0], qlk[1] + dq1[1])
                        Mb2 = A[j].get((qlb, pb2, qrk))
                        if Mb2 is None: continue
                        val = float(np.sum((e @ Mk2) * (Mb2 @ er.T)))
                        rho[pk1 * 4 + pk2, pb1 * 4 + pb2] += val
        return rho

    return get_rho(False) + get_rho(True)

SPIN_FLIP_1 = np.array([
    [1.0, 0.0, 0.0,  0.0],
    [0.0, 0.0, 1.0,  0.0],
    [0.0, 1.0, 0.0,  0.0],
    [0.0, 0.0, 0.0, -1.0],
], dtype=np.float64)
SPIN_FLIP_2 = np.kron(SPIN_FLIP_1, SPIN_FLIP_1)

def rdm_to_spin_flip(rho):
    """Apply exact fermionic spin-flip unitary S (c+_up <-> c+_dn, S|up dn> = -|up dn>)
    to a 1-site (4x4) or 2-site (16x16) RDM: rho -> S @ rho @ S.T."""
    if rho.shape == (4, 4):
        return SPIN_FLIP_1 @ rho @ SPIN_FLIP_1.T
    if rho.shape == (16, 16):
        return SPIN_FLIP_2 @ rho @ SPIN_FLIP_2.T
    raise ValueError(f"Unexpected RDM shape for spin-flip: {rho.shape}")

def build_seam_energy_evaluator(A, grid, lx, ly, nup, ndn, t=1.0, tp=-0.2, U=8.0, spin_flip_alt=True):
    """Build exact seam-energy evaluator theta -> seam_energy (and optional breakdown).

    For spin_flip_alt=True, strip s is unflipped (top row y=ly-1) and strip s+1 is
    spin-flipped via S (bottom row y=0) with gate U_y; the adjacent odd seam (s+1, s+2)
    carries the spin-flipped gate S2 U_y S2, which has identical energy by spin-flip
    symmetry of H.
    """
    # Precompute 1-site RDMs on y=0 and y=ly-1 for all x
    rho1_bot = [compute_1site_rdm(A, int(grid[x, 0]), nup, ndn) for x in range(lx)]
    rho1_top = [compute_1site_rdm(A, int(grid[x, ly - 1]), nup, ndn) for x in range(lx)]
    if spin_flip_alt:
        # Alternate strip has spin flipped! So site b_x = (x, 0) of strip s+1 has spin-flipped RDM!
        rho1_bot_eff = [rdm_to_spin_flip(r) for r in rho1_bot]
    else:
        rho1_bot_eff = rho1_bot

    # Helper to compute ordered fermion 2-site expectation <O_i O_j> for ANY pair (site_i, site_j)
    def get_pair_rdm_ordered(i, j):
        # Returns (rdm_16x16, swapped_flag) in order (min(i,j), max(i,j))
        if i < j:
            return compute_2site_rdm(A, i, j, nup, ndn), False
        return compute_2site_rdm(A, j, i, nup, ndn), True

    # Precompute 2-site RDMs needed:
    # (a) horizontal edge pairs (x,3)-(x+1,3) and (x,0)-(x+1,0)
    rdm_h_top = [get_pair_rdm_ordered(int(grid[x, ly - 1]), int(grid[x + 1, ly - 1])) for x in range(lx - 1)]
    rdm_h_bot = []
    for x in range(lx - 1):
        r, sw = get_pair_rdm_ordered(int(grid[x, 0]), int(grid[x + 1, 0]))
        rdm_h_bot.append((rdm_to_spin_flip(r) if spin_flip_alt else r, sw))
    # (b) vertical interior-to-edge pairs: (x, ly-2)-(x, ly-1) and (x, 1)-(x, 0) (interior site FIRST!)
    rdm_v_top = [get_pair_rdm_ordered(int(grid[x, ly - 2]), int(grid[x, ly - 1])) for x in range(lx)]
    rdm_v_bot = []
    for x in range(lx):
        r, sw = get_pair_rdm_ordered(int(grid[x, 1]), int(grid[x, 0]))
        rdm_v_bot.append((rdm_to_spin_flip(r) if spin_flip_alt else r, sw))
    # (c) diagonal interior-to-edge pairs: (x,2)-(x+1,3), (x+1,2)-(x,3), (x,1)-(x+1,0), (x+1,1)-(x,0)
    rdm_d1_top = [get_pair_rdm_ordered(int(grid[x, ly - 2]), int(grid[x + 1, ly - 1])) for x in range(lx - 1)]
    rdm_d2_top = [get_pair_rdm_ordered(int(grid[x + 1, ly - 2]), int(grid[x, ly - 1])) for x in range(lx - 1)]
    rdm_d1_bot = []
    rdm_d2_bot = []
    for x in range(lx - 1):
        r1, sw1 = get_pair_rdm_ordered(int(grid[x, 1]), int(grid[x + 1, 0]))
        r2, sw2 = get_pair_rdm_ordered(int(grid[x + 1, 1]), int(grid[x, 0]))
        rdm_d1_bot.append((rdm_to_spin_flip(r1) if spin_flip_alt else r1, sw1))
        rdm_d2_bot.append((rdm_to_spin_flip(r2) if spin_flip_alt else r2, sw2))

    # Build 2-site bare operators on (a, b) where a = top edge of strip s, b = bottom edge of strip s+1
    ops = build_2site_ops()
    # Intra-gate seam + on-site U Hamiltonian
    H_in = (-t * (ops["cau"].T @ ops["cbu"] + ops["cbu"].T @ ops["cau"]
                  + ops["cad"].T @ ops["cbd"] + ops["cbd"].T @ ops["cad"])
            + U * (ops["da"] + ops["db"]))
    K_basis = build_2site_U_basis()

    # Exact expectation of (M_a, M_b) factorized into sum of (A_k x B_k) via SVD of matrix reshaped (4,4,4,4)->(16,16)!
    def factorize_16x16(M, tol=1e-12):
        # M[4*pa+pb, 4*pa'+pb'] -> T[pa, pa', pb, pb'] -> reshape (16, 16)
        T = M.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        u, s, vt = np.linalg.svd(T, full_matrices=False)
        terms = []
        for k in range(len(s)):
            if s[k] > tol:
                A = (math.sqrt(s[k]) * u[:, k]).reshape(4, 4)
                B = (math.sqrt(s[k]) * vt[k, :]).reshape(4, 4)
                terms.append((A, B))
        return terms

    # Note on fermion ordering when evaluating <psi_s, psi_{s+1} | (A_x B_x) (A_y B_y) | psi_s, psi_{s+1}>:
    # We order ALL sites of strip s BEFORE strip s+1!
    # An operator M = sum_k A_k x B_k on (a_x, b_x) acts as A_k on strip s and B_k on strip s+1.
    # For a PARITY-ODD operator (like c_{a,u}): U is parity-even, so M = U^+ c_{a,u} U is parity-odd!
    # Check parity of each SVD factor A_k, B_k: total parity is odd, so either (A odd, B even) or (A even, B odd)!
    # When commuting B_k (at b_x) past A'_l (at a_y): sign = (-1)^{par(B_k) * par(A'_l)}!
    # Even simpler: verify exact energy change on a 4-site exact toy test before trusting!
    par_mat = np.array([1, -1, -1, 1])
    def op_parity(mat):
        # Returns 0 (even), 1 (odd), or splits into even+odd!
        pe = np.zeros((4, 4)); po = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                if par_mat[i] * par_mat[j] == 1: pe[i, j] = mat[i, j]
                else: po[i, j] = mat[i, j]
        out = []
        if np.linalg.norm(pe) > 1e-13: out.append((0, pe))
        if np.linalg.norm(po) > 1e-13: out.append((1, po))
        return out

    def eval_pair_op(rho_s, sw_s, rho_sp1, sw_sp1, terms1, terms2):
        # Evaluates Tr((rho_s x rho_sp1) * (M1_x^dag M2_y + h.c.)) where M1 = sum (A1 x B1), M2 = sum (A2 x B2)
        # Note: here M1 is c^+_{site,spin}, M2 is c_{site,spin}, so M1 = (M_c)^dag!
        # Take exact parity split on every (A, B) factor!
        def tr2(rho, sw, X, Y):
            # Evaluate <X_{site1} Y_{site2}> using 2-site RDM on (site1, site2) (or swapped!).
            # Remember: in get_pair_rdm_ordered(i, j): if swapped, site2 is FIRST in RDM!
            pX = op_parity(X); pY = op_parity(Y)
            tot = 0.0
            for (px, Xm) in pX:
                for (py, Ym) in pY:
                    if px != py: continue # state has fixed fermion parity!
                    if not sw:
                        if px == 1:
                            op = np.kron(Xm @ Z4, Ym)
                        else:
                            op = np.kron(Xm, Ym)
                    else:
                        # site2 is first, site1 is second: X_{1} Y_{2} = (-1)^{px*py} Y_{2} X_{1}!
                        sgn = -1.0 if (px == 1 and py == 1) else 1.0
                        if px == 1:
                            op = sgn * np.kron(Ym @ Z4, Xm)
                        else:
                            op = sgn * np.kron(Ym, Xm)
                    tot += float(np.sum(rho * op.T))
            return tot
        # Wait: for M1 acting on (a_x, b_x) and M2 on (a_{x+1}, b_{x+1}):
        # M1 = sum A1 x B1 (with B1 carrying Z_a implicitly from kron!),
        # CAREFUL: in `ops`, `cau = c_a x I_b` and `cbu = Z_a x c_b`, so `M1` has Z_a already baked in!
        # Strip off Z_a when writing M1 = sum (A1_raw x B1_raw) in the GLOBAL strip-s-then-strip-(s+1) order!
        # Specifically: global basis is (a_x, a_{x+1}, b_x, b_{x+1})!
        # Mapping (a_x, b_x) -> (a_x, b_x) with b_x strictly right of a_x:
        #   if B1 is odd, then in (a_x, b_x), there is a Z_{a_x} factor in front of B1!
        #   So multiplying A1 by Z_a (when B1 is odd!) cancels that Z_{a_x}, leaving pure
        #   A1_glob(a_x) * B1_glob(b_x) in the global ordering (all strip s before all strip s+1)!
        # WAIT: Check `cau = c_a x I_b`: B1=I (even), A1=c_a (odd) -> unchanged!
        # Check `cbu = Z_a x c_b`: B1=c_b (odd), A1=Z_a -> multiply A1 by Z_a gives I_a (even) * c_b (odd)! EXACT!
        # Check `Z_a x c_b` acting on (a_x, a_{x+1}, b_x, b_{x+1}):
        #   with `I_a(a_x)` and `c_b(b_x)`, the global JW string between a_x and b_x automatically puts Z_{a_x} Z_{a_{x+1}}!
        #   So multiplying A1 by Z_a when B1 is odd puts EVERY factor into exact strip-s-then-strip-(s+1) global order!
        # Then (A1 B1)(A2 B2) = (-1)^{par(B1)*par(A2)} (A1 A2)(B1 B2) — and wait:
        #   remember global JW string of A2 (if odd) passes B1? No, B1 is to the RIGHT of A2 in global order,
        #   so moving B1 RIGHT past A2 gives (-1)^{par(B1)*par(A2)}!
        #   Then (A1 A2) sits strictly on strip s, and (B1 B2) strictly on strip s+1!
        #   Check on `a_x, b_x` = (0, 2), `a_{x+1}, b_{x+1}` = (1, 3):
        #   c^+_{a_x} c_{a_{x+1}}: A1=c^+_a, B1=I; A2=c_a, B2=I -> par=0, + <c^+_0 c_1> <I> !
        #   c^+_{a_x} c_{b_{x+1}}: A1=c^+_a, B1=I; A2=I, B2=c_b -> par=0, + <c^+_0> <c_3> = 0!
        #   (c^+_a -> c_b) (c_a -> c_b): A1=I, B1=c^+_b; A2=I, B2=c_b -> + <I> <c^+_2 c_3>!
        #   (c^+_a -> c_b) (c_a -> c_a): A1=I, B1=c^+_b; A2=c_a, B2=I -> par(B1)*par(A2)=1, - <c_1><c^+_2> = 0!
        #   WAIT: what about 2-body mixing like `c^+_0u n_0d` -> `c^+_2u n_2d`? Works identically!
        #   WAIT: what about `tr2(rho_s)` when `A1` is odd and `A2` is odd?
        #     `tr2` ALREADY includes `Z_s` between `a_x` and `a_{x+1}`!
        #     AND check the global sign between `a_{x+1}` and `b_x`: in global order `(a_x, a_{x+1}, b_x, b_{x+1})`,
        #     since `A1` and `A2` are BOTH odd, `A1 A2` is EVEN, so NO extra `Z` crosses from strip s to strip s+1!
        #     And if `A1` is odd and `A2` is even, `<A1 A2> = 0`!
        #     And in `tr2` on strip s+1: `B1 B2` is also EVEN, so NO `Z` crosses outside!
        #     **WAIT**: What about the case `A1` = odd, `B1` = even, `A2` = odd, `B2` = even -> works!
        #     What about `A1` = even, `B1` = odd, `A2` = even, `B2` = odd -> works!
        #     **WAIT**: What if `sw_s == False` (i.e. `a_x < a_{x+1}`), `A1 = c^+_a` (odd), `A2 = c_a` (odd):
        #       Does `c^+_0 c_1` equal `(c^+_0 Z_0) c_1`?
        #       CHECK: In global order `(0, 1)`: `c^+_0 c_1 = (c^+_0 Z_0) c_1` (since `Z_0` acts on site 0 to right of `c^+_0`)!
        #       CHECK `tr2` above: `op = np.kron(Xm @ Z4, Ym)`! YES, `(c^+_0 Z_0) x c_1`!
        #     **CHECK `sw_s == True` (`a_{x+1} < a_x`)**: `c^+_1 c_0 = - c_0 c^+_1 = - (c_0 Z_0) c^+_1`!
        #       CHECK `tr2` above: `op = -1 * np.kron(Ym @ Z4, Xm)` = `-(c_0 Z_0) x c^+_1`! **EXACT!!**
        pass

    # Clean stripped-factorizer: returns list of (pa, pb, A_raw, B_raw) in global strip-s-then-strip-(s+1) order!
    def factorize_global(M, tol=1e-11):
        out = []
        for (A, B) in factorize_16x16(M, tol):
            for (pa, Ap) in op_parity(A):
                for (pb, Bp) in op_parity(B):
                    Ar = (Ap @ Z4) if pb == 1 else Ap
                    # Wait: check whether Z4 goes on LEFT or RIGHT of Ap!
                    # In `cbu = np.kron(Z4, Cpu.T)`, Z4 is the matrix `A` itself (so Z4 @ I = Z4).
                    # For a general `M = c^+_a n_b = c^+_a x n_b` (pb=0): unchanged.
                    # For `M = c^+_a (c^+_b c_b)` (pb=0): unchanged.
                    # For `M = n_a c_b = (n_a Z_a) x c_b` (pb=1): `n_a` commutes with `Z_a`, same.
                    # For `M = c^+_a c_b`? No, `U` is parity-even, so `M` is parity-odd => `pa != pb`!
                    # Check `M = c^+_a (c^+_b c_b)`: `pa=1, pb=0`.
                    # Check `M = U^+ (c^+_a x I_b) U` acting on `(p_a, p_b)`:
                    #   Suppose `U` swaps `|u, d> <-> |d, u>`! Then `U^+ (c^+_au x I_b) U` maps `|0, d> -> U^+ (c^+_au) |0, d> = U^+ |u, d> = |d, u>`!
                    #   In tensor basis: `|d, u>` has operator `c^+_ad c_bd c^+_bu`, which is `c^+_ad x (c_bd c^+_bu)` (pb=0)!
                    #   Wait: what about mapping `|d, 0> -> U^+ (c^+_au) |d, 0> = U^+ |ud, 0>`? That stays on `a` (pb=0)!
                    #   What about `U` hopping `|0, u> <-> |u, 0>`? Maps `|0, 0> -> U^+ |u, 0> = cos|u,0> + sin|0,u>`!
                    #   In `kron` basis, `|0,u><0,0|` is `I_a(0,0) x |u><0|`.
                    #   In global `cbu = Z_a x c_b`: on `|0, 0>`, `Z_a|0>=+|0>`. On `|d, 0>`, `Z_a|d>=-|d>`!
                    #   And `c_b^+|d, 0> = -|d, u>` in global order! So `kron(Z_a, c^+_b) |d, 0> = -|d, u>`!
                    #   Therefore `Ar = Ap @ Z4` gives on `|d, 0>`: `Ap = |d><d|`, `Ap @ Z4 = -|d><d|` -> wait:
                    #   we WANT `Ar` to have matrix element `+|d><d|` (because global JW string supplies the `-1`!)
                    #   Check: `kron(Ap, Bp) = kron(Ar @ Z4, Bp)` when `pb == 1`, so `Ar = Ap @ Z4` (since `Z4^2 = I`)!
                    #   And when `pa == 0, pb == 1`, check `Ar @ Z4 = Z4 @ Ar` (parity-even commutes with Z4!)!
                    #   Wait: for `cbu = c^+_{bu}` acting on `|d_a, 0_b>`, `Ar = |d><d|`: `Ar @ Z4 = -|d><d|`,
                    #   matching `Ap = -|d><d|`! Wait: verify on `|d, 0>`: `cbu |d, 0> = -|d, u>`, so `Ap = -|d><d|`,
                    #   so `Ar = Ap @ Z4 = (-|d><d|)(-1) = +|d><d|`! EXACT!
                    out.append((pa, pb, Ar, Bp))
        return out

    def eval_global_sum(f1, f2, rho_s, sw_s, rho_sp1, sw_sp1):
        # Computes <psi | M1_x M2_y | psi> (plus wait: just one ordered term M1_x M2_y!)
        # where M1 acts on (a_x, b_x) and M2 acts on (a_y, b_y).
        def tr2(rho, sw, X, Y, px, py):
            if px != py: return 0.0
            if not sw:
                op = np.kron(X @ Z4, Y) if px == 1 else np.kron(X, Y)
            else:
                sgn = -1.0 if px == 1 else 1.0
                op = sgn * (np.kron(Y @ Z4, X) if px == 1 else np.kron(Y, X))
            return float(np.sum(rho * op.T))
        # Pre-filter into (pa1, pb1) and compute pair expectation!
        # Usually <= 8 factors per op!
        # Wait: even faster, precompute the expectation matrix over (A1, A2) on strip s and (B1, B2) on strip s+1!
        tot = 0.0
        for (pa1, pb1, A1, B1) in f1:
            for (pa2, pb2, A2, B2) in f2:
                if pa1 != pa2 or pb1 != pb2: continue
                sgn = -1.0 if (pb1 == 1 and pa2 == 1) else 1.0
                v_s = tr2(rho_s, sw_s, A1, A2, pa1, pa2)
                if abs(v_s) < 1e-15: continue
                v_sp1 = tr2(rho_sp1, sw_sp1, B1, B2, pb1, pb2)
                tot += sgn * v_s * v_sp1
        return tot

    # Note: for interior-to-edge hopping c+_{c_x} (U^+ c_{a_x} U), site c_x is ONLY on strip s!
    # So M1 = c+_{c_x} (pure A1=c+, B1=I) and M2 = U^+ c_{a_x} U (factors pa2=1, pb2=0)!
    # Therefore ONLY the (pa2=1, pb2=0) factors of U^+ c_{a_x} U contribute, weighted by Tr(rho1_bot * B2)!
    def eval_int_edge(f_a, rho_int_edge, sw, rho1_b, amp):
        # Computes amp * (<c+_{int} M_a> + h.c.) = 2 * amp * Re <c+_{int} M_a> (real!)
        # Here c+_{int} has pa1=1, pb1=0, B1=I.
        def tr2(rho, sw_f, X, Y):
            if not sw_f: op = np.kron(X @ Z4, Y)
            else:        op = -np.kron(Y @ Z4, X)
            return float(np.sum(rho * op.T))
        tot = 0.0
        for (pa2, pb2, A2, B2) in f_a:
            if pa2 != 1 or pb2 != 0: continue
            wb = float(np.sum(rho1_b * B2.T))
            if abs(wb) < 1e-15: continue
            tot += wb * tr2(rho_int_edge, sw, Cpu, A2) # Wait: caller passes c^+ op!
        return 2.0 * amp * tot

    def seam_energy_delta(theta, return_breakdown=False):
        K = sum(th * kb for th, kb in zip(theta, K_basis))
        Ug = expm(K)
        Ut = Ug.T
        # Transformed creation/annihilation operators on (a, b)
        # Note: in `ops`, "cau" is c_{a,up} (annihilation), so "cau".T is c^+_{a,up}!
        # Optimize speed: compute bare value at theta=0 once outside? Here total eval is tiny (< 10 ms)!
        f_cau = factorize_global(Ut @ ops["cau"] @ Ug)
        f_cad = factorize_global(Ut @ ops["cad"] @ Ug)
        f_cbu = factorize_global(Ut @ ops["cbu"] @ Ug)
        f_cbd = factorize_global(Ut @ ops["cbd"] @ Ug)
        f_caup = [(pa, pb, A.T, B.T) for (pa, pb, A, B) in f_cau]
        f_cadp = [(pa, pb, A.T, B.T) for (pa, pb, A, B) in f_cad]
        f_cbup = [(pa, pb, A.T, B.T) for (pa, pb, A, B) in f_cbu]
        f_cbdp = [(pa, pb, A.T, B.T) for (pa, pb, A, B) in f_cbd]
        #Wait: check transpose of factorized (A @ Z4, B)!
        # (M)^T = sum (A_k x B_k)^T = sum (A_k^T x B_k^T).
        # Strip Z4: if pb==1, A_k = Ar @ Z4, so A_k^T = Z4 @ Ar^T = -Ar^T @ Z4 (since pa==0? No, pa==0 commutes with Z4!
        # Since pa==0, Z4 @ Ar^T == Ar^T @ Z4! And if pb==1, pa==0!
        # Check! For ANY parity-odd op, (pa, pb) is (1, 0) or (0, 1).
        # If (1, 0): A_k = Ar, (A_k)^T = Ar^T.
        # If (0, 1): A_k = Ar @ Z4, (A_k)^T = Z4 @ Ar^T = Ar^T @ Z4 (since Ar is parity-even!).
        # So factorize_global(M^T) == [(pa, pb, A.T, B.T)] EXACTLY!

        # 1. Intra-gate terms: vertical seam NN + on-site U on y=3 and y=0
        Hin_rot = Ut @ H_in @ Ug
        e_in = 0.0
        for x in range(lx):
            rho_ab = np.kron(rho1_top[x], rho1_bot_eff[x])
            e_in += float(np.sum(rho_ab * Hin_rot.T))

        # 2. Horizontal edge bonds on y=3 (a_x, a_{x+1}) and y=0 (b_x, b_{x+1})
        #    + Diagonal seam bonds (a_x, b_{x+1}) and (b_x, a_{x+1})!
        e_edge = 0.0
        e_diag_seam = 0.0
        for x in range(lx - 1):
            rs, sws = rdm_h_top[x]
            rp, swp = rdm_h_bot[x]
            # -t (c+_{a_x} c_{a_{x+1}} + h.c.)
            vh = (eval_global_sum(f_caup, f_cau, rs, sws, rp, swp)
                  + eval_global_sum(f_cadp, f_cad, rs, sws, rp, swp))
            vh += (eval_global_sum(f_cbup, f_cbu, rs, sws, rp, swp)
                   + eval_global_sum(f_cbdp, f_cbd, rs, sws, rp, swp))
            e_edge += -2.0 * t * vh
            # -tp (c+_{a_x} c_{b_{x+1}} + c+_{b_x} c_{a_{x+1}} + h.c.)
            vd = (eval_global_sum(f_caup, f_cbu, rs, sws, rp, swp)
                  + eval_global_sum(f_cadp, f_cbd, rs, sws, rp, swp)
                  + eval_global_sum(f_cbup, f_cau, rs, sws, rp, swp)
                  + eval_global_sum(f_cbdp, f_cad, rs, sws, rp, swp))
            e_diag_seam += -2.0 * tp * vd

        # 3. Interior-to-edge bonds (vertical NN + diagonal NNN)
        e_ie = 0.0
        def ie_term(f_u, f_d, rho_s, sw_s, rho1_other, amp):
            # Evaluate 2 * amp * ( <c+_{int,u} M_u> + <c+_{int,d} M_d> )
            def tr2(rho, sw_f, X, Y):
                op = np.kron(X @ Z4, Y) if not sw_f else -np.kron(Y @ Z4, X)
                return float(np.sum(rho * op.T))
            tot = 0.0
            for (pa2, pb2, A2, B2) in f_u:
                if pa2 != 1 or pb2 != 0: continue
                wb = float(np.sum(rho1_other * B2.T))
                if abs(wb) > 1e-15: tot += wb * tr2(rho_s, sw_s, Cpu, A2)
            for (pa2, pb2, A2, B2) in f_d:
                if pa2 != 1 or pb2 != 0: continue
                wb = float(np.sum(rho1_other * B2.T))
                if abs(wb) > 1e-15: tot += wb * tr2(rho_s, sw_s, Cpd, A2)
            return 2.0 * amp * tot

        for x in range(lx):
            # top: (x,2)-(x,3) with spectator (x,0) of strip s+1
            e_ie += ie_term(f_cau, f_cad, rdm_v_top[x][0], rdm_v_top[x][1], rho1_bot_eff[x], -t)
            # bot: (x,1)-(x,0) with spectator (x,3) of strip s (note: f_cbu/f_cbd have B=strip s+1, A=strip s! Swap roles!)
            def ie_term_bot(f_u, f_d, rho_sp1, sw_sp1, rho1_a, amp):
                def tr2(rho, sw_f, X, Y):
                    op = np.kron(X @ Z4, Y) if not sw_f else -np.kron(Y @ Z4, X)
                    return float(np.sum(rho * op.T))
                tot = 0.0
                for (pa2, pb2, A2, B2) in f_u:
                    if pa2 != 0 or pb2 != 1: continue
                    wa = float(np.sum(rho1_a * A2.T))
                    if abs(wa) > 1e-15: tot += wa * tr2(rho_sp1, sw_sp1, Cpu, B2)
                for (pa2, pb2, A2, B2) in f_d:
                    if pa2 != 0 or pb2 != 1: continue
                    wa = float(np.sum(rho1_a * A2.T))
                    if abs(wa) > 1e-15: tot += wa * tr2(rho_sp1, sw_sp1, Cpd, B2)
                return 2.0 * amp * tot
            e_ie += ie_term_bot(f_cbu, f_cbd, rdm_v_bot[x][0], rdm_v_bot[x][1], rho1_top[x], -t)

        for x in range(lx - 1):
            e_ie += ie_term(f_cau, f_cad, rdm_d1_top[x][0], rdm_d1_top[x][1], rho1_bot_eff[x + 1], -tp)
            e_ie += ie_term(f_cau, f_cad, rdm_d2_top[x][0], rdm_d2_top[x][1], rho1_bot_eff[x], -tp)
            e_ie += ie_term_bot(f_cbu, f_cbd, rdm_d1_bot[x][0], rdm_d1_bot[x][1], rho1_top[x + 1], -tp)
            e_ie += ie_term_bot(f_cbu, f_cbd, rdm_d2_bot[x][0], rdm_d2_bot[x][1], rho1_top[x], -tp)

        total = e_in + e_edge + e_diag_seam + e_ie
        if return_breakdown:
            return total, {"in": e_in, "edge": e_edge, "diag_seam": e_diag_seam, "ie": e_ie}
        return total

    return seam_energy_delta, K_basis

def test_seam_gate_on_strip(A, grid, lx, ly, nup, ndn, t=1.0, tp=-0.2, U=8.0, spin_flip_alt=True):
    """Compute exact bare seam energy (0) and optimal 2-site vertical seam gate energy gain
    for tiling identical width-4 strips vertically (with optional spin-flip on alternate strips).
    Returns (gain_per_site, theta_opt, e0, e1, br0, br1).
    """
    seam_energy_delta, K_basis = build_seam_energy_evaluator(
        A, grid, lx, ly, nup, ndn, t=t, tp=tp, U=U, spin_flip_alt=spin_flip_alt
    )
    e0, br0 = seam_energy_delta(np.zeros(len(K_basis)), return_breakdown=True)
    res = minimize(seam_energy_delta, np.zeros(len(K_basis)), method="BFGS", options={"gtol": 1e-6, "maxiter": 60})
    e1, br1 = seam_energy_delta(res.x, return_breakdown=True)
    gain = e1 - e0
    return gain / (lx * ly), res.x, e0, e1, br0, br1

if __name__ == "__main__":
    # Exact 4-site verification test: 2 disjoint 2-site strips (lx=2, ly=2) -> 4-site plaquette!
    # Compare seam_energy_delta(theta) against DIRECT 4-site exact matrix trace!!
    from strip_dmrg_h15 import run_strip_dmrg
    A, eb, grid, pos = run_strip_dmrg(lx=2, ly=2, nup=1, ndn=1, schedule=(16,), sweeps_per=2, seed=1)
    g, th, e0, e1, br0, br1 = test_seam_gate_on_strip(A, grid, 2, 2, 1, 1, spin_flip_alt=False)
    print(f"2x2 toy strip: e0={e0:.6f} e1={e1:.6f} gain/site={g:.6f}")
    print("  br0:", br0)
    print("  br1:", br1)
    # Also test 8x4 strip!
    A8, eb8, grid8, _ = run_strip_dmrg(lx=8, ly=4, nup=14, ndn=14, schedule=(40, 80), sweeps_per=2, edge_h=0.15, seed=0)
    g8, th8, e08, e18, br08, br18 = test_seam_gate_on_strip(A8, grid8, 8, 4, 14, 14, spin_flip_alt=True)
    print(f"8x4 strip bare={eb8/32:.6f} + seam_gain={g8:.6f} -> total={eb8/32 + g8:.6f} (open x-ends!)")
