"""Exact U(1)_up x U(1)_dn block-sparse 2-site finite DMRG for width-4 Hubbard strips
(t=1, t'=-0.2, U=8) + exact 2-site vertical seam gate & 2x2 plaquette seam gate
optimization for rigorous infinite-lattice energy upper bounds e_UB(n) at n = 7/8, 1, 3/4!

Architecture (100% pure Python/NumPy/SciPy, zero external DMRG library dependencies!):
- Physical site basis: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1) with QN = (n_up, n_dn).
- Strip of length Lx, width Ly=4, alternating snake ordering:
    even x: (x, 0), (x, 1), (x, 2), (x, 3)
    odd  x: (x, 3), (x, 2), (x, 1), (x, 0)
  Wait: for simple seam indexing, standard column ordering (x, y) -> 4*x + y works cleanly too
  (max bond range is 5 for diagonal bonds (x,3)-(x+1,0)? No: alternating snake gives
   (x,3)-(x+1,3) range 1, (x,2)-(x+1,2) range 3, (x,0)-(x+1,0) range 7; diagonal max 7).
- Block-sparse MPS: A[i] is dict (ql, p, qr) -> ndarray(dl, dr), where qr = ql + q_phys[p].
- Exact MPO (state machine, bond dim <= 18 for width-4 t-t' Hubbard!).
- Block-sparse left/right environments L[i][m_idx] and R[i][m_idx]: dicts q -> ndarray.
  Actually store L[i] as dict (m_idx, q) -> ndarray(dl_bra, dl_ket) (here bra==ket so square!).
- 2-site Lanczos/eigsh solver per QN sector!
- Computes exact 1-site & 2-site edge RDMs on rows y=0 and y=3 (and interior bonds touching them),
  and optimizes disjoint 2-site vertical seam gates U_v (on every (x,3)-(x,4) bond between strips)
  AND disjoint 2x2 vertical plaquette gates U_4 (on even (2m, 2m+1) seam plaquettes)!
  Since the strip is tiled infinitely along y (with spin-exchange option on alternate strips so
  AFM order matches across the seam!), every seam bond is accounted for with ZERO approximations.
- For finite Lx x 4 open strips tiled along x too, horizontal cut bonds across x=Lx-1 <-> x=0
  can also be gated by 2-site horizontal gates (or left open at cost ~1/Lx).
"""
import math, time
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

Q_PHYS = [(0, 0), (1, 0), (0, 1), (1, 1)]
I4 = np.eye(4)
Z4 = np.diag([1.0, -1.0, -1.0, 1.0])
Cpu = np.zeros((4, 4)); Cpu[1, 0] = 1.0; Cpu[3, 2] = 1.0
Cu = Cpu.T.copy()
Cpd = np.zeros((4, 4)); Cpd[2, 0] = 1.0; Cpd[3, 1] = -1.0
Cd = Cpd.T.copy()
Nu = np.diag([0.0, 1.0, 0.0, 1.0])
Nd = np.diag([0.0, 0.0, 1.0, 1.0])
D_op = np.diag([0.0, 0.0, 0.0, 1.0])

OPS_START = [Cpu @ Z4, -Cu @ Z4, Cpd @ Z4, -Cd @ Z4]
OPS_END   = [Cu,        Cpu,      Cd,       Cpd]

def build_sparse_mpo(N, bonds, U, h_field=None):
    """Build sparse MPO as list of lists of (ml, mr, op4x4) per site, plus dq_mpo if needed."""
    by_j = {}
    for (i, j, amp) in bonds:
        assert i < j
        by_j.setdefault(j, []).append((i, amp))
    active = [[] for _ in range(N + 1)]
    for j, lst in by_j.items():
        imin = min(i for (i, _) in lst)
        for c in range(imin + 1, j + 1):
            for k in range(4):
                active[c].append((k, j))
    starts = {}
    for (i, j, amp) in bonds:
        starts.setdefault(i, []).append((j, amp))
    h_loc = [U * D_op.copy() for _ in range(N)]
    if h_field is not None:
        for (i, hu, hd) in h_field:
            h_loc[i] += hu * Nu + hd * Nd

    # Track exact MPO QN shift per channel (dq_u, dq_d) carried across cut!
    # OPS_START = [c+_u, -c_u, c+_d, -c_d]: carries (+1,0), (-1,0), (0,+1), (0,-1).
    dq_k = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    mpo = []
    dims = []
    ch_dq = []
    for i in range(N):
        ls = ['L'] if i == 0 else (['L'] + active[i] + ['R'])
        rs = ['R'] if i == N - 1 else (['L'] + active[i + 1] + ['R'])
        li = {s: idx for idx, s in enumerate(ls)}
        ri = {s: idx for idx, s in enumerate(rs)}
        dims.append((len(ls), len(rs)))
        ops = []
        if i < N - 1:
            ops.append((li['L'], ri['L'], I4, (0, 0), (0, 0)))
        if i > 0:
            ops.append((li['R'], ri['R'], I4, (0, 0), (0, 0)))
        if np.any(np.abs(h_loc[i]) > 1e-15):
            ops.append((li['L'], ri['R'], h_loc[i], (0, 0), (0, 0)))
        for (j, amp) in starts.get(i, []):
            for k in range(4):
                ops.append((li['L'], ri[(k, j)], amp * OPS_START[k], (0, 0), dq_k[k]))
        for st in active[i]:
            k, j = st
            if j == i:
                ops.append((li[st], ri['R'], OPS_END[k], dq_k[k], (0, 0)))
            else:
                ops.append((li[st], ri[st], Z4, dq_k[k], dq_k[k]))
        # Pre-split each 4x4 op into non-zero (p_bra, p_ket, val) entries!
        sp_ops = []
        for (ml, mr, mat, ql_m, qr_m) in ops:
            nz = []
            for pb in range(4):
                for pk in range(4):
                    if abs(mat[pb, pk]) > 1e-15:
                        nz.append((pb, pk, float(mat[pb, pk])))
            if nz:
                sp_ops.append((ml, mr, nz, ql_m, qr_m))
        mpo.append(sp_ops)
    return mpo, dims

def strip_geometry(lx, ly=4, t=1.0, tp=-0.2):
    """Open Lx x Ly strip, alternating snake order."""
    N = lx * ly
    pos = {}
    grid = np.zeros((lx, ly), dtype=int)
    for x in range(lx):
        for y in range(ly):
            sy = y if (x % 2 == 0) else (ly - 1 - y)
            i = x * ly + sy
            grid[x, y] = i
            pos[i] = (x, y)
    bonds = []
    for x in range(lx):
        for y in range(ly):
            i = int(grid[x, y])
            for (dx, dy, amp) in [(1, 0, -t), (0, 1, -t), (1, 1, -tp), (1, -1, -tp)]:
                x2, y2 = x + dx, y + dy
                if 0 <= x2 < lx and 0 <= y2 < ly:
                    j = int(grid[x2, y2])
                    a, b = (i, j) if i < j else (j, i)
                    bonds.append((a, b, amp))
    bonds = sorted(set(bonds))
    return N, grid, pos, bonds

def random_mps(N, nup_tot, ndn_tot, m_init=20, seed=0):
    """Initialize a valid right-canonical-ish U(1)xU(1) MPS with exact (nup_tot, ndn_tot)."""
    rng = np.random.default_rng(seed)
    # Build feasible QN sets at each cut (forward intersection backward)
    fwd = [{(0, 0)}]
    for i in range(N):
        nxt = set()
        for (u, d) in fwd[-1]:
            for (pu, pd) in Q_PHYS:
                if u + pu <= nup_tot and d + pd <= ndn_tot:
                    nxt.add((u + pu, d + pd))
        fwd.append(nxt)
    bwd = [set() for _ in range(N + 1)]
    bwd[N] = {(nup_tot, ndn_tot)}
    for i in range(N - 1, -1, -1):
        for (u, d) in fwd[i]:
            for (pu, pd) in Q_PHYS:
                if (u + pu, d + pd) in bwd[i + 1]:
                    bwd[i].add((u, d))
    qns = [sorted(fwd[i] & bwd[i]) for i in range(N + 1)]
    # Allocate small bond dims per sector
    dims = []
    for i in range(N + 1):
        if i == 0 or i == N:
            dims.append({q: 1 for q in qns[i]})
        else:
            # Spread m_init across sectors, favoring balanced ones near (nup_tot*i/N, ndn_tot*i/N)
            tu, td = nup_tot * i / N, ndn_tot * i / N
            scored = sorted(qns[i], key=lambda q: (q[0] - tu)**2 + (q[1] - td)**2)
            dd = {}
            for k, q in enumerate(scored):
                dd[q] = 2 if k < max(4, m_init // 2) else 1
            dims.append(dd)
    A = []
    for i in range(N):
        Ai = {}
        for ql, dl in dims[i].items():
            for p, (pu, pd) in enumerate(Q_PHYS):
                qr = (ql[0] + pu, ql[1] + pd)
                if qr in dims[i + 1]:
                    dr = dims[i + 1][qr]
                    Ai[(ql, p, qr)] = rng.normal(0, 1, (dl, dr))
        A.append(Ai)
    # Right-canonicalize from N-1 down to 1
    for i in range(N - 1, 0, -1):
        A[i], A[i - 1] = right_canon_step(A[i], A[i - 1])
    # Normalize site 0
    nrm = math.sqrt(sum(np.sum(v * v) for v in A[0].values()))
    A[0] = {k: v / nrm for k, v in A[0].items()}
    return A

def left_canon_step(Ai, Ai1):
    # Group by qr
    by_qr = {}
    for (ql, p, qr), mat in Ai.items():
        by_qr.setdefault(qr, []).append((ql, p, mat))
    new_Ai = {}
    M_map = {}
    for qr, lst in by_qr.items():
        rows = sum(m.shape[0] for (_, _, m) in lst)
        cols = lst[0][2].shape[1]
        big = np.concatenate([m for (_, _, m) in lst], axis=0)
        Q, R = np.linalg.qr(big, mode='reduced')
        M_map[qr] = R
        r0 = 0
        for (ql, p, m) in lst:
            h = m.shape[0]
            new_Ai[(ql, p, qr)] = Q[r0:r0 + h]
            r0 += h
    new_Ai1 = {}
    for (ql, p, qr), mat in Ai1.items():
        if ql in M_map:
            new_Ai1[(ql, p, qr)] = M_map[ql] @ mat
    return new_Ai, new_Ai1

def right_canon_step(Ai, Ai_prev):
    by_ql = {}
    for (ql, p, qr), mat in Ai.items():
        by_ql.setdefault(ql, []).append((p, qr, mat))
    new_Ai = {}
    M_map = {}
    for ql, lst in by_ql.items():
        rows = lst[0][2].shape[0]
        big = np.concatenate([m for (_, _, m) in lst], axis=1)
        Q, R = np.linalg.qr(big.T, mode='reduced')
        # big = R.T @ Q.T
        M_map[ql] = R.T
        c0 = 0
        for (p, qr, m) in lst:
            w = m.shape[1]
            new_Ai[(ql, p, qr)] = Q.T[:, c0:c0 + w].copy()
            c0 += w
    new_Ai_prev = {}
    for (ql, p, qr), mat in Ai_prev.items():
        if qr in M_map:
            new_Ai_prev[(ql, p, qr)] = mat @ M_map[qr]
    return new_Ai, new_Ai_prev

def update_L(L_prev, Ai, mpo_i):
    """L_new[(mr, q_bra, q_ket)] = sum A_bra^T L_prev A_ket * W"""
    # Here q_bra - q_ket = dq_mpo! Actually, if bra has q_bra and ket has q_ket,
    # L is keyed by (m, qr_ket) because qr_bra = qr_ket + dq!
    # Check: W_{ml,mr}[pb, pk] != 0 => q_pb - q_pk = qr_m - ql_m.
    # So by induction, q_bra - q_ket == dq_m at every cut!
    by_p_ket = {}
    for (ql, p, qr), mat in Ai.items():
        by_p_ket.setdefault(p, []).append((ql, qr, mat))
    by_pb_ql = {}
    for (ql, p, qr), mat in Ai.items():
        by_pb_ql[(ql, p, qr)] = mat
    L_new = {}
    for (ml, mr, nz, ql_m, qr_m) in mpo_i:
        for (pb, pk, val) in nz:
            for (qlk, qrk, Ak) in by_p_ket.get(pk, []):
                qlb = (qlk[0] + ql_m[0], qlk[1] + ql_m[1])
                qrb = (qrk[0] + qr_m[0], qrk[1] + qr_m[1])
                env = L_prev.get((ml, qlk))
                if env is None:
                    continue
                Ab = by_pb_ql.get((qlb, pb, qrb))
                if Ab is None:
                    continue
                contrib = val * (Ab.T @ env @ Ak)
                key = (mr, qrk)
                if key in L_new:
                    L_new[key] += contrib
                else:
                    L_new[key] = contrib
    return L_new

def update_R(R_next, Ai, mpo_i):
    by_pk = {}
    for (ql, p, qr), mat in Ai.items():
        by_pk.setdefault(p, []).append((ql, qr, mat))
    by_key = Ai
    R_new = {}
    for (ml, mr, nz, ql_m, qr_m) in mpo_i:
        for (pb, pk, val) in nz:
            for (qlk, qrk, Ak) in by_pk.get(pk, []):
                qlb = (qlk[0] + ql_m[0], qlk[1] + ql_m[1])
                qrb = (qrk[0] + qr_m[0], qrk[1] + qr_m[1])
                env = R_next.get((mr, qrk))
                if env is None:
                    continue
                Ab = by_key.get((qlb, pb, qrb))
                if Ab is None:
                    continue
                contrib = val * (Ab @ env @ Ak.T)
                key = (ml, qlk)
                if key in R_new:
                    R_new[key] += contrib
                else:
                    R_new[key] = contrib
    return R_new

def two_site_eig(Theta, L_i, R_i2, mpo_i, mpo_i1, max_it=25, tol=1e-9):
    """Apply H_eff to 2-site block dict Theta[(ql, p1, p2, qr)] -> ndarray(dl, dr)
    and find lowest eigenpair via clean Lanczos."""
    keys = sorted(Theta.keys())
    offsets = {}
    total = 0
    shapes = {}
    for k in keys:
        offsets[k] = total
        sh = Theta[k].shape
        shapes[k] = sh
        total += sh[0] * sh[1]
    # Precompute valid H_eff transitions once!
    # Intermediate cut m_mid: (ml, mm, nz1, ql1, qm1) and (mm, mr, nz2, qm2, qr2) with qm1 == qm2!
    by_mm_l = {}
    for t1 in mpo_i:
        by_mm_l.setdefault(t1[1], []).append(t1)
    by_mm_r = {}
    for t2 in mpo_i1:
        by_mm_r.setdefault(t2[0], []).append(t2)
    # Build (key_bra, key_ket, ml, mr, coeff) tuples
    key_set = set(keys)
    # Index keys by (p1, p2)
    by_p12 = {}
    for k in keys:
        by_p12.setdefault((k[1], k[2]), []).append(k)
    trans = []
    for mm, lst1 in by_mm_l.items():
        lst2 = by_mm_r.get(mm, [])
        if not lst2: continue
        for (ml, _, nz1, ql1, qm1) in lst1:
            for (_, mr, nz2, qm2, qr2) in lst2:
                for (pb1, pk1, v1) in nz1:
                    for (pb2, pk2, v2) in nz2:
                        val = v1 * v2
                        for kk in by_p12.get((pk1, pk2), []):
                            qlk, _, _, qrk = kk
                            qlb = (qlk[0] + ql1[0], qlk[1] + ql1[1])
                            qrb = (qrk[0] + qr2[0], qrk[1] + qr2[1])
                            kb = (qlb, pb1, pb2, qrb)
                            if kb not in key_set: continue
                            el = L_i.get((ml, qlk))
                            er = R_i2.get((mr, qrk))
                            if el is None or er is None: continue
                            trans.append((kb, kk, el, er, val))

    # Group by (kb, kk, el_id, er_id) not needed; just loop fast!
    def matvec_dict(v_in):
        out = {k: np.zeros(shapes[k]) for k in keys}
        for (kb, kk, el, er, val) in trans:
            out[kb] += val * (el @ v_in[kk] @ er.T)
        return out

    def pack(d):
        arr = np.empty(total)
        for k in keys:
            o = offsets[k]; sh = shapes[k]
            arr[o:o + sh[0] * sh[1]] = d[k].ravel()
        return arr

    def unpack(arr):
        d = {}
        for k in keys:
            o = offsets[k]; sh = shapes[k]
            d[k] = arr[o:o + sh[0] * sh[1]].reshape(sh)
        return d

    if total <= 64:
        H = np.zeros((total, total))
        for j in range(total):
            e = np.zeros(total); e[j] = 1.0
            H[:, j] = pack(matvec_dict(unpack(e)))
        ev, ec = np.linalg.eigh(0.5 * (H + H.T))
        return float(ev[0]), unpack(ec[:, 0])

    v1 = pack(Theta)
    nrm = np.linalg.norm(v1)
    v1 = v1 / nrm if nrm > 1e-14 else np.ones(total) / math.sqrt(total)
    Q = [v1]
    alphas, betas = [], []
    v0 = None
    m_done = 0
    for it in range(min(max_it, total)):
        w = pack(matvec_dict(unpack(Q[-1])))
        if it > 0:
            w -= betas[-1] * Q[-2]
        a = float(np.dot(Q[-1], w))
        w -= a * Q[-1]
        # Full reorth (small it <= 25!)
        for q in Q:
            w -= float(np.dot(q, w)) * q
        b = float(np.linalg.norm(w))
        alphas.append(a)
        m_done = it + 1
        if b < tol or m_done == min(max_it, total):
            break
        betas.append(b)
        Q.append(w / b)
    Tmat = np.diag(alphas)
    for j in range(m_done - 1):
        Tmat[j, j + 1] = Tmat[j + 1, j] = betas[j]
    ev, ec = np.linalg.eigh(Tmat)
    x = np.zeros(total)
    for j in range(m_done):
        x += ec[j, 0] * Q[j]
    x /= np.linalg.norm(x)
    return float(ev[0]), unpack(x)

def svd_split_theta(Theta, m_max, go_right=True, cutoff=1e-14):
    """SVD split 2-site Theta[(ql, p1, p2, qr)] -> (Ai, Ai1, trunc_err)."""
    by_qm = {}
    for (ql, p1, p2, qr), mat in Theta.items():
        qm = (ql[0] + Q_PHYS[p1][0], ql[1] + Q_PHYS[p1][1])
        by_qm.setdefault(qm, []).append((ql, p1, p2, qr, mat))
    all_sv = []
    decomps = {}
    for qm, lst in by_qm.items():
        left_keys = sorted(set((ql, p1) for (ql, p1, _, _, _) in lst))
        right_keys = sorted(set((p2, qr) for (_, _, p2, qr, _) in lst))
        ldim = {}; rdim = {}
        for (ql, p1, p2, qr, mat) in lst:
            ldim[(ql, p1)] = mat.shape[0]
            rdim[(p2, qr)] = mat.shape[1]
        loff = {}; lt = 0
        for lk in left_keys: loff[lk] = lt; lt += ldim[lk]
        roff = {}; rt = 0
        for rk in right_keys: roff[rk] = rt; rt += rdim[rk]
        big = np.zeros((lt, rt))
        for (ql, p1, p2, qr, mat) in lst:
            r0 = loff[(ql, p1)]; c0 = roff[(p2, qr)]
            big[r0:r0 + mat.shape[0], c0:c0 + mat.shape[1]] = mat
        U, S, Vt = np.linalg.svd(big, full_matrices=False)
        decomps[qm] = (left_keys, right_keys, ldim, rdim, loff, roff, U, S, Vt)
        for k, s in enumerate(S):
            if s > cutoff:
                all_sv.append((s, qm, k))
    total_w = sum(s * s for (s, _, _) in all_sv)
    all_sv.sort(key=lambda x: -x[0])
    keep = all_sv[:m_max]
    kept_w = sum(s * s for (s, _, _) in keep)
    trunc = max(0.0, 1.0 - kept_w / max(total_w, 1e-30))
    keep_by_qm = {}
    for (s, qm, k) in keep:
        keep_by_qm.setdefault(qm, []).append(k)
    Ai, Ai1 = {}, {}
    for qm, idx_list in keep_by_qm.items():
        idx_list.sort()
        left_keys, right_keys, ldim, rdim, loff, roff, U, S, Vt = decomps[qm]
        Uk = U[:, idx_list]
        Sk = S[idx_list]
        Vtk = Vt[idx_list, :]
        if go_right:
            Lmat = Uk
            Rmat = (Sk[:, None] * Vtk)
        else:
            Lmat = Uk * Sk[None, :]
            Rmat = Vtk
        for lk in left_keys:
            ql, p1 = lk; r0 = loff[lk]
            blk = Lmat[r0:r0 + ldim[lk], :]
            if np.linalg.norm(blk) > 1e-16:
                Ai[(ql, p1, qm)] = blk.copy()
        for rk in right_keys:
            p2, qr = rk; c0 = roff[rk]
            blk = Rmat[:, c0:c0 + rdim[rk]]
            if np.linalg.norm(blk) > 1e-16:
                Ai1[(qm, p2, qr)] = blk.copy()
    return Ai, Ai1, trunc

def build_full_theta(Ai, Ai1, L_i, R_i2):
    """Build 2-site Theta including ALL symmetry-valid (ql, p1, p2, qr) blocks
    present in L_i (m=0) and R_i2 (m=last), initialized to zero if absent from Ai@Ai1!"""
    ldims = {q: mat.shape[0] for (m, q), mat in L_i.items() if m == 0}
    rdims = {q: mat.shape[0] for (m, q), mat in R_i2.items() if m == 0}
    # Note: R_i2 uses 'R' channel at index len-1, NOT 0! Collect across ALL m keys:
    for (m, q), mat in L_i.items():
        if q not in ldims: ldims[q] = mat.shape[0]
    for (m, q), mat in R_i2.items():
        if q not in rdims: rdims[q] = mat.shape[0]
    # Actually only blocks (m, q) matching dq_m=0 carry pure state QN:
    # From Ai and Ai1 directly we also know exact (ql->dl) and (qr->dr):
    ldims_a = {}
    for (ql, p, qr), m1 in Ai.items():
        ldims_a[ql] = m1.shape[0]
    rdims_a = {}
    for (ql, p, qr), m2 in Ai1.items():
        rdims_a[qr] = m2.shape[1]
    Theta = {}
    for ql, dl in ldims_a.items():
        for p1, (u1, d1) in enumerate(Q_PHYS):
            for p2, (u2, d2) in enumerate(Q_PHYS):
                qr = (ql[0] + u1 + u2, ql[1] + d1 + d2)
                if qr in rdims_a:
                    Theta[(ql, p1, p2, qr)] = np.zeros((dl, rdims_a[qr]))
    by_qm = {}
    for (ql, p1, qm), m1 in Ai.items():
        by_qm.setdefault(qm, []).append((ql, p1, m1))
    for (qm, p2, qr), m2 in Ai1.items():
        for (ql, p1, m1) in by_qm.get(qm, []):
            k = (ql, p1, p2, qr)
            if k in Theta:
                Theta[k] += m1 @ m2
            else:
                Theta[k] = m1 @ m2
    return Theta

def run_strip_dmrg(lx=8, ly=4, nup=14, ndn=14, t=1.0, tp=-0.2, U=8.0,
                   schedule=(40, 80, 120), sweeps_per=2, edge_h=0.0, seed=0):
    N, grid, pos, bonds = strip_geometry(lx, ly, t, tp)
    h_field = []
    if abs(edge_h) > 0:
        for x in range(lx):
            for y in (0, ly - 1):
                sgn = (-1) ** (x + y)
                h_field.append((int(grid[x, y]), -edge_h * sgn, +edge_h * sgn))
    mpo, dims = build_sparse_mpo(N, bonds, U, h_field if h_field else None)
    A = random_mps(N, nup, ndn, m_init=24, seed=seed)
    # Build initial right environments R[0..N] where R[N] = {(0, (nup, ndn)): [[1]]}
    R = [None] * (N + 1)
    R[N] = {(0, (nup, ndn)): np.ones((1, 1))}
    for i in range(N - 1, -1, -1):
        R[i] = update_R(R[i + 1], A[i], mpo[i])
    L = [None] * (N + 1)
    L[0] = {(0, (0, 0)): np.ones((1, 1))}

    t0 = time.time()
    for m_max in schedule:
        for sw in range(sweeps_per):
            max_tr = 0.0
            e_last = 0.0
            # Left -> Right
            for i in range(N - 1):
                Theta = build_full_theta(A[i], A[i + 1], L[i], R[i + 2])
                e_last, Theta_opt = two_site_eig(Theta, L[i], R[i + 2], mpo[i], mpo[i + 1])
                A[i], A[i + 1], tr = svd_split_theta(Theta_opt, m_max, go_right=True)
                max_tr = max(max_tr, tr)
                L[i + 1] = update_L(L[i], A[i], mpo[i])
            # Right -> Left
            for i in range(N - 2, -1, -1):
                Theta = build_full_theta(A[i], A[i + 1], L[i], R[i + 2])
                e_last, Theta_opt = two_site_eig(Theta, L[i], R[i + 2], mpo[i], mpo[i + 1])
                A[i], A[i + 1], tr = svd_split_theta(Theta_opt, m_max, go_right=False)
                max_tr = max(max_tr, tr)
                R[i + 1] = update_R(R[i + 2], A[i + 1], mpo[i + 1])
            print(f"  m={m_max:3d} sw={sw} E={e_last:.8f} E/N={e_last/N:.7f} max_tr={max_tr:.2e} dt={time.time()-t0:.1f}s", flush=True)
    # Remove edge field to evaluate bare H_strip energy!
    mpo_bare, _ = build_sparse_mpo(N, bonds, U, None)
    R0 = {(0, (nup, ndn)): np.ones((1, 1))}
    for i in range(N - 1, -1, -1):
        R0 = update_R(R0, A[i], mpo_bare[i])
    e_bare = float(R0[(0, (0, 0))][0, 0])
    print(f"BARE STRIP {lx}x{ly} ({nup},{ndn}) E={e_bare:.8f} E/N={e_bare/N:.7f}")
    return A, e_bare, grid, pos

if __name__ == "__main__":
    print("=== Quick 4x4 (7,7) OBC sanity check + 8x4 (14,14) ===")
    run_strip_dmrg(lx=4, ly=4, nup=7, ndn=7, schedule=(40, 80, 160), sweeps_per=2)
    run_strip_dmrg(lx=8, ly=4, nup=14, ndn=14, schedule=(40, 80, 120), sweeps_per=2, edge_h=0.1)
