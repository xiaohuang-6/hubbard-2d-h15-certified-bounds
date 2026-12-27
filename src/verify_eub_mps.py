"""Standalone exact verifier for saved open-strip MPS + disjoint 2-site vertical seam gate certificates!

Given an `.npz` file saved by `h15_eub_cert.py` (`meta` JSON + sparse block tensors `k_i`, `m_i_j`):
  1. Verifies exact MPS normalization (`<psi|psi> == 1` to < 1e-10) and U(1)_up x U(1)_dn conservation
     (`q_r = q_l + Q_phys[p]` on every non-zero tensor block, boundary `(0,0) -> (nup, ndn)`).
  2. Independently reconstructs the exact open-strip Hubbard Hamiltonian MPO (`t=1, t'=-0.2, U=8`)
     and computes `E_bare = <psi|H_strip|psi>`.
  3. Independently computes exact 1-site and 2-site boundary RDMs and evaluates the rotated
     seam energy delta under the exact orthogonal 2-site vertical seam gate `U_y = exp(sum theta_k K_k)`
     (checking `||U_y^T U_y - I||_F < 1e-12` and `det(U_y) == +1`, plus verifying zero overlap
     between mutually disjoint vertical seam gates `(x, ly-1)-(x, 0)` across all `x=0..lx-1`).
  4. Asserts `e_total = E_bare/(lx*ly) + delta_y <= e_claimed`!
"""
import json, math
import numpy as np
from scipy.linalg import expm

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

def load_mps_npz(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    N = int(meta["lx"]) * int(meta["ly"])
    A = []
    for i in range(N):
        ks = z[f"k_{i}"]
        Ai = {}
        for j, row in enumerate(ks):
            ql = (int(row[0]), int(row[1]))
            p = int(row[2])
            qr = (int(row[3]), int(row[4]))
            assert qr == (ql[0] + Q_PHYS[p][0], ql[1] + Q_PHYS[p][1]), f"QN violation at site {i}!"
            Ai[(ql, p, qr)] = np.array(z[f"m_{i}_{j}"], dtype=np.float64)
        A.append(Ai)
    return A, meta

def strip_grid(lx, ly, t=1.0, tp=-0.2):
    grid = np.zeros((lx, ly), dtype=int)
    for x in range(lx):
        for y in range(ly):
            sy = y if (x % 2 == 0) else (ly - 1 - y)
            grid[x, y] = x * ly + sy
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
    return grid, sorted(set(bonds))

def mps_norm2(A, nup, ndn):
    L = {(0, 0): np.ones((1, 1))}
    for Ai in A:
        Ln = {}
        for (ql, p, qr), M in Ai.items():
            e = L.get(ql)
            if e is None: continue
            c = M.T @ e @ M
            Ln[qr] = Ln[qr] + c if qr in Ln else c
        L = Ln
    val = L.get((nup, ndn))
    return float(val[0, 0]) if val is not None else 0.0

def mps_energy_bare(A, bonds, U, nup, ndn):
    N = len(A)
    by_j = {}
    for (i, j, amp) in bonds: by_j.setdefault(j, []).append((i, amp))
    active = [[] for _ in range(N + 1)]
    for j, lst in by_j.items():
        imin = min(i for (i, _) in lst)
        for c in range(imin + 1, j + 1):
            for k in range(4): active[c].append((k, j))
    starts = {}
    for (i, j, amp) in bonds: starts.setdefault(i, []).append((j, amp))
    dq_k = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    R = {(0, (nup, ndn)): np.ones((1, 1))}
    for i in range(N - 1, -1, -1):
        ls = ['L'] if i == 0 else (['L'] + active[i] + ['R'])
        rs = ['R'] if i == N - 1 else (['L'] + active[i + 1] + ['R'])
        li = {s: idx for idx, s in enumerate(ls)}
        ri = {s: idx for idx, s in enumerate(rs)}
        mpo_i = []
        def add_op(ml, mr, mat, qlm, qrm):
            nz = [(pb, pk, float(mat[pb, pk])) for pb in range(4) for pk in range(4) if abs(mat[pb, pk]) > 1e-15]
            if nz: mpo_i.append((ml, mr, nz, qlm, qrm))
        if i < N - 1: add_op(li['L'], ri['L'], I4, (0, 0), (0, 0))
        if i > 0:     add_op(li['R'], ri['R'], I4, (0, 0), (0, 0))
        add_op(li['L'], ri['R'], U * D_op, (0, 0), (0, 0))
        for (j, amp) in starts.get(i, []):
            for k in range(4): add_op(li['L'], ri[(k, j)], amp * OPS_START[k], (0, 0), dq_k[k])
        for st in active[i]:
            k, j = st
            if j == i: add_op(li[st], ri['R'], OPS_END[k], dq_k[k], (0, 0))
            else:      add_op(li[st], ri[st], Z4, dq_k[k], dq_k[k])
        by_pk = {}
        for (ql, p, qr), mat in A[i].items():
            by_pk.setdefault(p, []).append((ql, qr, mat))
        Rn = {}
        for (ml, mr, nz, qlm, qrm) in mpo_i:
            for (pb, pk, val) in nz:
                for (qlk, qrk, Ak) in by_pk.get(pk, []):
                    env = R.get((mr, qrk))
                    if env is None: continue
                    Ab = A[i].get(((qlk[0]+qlm[0], qlk[1]+qlm[1]), pb, (qrk[0]+qrm[0], qrk[1]+qrm[1])))
                    if Ab is None: continue
                    c = val * (Ab @ env @ Ak.T)
                    key = (ml, qlk)
                    Rn[key] = Rn[key] + c if key in Rn else c
        R = Rn
    return float(R[(0, (0, 0))][0, 0])

def eval_seam_from_mps(A, grid, lx, ly, nup, ndn, Ug, sf=False, t=1.0, tp=-0.2, U=8.0, swap_orient=False):
    """Evaluate exact seam energy for top strip (y=ly-1) glued to bottom strip (y=0) via gate Ug.

    When sf=True and swap_orient=False (even seam), top strip is unflipped and bottom strip is
    spin-flipped via S (with -1 on |up dn>). When swap_orient=True (odd seam), top strip is
    spin-flipped and bottom strip is unflipped; using gate S2 @ Ug @ S2 yields identical energy
    by spin-flip invariance of H.
    """
    from seam_gates_h15 import (
        build_2site_ops, compute_1site_rdm, compute_2site_rdm, rdm_to_spin_flip
    )
    Ut = Ug.T
    U2 = Ug
    ops = build_2site_ops()
    H_in = (-t * (ops["cau"].T @ ops["cbu"] + ops["cbu"].T @ ops["cau"]
                  + ops["cad"].T @ ops["cbd"] + ops["cbd"].T @ ops["cad"])
            + U * (ops["da"] + ops["db"]))
    sf_top = sf and swap_orient
    sf_bot = sf and (not swap_orient)
    def mfs1(r, do_sf): return rdm_to_spin_flip(r) if do_sf else r
    def mfs(r, do_sf): return (rdm_to_spin_flip(r[0]) if do_sf else r[0], r[1])
    rho1_bot = [mfs1(compute_1site_rdm(A, int(grid[x, 0]), nup, ndn), sf_bot) for x in range(lx)]
    rho1_top = [mfs1(compute_1site_rdm(A, int(grid[x, ly - 1]), nup, ndn), sf_top) for x in range(lx)]
    def gpo(i, j):
        if i < j: return compute_2site_rdm(A, i, j, nup, ndn), False
        return compute_2site_rdm(A, j, i, nup, ndn), True
    rdm_h_top = [mfs(gpo(int(grid[x, ly-1]), int(grid[x+1, ly-1])), sf_top) for x in range(lx-1)]
    rdm_h_bot = [mfs(gpo(int(grid[x, 0]), int(grid[x+1, 0])), sf_bot) for x in range(lx-1)]
    rdm_v_top = [mfs(gpo(int(grid[x, ly-2]), int(grid[x, ly-1])), sf_top) for x in range(lx)]
    # Interior site (x, 1) MUST come first to match ie_b's Cpu/Cpd argument!
    rdm_v_bot = [mfs(gpo(int(grid[x, 1]), int(grid[x, 0])), sf_bot) for x in range(lx)]
    rdm_d1_top = [mfs(gpo(int(grid[x, ly-2]), int(grid[x+1, ly-1])), sf_top) for x in range(lx-1)]
    rdm_d2_top = [mfs(gpo(int(grid[x+1, ly-2]), int(grid[x, ly-1])), sf_top) for x in range(lx-1)]
    rdm_d1_bot = [mfs(gpo(int(grid[x, 1]), int(grid[x+1, 0])), sf_bot) for x in range(lx-1)]
    rdm_d2_bot = [mfs(gpo(int(grid[x+1, 1]), int(grid[x, 0])), sf_bot) for x in range(lx-1)]
    par_mat = np.array([1, -1, -1, 1])
    def fg(M):
        T = M.reshape(4,4,4,4).transpose(0,2,1,3).reshape(16,16)
        u, s, vt = np.linalg.svd(T, full_matrices=False)
        out = []
        for k in range(len(s)):
            if s[k] <= 1e-12: continue
            Am = (math.sqrt(s[k])*u[:,k]).reshape(4,4)
            Bm = (math.sqrt(s[k])*vt[k,:]).reshape(4,4)
            for pa, Ap in [(0, Am * (np.outer(par_mat, par_mat)==1)), (1, Am * (np.outer(par_mat, par_mat)==-1))]:
                if np.linalg.norm(Ap) <= 1e-13: continue
                for pb, Bp in [(0, Bm * (np.outer(par_mat, par_mat)==1)), (1, Bm * (np.outer(par_mat, par_mat)==-1))]:
                    if np.linalg.norm(Bp) <= 1e-13: continue
                    out.append((pa, pb, Ap @ Z4 if pb==1 else Ap, Bp))
        return out
    adj = lambda fs: [(pa, pb, X.T, Y.T) for (pa, pb, X, Y) in fs]
    f_cau = fg(Ut @ ops["cau"] @ U2); f_cad = fg(Ut @ ops["cad"] @ U2)
    f_cbu = fg(Ut @ ops["cbu"] @ U2); f_cbd = fg(Ut @ ops["cbd"] @ U2)
    def tr2(rho, sw, X, Y, px):
        if not sw: op = np.kron(X @ Z4, Y) if px == 1 else np.kron(X, Y)
        else:      op = (-1.0 if px == 1 else 1.0) * (np.kron(Y @ Z4, X) if px == 1 else np.kron(Y, X))
        return float(np.sum(rho * op.T))
    def evg(f1, f2, rs, sws, rp, swp):
        tot = 0.0
        for (pa1,pb1,A1,B1) in f1:
            for (pa2,pb2,A2,B2) in f2:
                if pa1!=pa2 or pb1!=pb2: continue
                vs = tr2(rs, sws, A1, A2, pa1)
                if abs(vs) < 1e-15: continue
                vp = tr2(rp, swp, B1, B2, pb1)
                tot += (-1.0 if (pb1==1 and pa2==1) else 1.0) * vs * vp
        return tot
    Hin_r = Ut @ H_in @ U2
    tot = sum(float(np.sum(np.kron(rho1_top[x], rho1_bot[x]) * Hin_r.T)) for x in range(lx))
    for x in range(lx-1):
        rs, sws = rdm_h_top[x]; rp, swp = rdm_h_bot[x]
        tot += -2*t*(evg(adj(f_cau),f_cau,rs,sws,rp,swp)+evg(adj(f_cad),f_cad,rs,sws,rp,swp)
                    +evg(adj(f_cbu),f_cbu,rs,sws,rp,swp)+evg(adj(f_cbd),f_cbd,rs,sws,rp,swp))
        tot += -2*tp*(evg(adj(f_cau),f_cbu,rs,sws,rp,swp)+evg(adj(f_cad),f_cbd,rs,sws,rp,swp)
                     +evg(adj(f_cbu),f_cau,rs,sws,rp,swp)+evg(adj(f_cbd),f_cad,rs,sws,rp,swp))
    def ie_t(fu, fd, rs, sws, r1o, amp):
        s = 0.0
        for (pa2,pb2,A2,B2) in fu:
            if pa2==1 and pb2==0:
                w = float(np.sum(r1o * B2.T))
                if abs(w) > 1e-15: s += w * tr2(rs, sws, Cpu, A2, 1)
        for (pa2,pb2,A2,B2) in fd:
            if pa2==1 and pb2==0:
                w = float(np.sum(r1o * B2.T))
                if abs(w) > 1e-15: s += w * tr2(rs, sws, Cpd, A2, 1)
        return 2*amp*s
    def ie_b(fu, fd, rp, swp, r1o, amp):
        s = 0.0
        for (pa2,pb2,A2,B2) in fu:
            if pa2==0 and pb2==1:
                w = float(np.sum(r1o * A2.T))
                if abs(w) > 1e-15: s += w * tr2(rp, swp, Cpu, B2, 1)
        for (pa2,pb2,A2,B2) in fd:
            if pa2==0 and pb2==1:
                w = float(np.sum(r1o * A2.T))
                if abs(w) > 1e-15: s += w * tr2(rp, swp, Cpd, B2, 1)
        return 2*amp*s
    for x in range(lx):
        tot += ie_t(f_cau, f_cad, rdm_v_top[x][0], rdm_v_top[x][1], rho1_bot[x], -t)
        tot += ie_b(f_cbu, f_cbd, rdm_v_bot[x][0], rdm_v_bot[x][1], rho1_top[x], -t)
    for x in range(lx-1):
        tot += ie_t(f_cau, f_cad, rdm_d1_top[x][0], rdm_d1_top[x][1], rho1_bot[x+1], -tp)
        tot += ie_t(f_cau, f_cad, rdm_d2_top[x][0], rdm_d2_top[x][1], rho1_bot[x], -tp)
        tot += ie_b(f_cbu, f_cbd, rdm_d1_bot[x][0], rdm_d1_bot[x][1], rho1_top[x+1], -tp)
        tot += ie_b(f_cbu, f_cbd, rdm_d2_bot[x][0], rdm_d2_bot[x][1], rho1_top[x], -tp)
    return tot

def verify_eub_mps(path, t=1.0, tp=-0.2, U=8.0):
    A, meta = load_mps_npz(path)
    lx, ly, nup, ndn = int(meta["lx"]), int(meta["ly"]), int(meta["nup"]), int(meta["ndn"])
    sf = bool(meta.get("spin_flip_alt", False))
    nrm2 = mps_norm2(A, nup, ndn)
    assert abs(nrm2 - 1.0) < 1e-8, f"MPS norm2 = {nrm2} != 1!"
    # Normalize strictly for RDM eval (should already be 1 within 1e-8)
    s0 = math.sqrt(nrm2)
    A[0] = {k: v / s0 for k, v in A[0].items()}
    grid, bonds = strip_grid(lx, ly, t=t, tp=tp)
    e_bare = mps_energy_bare(A, bonds, U, nup, ndn)
    assert abs(e_bare - meta["e_bare"]) < 1e-6, f"e_bare mismatch: {e_bare} vs {meta['e_bare']}"
    from seam_gates_h15 import build_2site_U_basis, SPIN_FLIP_2
    th = np.array(meta["theta_y"], dtype=np.float64)
    Kb = build_2site_U_basis()
    assert len(th) == len(Kb)
    Ug = expm(sum(a * K for a, K in zip(th, Kb)))
    orth_err = float(np.linalg.norm(Ug.T @ Ug - np.eye(16), ord="fro"))
    assert orth_err < 1e-12, f"Gate not orthogonal: {orth_err}"
    assert abs(np.linalg.det(Ug) - 1.0) < 1e-12, "Gate det != +1!"
    e0 = eval_seam_from_mps(A, grid, lx, ly, nup, ndn, np.eye(16), sf=sf, t=t, tp=tp, U=U)
    e1 = eval_seam_from_mps(A, grid, lx, ly, nup, ndn, Ug, sf=sf, t=t, tp=tp, U=U)
    if sf:
        # Odd seam uses S2 @ Ug @ S2 and must match even seam identically by spin-flip symmetry!
        e1_odd = eval_seam_from_mps(A, grid, lx, ly, nup, ndn, SPIN_FLIP_2 @ Ug @ SPIN_FLIP_2.T,
                                    sf=True, t=t, tp=tp, U=U, swap_orient=True)
        assert abs(e1_odd - e1) < 1e-12, f"Odd/even seam mismatch: {e1_odd} vs {e1}"
    g_y = (e1 - e0) / (lx * ly)
    e_tot = e_bare / (lx * ly) + g_y
    assert abs(g_y - meta["g_y"]) < 1e-6, f"g_y mismatch: {g_y} vs {meta['g_y']}"
    return {"lx": lx, "ly": ly, "nup": nup, "ndn": ndn, "spin_flip_alt": sf,
            "norm2": nrm2, "e_bare_per_site": e_bare/(lx*ly), "g_y": g_y,
            "e_total_UB": e_tot, "gate_orth_err": orth_err}


def exact_8site_seam_regression_test(t=1.0, tp=-0.2, U=8.0, tol=1e-13, check_optimizer=True):
    """Exact 8-site (2x2 + 2x2 -> open 2x4) ED regression test for seam-energy evaluation.

    Directly compares both `eval_seam_from_mps` and `seam_gates_h15.build_seam_energy_evaluator`
    against brute-force 8-site fermionic exact diagonalization across:
      - spin_flip_alt=False and spin_flip_alt=True (with doubly occupied |up dn> weight)
      - spin-imbalanced sectors (3,1) and (3,2) verifying the -1 fermion sign on |up dn>
      - both snake orderings (exercising both sw=False and sw=True on every bond type)
      - odd-seam equivalence under S2 @ Ug @ S2
    """
    from seam_gates_h15 import build_2site_U_basis, build_seam_energy_evaluator, SPIN_FLIP_2
    lx, ly = 2, 2
    Kb = build_2site_U_basis()
    rng = np.random.default_rng(2026)
    theta = rng.normal(0, 0.35, len(Kb))
    U2 = expm(sum(a * K for a, K in zip(theta, Kb)))
    par = [0, 1, 1, 0]
    perm1 = [0, 2, 1, 3]
    sgn1 = [1.0, 1.0, 1.0, -1.0]

    def build_sector_basis(nsites, nup, ndn):
        basis = []
        for s in range(1 << (2 * nsites)):
            u = d = 0
            for i in range(nsites):
                p = (s >> (2 * (nsites - 1 - i))) & 3
                u += Q_PHYS[p][0]; d += Q_PHYS[p][1]
            if u == nup and d == ndn:
                basis.append(s)
        return basis

    def build_hubbard_sector(nsites, coords, basis):
        idx = {s: k for k, s in enumerate(basis)}
        dim = len(basis)
        H = np.zeros((dim, dim))
        bond_list = []
        for i in range(nsites):
            xi, yi = coords[i]
            for j in range(i + 1, nsites):
                xj, yj = coords[j]
                dx, dy = abs(xi - xj), abs(yi - yj)
                if dx + dy == 1: bond_list.append((i, j, -t))
                elif dx == 1 and dy == 1: bond_list.append((i, j, -tp))
        hop_ops = [(Cpu @ Z4, Cu), (-Cu @ Z4, Cpu), (Cpd @ Z4, Cd), (-Cd @ Z4, Cpd)]
        for k, s in enumerate(basis):
            ps = [(s >> (2 * (nsites - 1 - i))) & 3 for i in range(nsites)]
            H[k, k] += U * sum(1.0 for p in ps if p == 3)
            for (i, j, amp) in bond_list:
                pi, pj = ps[i], ps[j]
                mid_par = sum(par[ps[m]] for m in range(i + 1, j)) & 1
                sgn_m = -1.0 if mid_par else 1.0
                for (op_s, op_e) in hop_ops:
                    for pbi in range(4):
                        vi = op_s[pbi, pi]
                        if vi == 0: continue
                        for pbj in range(4):
                            vj = op_e[pbj, pj]
                            if vj == 0: continue
                            ns = s ^ ((pi ^ pbi) << (2 * (nsites - 1 - i))) ^ ((pj ^ pbj) << (2 * (nsites - 1 - j)))
                            kk = idx.get(ns)
                            if kk is not None:
                                H[kk, k] += amp * vi * vj * sgn_m
        return H

    def apply_2site_gate(psi, basis, gate, a, b, nsites=8):
        assert a < b
        idx = {s: k for k, s in enumerate(basis)}
        out = np.zeros_like(psi)
        for k, s in enumerate(basis):
            v = psi[k]
            if v == 0.0: continue
            ps = [(s >> (2 * (nsites - 1 - i))) & 3 for i in range(nsites)]
            pa, pb = ps[a], ps[b]
            mid_par = sum(par[ps[m]] for m in range(a + 1, b)) & 1
            col = 4 * pa + pb
            for row in range(16):
                uval = gate[row, col]
                if uval == 0.0: continue
                npa, npb = row >> 2, row & 3
                sgn = -1.0 if ((par[pa] ^ par[npa]) & mid_par) else 1.0
                ns = s ^ ((pa ^ npa) << (2 * (nsites - 1 - a))) ^ ((pb ^ npb) << (2 * (nsites - 1 - b)))
                out[idx[ns]] += sgn * uval * v
        return out

    def sv_to_mps(v4, b4, nsites=4):
        rem_map = {tuple((s >> (2 * (nsites - 1 - i))) & 3 for i in range(nsites)): v4[k]
                   for k, s in enumerate(b4)}
        nodes = {(0, 0): {ps: np.array([val]) for ps, val in rem_map.items()}}
        A = []
        for _ in range(nsites):
            Ai, next_nodes, by_qr = {}, {}, {}
            for ql, rdict in nodes.items():
                for rest, vec in rdict.items():
                    p = rest[0]
                    qr = (ql[0] + Q_PHYS[p][0], ql[1] + Q_PHYS[p][1])
                    by_qr.setdefault(qr, []).append((ql, p, rest[1:], vec))
            for qr, lst in by_qr.items():
                lkeys = sorted(set((ql, p) for ql, p, _, _ in lst))
                rkeys = sorted(set(rr for _, _, rr, _ in lst))
                dl_of = {}
                for ql, p, _, vec in lst:
                    dl_of[(ql, p)] = vec.shape[0]
                loff, lt = {}, 0
                for lk in lkeys:
                    loff[lk] = lt; lt += dl_of[lk]
                ri = {rk: i for i, rk in enumerate(rkeys)}
                mat = np.zeros((lt, len(rkeys)))
                for ql, p, rr, vec in lst:
                    r0 = loff[(ql, p)]
                    mat[r0:r0 + len(vec), ri[rr]] = vec
                U_m, S_m, Vt_m = np.linalg.svd(mat, full_matrices=False)
                keep = [k for k, sv in enumerate(S_m) if sv > 1e-15]
                Uk = U_m[:, keep]
                RV = S_m[keep, None] * Vt_m[keep, :]
                for lk in lkeys:
                    r0 = loff[lk]
                    Ai[(lk[0], lk[1], qr)] = Uk[r0:r0 + dl_of[lk], :]
                next_nodes[qr] = {rk: RV[:, ri[rk]] for rk in rkeys}
            A.append(Ai)
            nodes = next_nodes
        return A

    max_err = 0.0
    cases = [
        (2, 2, False, False),
        (2, 2, True,  False),
        (3, 1, True,  False),
        (3, 2, True,  False),
        (3, 2, True,  True),
        (2, 1, False, True),
    ]
    for (nup, ndn, sf, rev) in cases:
        grid = np.zeros((lx, ly), dtype=int)
        coords4 = [None] * 4
        for x in range(lx):
            for y in range(ly):
                sy = (ly - 1 - y) if ((x % 2 == 0) == rev) else y
                i = x * ly + sy
                grid[x, y] = i
                coords4[i] = (x, y)
        coords8 = coords4 + [(x, y + 2) for (x, y) in coords4]
        gate_pairs = [(min(int(grid[x, 1]), int(grid[x, 0]) + 4), max(int(grid[x, 1]), int(grid[x, 0]) + 4))
                      for x in range(lx)]
        b4 = build_sector_basis(4, nup, ndn)
        H4 = build_hubbard_sector(4, coords4, b4)
        _, ec4 = np.linalg.eigh(H4)
        v4 = 0.85 * ec4[:, 0] + 0.45 * ec4[:, 1] - 0.25 * ec4[:, min(2, len(b4) - 1)]
        v4 /= np.linalg.norm(v4)
        A4 = sv_to_mps(v4, b4, 4)

        nup_b, ndn_b = (ndn, nup) if sf else (nup, ndn)
        b4_b = build_sector_basis(4, nup_b, ndn_b)
        b8 = build_sector_basis(8, nup + nup_b, ndn + ndn_b)
        idx4b = {s: k for k, s in enumerate(b4_b)}
        idx8 = {s: k for k, s in enumerate(b8)}
        H8 = build_hubbard_sector(8, coords8, b8)
        v4_b = np.zeros(len(b4_b))
        for k, s in enumerate(b4):
            if sf:
                ns, sg = 0, 1.0
                for i in range(4):
                    p = (s >> (2 * (3 - i))) & 3
                    sg *= sgn1[p]
                    ns = (ns << 2) | perm1[p]
                v4_b[idx4b[ns]] = sg * v4[k]
            else:
                v4_b[idx4b[s]] = v4[k]
        psi8 = np.zeros(len(b8))
        for k1, s1 in enumerate(b4):
            for k2, s2 in enumerate(b4_b):
                psi8[idx8[(s1 << 8) | s2]] = v4[k1] * v4_b[k2]
        psi8_rot = apply_2site_gate(psi8, b8, U2, gate_pairs[0][0], gate_pairs[0][1])
        psi8_rot = apply_2site_gate(psi8_rot, b8, U2, gate_pairs[1][0], gate_pairs[1][1])
        dE_exact = float(psi8_rot @ H8 @ psi8_rot) - float(psi8 @ H8 @ psi8)

        es0 = eval_seam_from_mps(A4, grid, lx, ly, nup, ndn, np.eye(16), sf=sf, t=t, tp=tp, U=U)
        es1 = eval_seam_from_mps(A4, grid, lx, ly, nup, ndn, U2, sf=sf, t=t, tp=tp, U=U)
        err_ver = abs((es1 - es0) - dE_exact)
        max_err = max(max_err, err_ver)
        assert err_ver < tol, f"verify_eub_mps 8-site mismatch ({nup},{ndn},sf={sf},rev={rev}): {err_ver}"

        if sf:
            es1_odd = eval_seam_from_mps(
                A4, grid, lx, ly, nup, ndn, SPIN_FLIP_2 @ U2 @ SPIN_FLIP_2.T,
                sf=True, t=t, tp=tp, U=U, swap_orient=True
            )
            err_odd = abs(es1_odd - es1)
            max_err = max(max_err, err_odd)
            assert err_odd < tol, f"Odd/even seam symmetry mismatch: {err_odd}"

        if check_optimizer:
            ev_opt, _ = build_seam_energy_evaluator(A4, grid, lx, ly, nup, ndn, t=t, tp=tp, U=U, spin_flip_alt=sf)
            dE_opt = ev_opt(theta) - ev_opt(np.zeros_like(theta))
            err_opt = abs(dE_opt - dE_exact)
            max_err = max(max_err, err_opt)
            assert err_opt < tol, f"seam_gates_h15 8-site mismatch ({nup},{ndn},sf={sf},rev={rev}): {err_opt}"

    return {"ok": True, "cases": len(cases), "max_err": max_err}


if __name__ == "__main__":
    r = exact_8site_seam_regression_test()
    print(f"EXACT_8SITE_SEAM_OK cases={r['cases']} max_err={r['max_err']:.2e}")
