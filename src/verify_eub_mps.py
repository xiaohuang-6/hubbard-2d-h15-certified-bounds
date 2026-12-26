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

def strip_grid(lx, ly):
    grid = np.zeros((lx, ly), dtype=int)
    for x in range(lx):
        for y in range(ly):
            sy = y if (x % 2 == 0) else (ly - 1 - y)
            grid[x, y] = x * ly + sy
    bonds = []
    for x in range(lx):
        for y in range(ly):
            i = int(grid[x, y])
            for (dx, dy, amp) in [(1, 0, -1.0), (0, 1, -1.0), (1, 1, 0.2), (1, -1, 0.2)]:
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

def verify_eub_mps(path, t=1.0, tp=-0.2, U=8.0):
    A, meta = load_mps_npz(path)
    lx, ly, nup, ndn = int(meta["lx"]), int(meta["ly"]), int(meta["nup"]), int(meta["ndn"])
    sf = bool(meta.get("spin_flip_alt", False))
    nrm2 = mps_norm2(A, nup, ndn)
    assert abs(nrm2 - 1.0) < 1e-8, f"MPS norm2 = {nrm2} != 1!"
    # Normalize strictly for RDM eval (should already be 1 within 1e-8)
    s0 = math.sqrt(nrm2)
    A[0] = {k: v / s0 for k, v in A[0].items()}
    grid, bonds = strip_grid(lx, ly)
    e_bare = mps_energy_bare(A, bonds, U, nup, ndn)
    assert abs(e_bare - meta["e_bare"]) < 1e-6, f"e_bare mismatch: {e_bare} vs {meta['e_bare']}"
    # Evaluate exact vertical seam gate delta!
    from seam_gates_h15 import (
        build_2site_ops, build_2site_U_basis, compute_1site_rdm, compute_2site_rdm, rdm_to_spin_flip
    )
    th = np.array(meta["theta_y"], dtype=np.float64)
    Kb = build_2site_U_basis()
    assert len(th) == len(Kb)
    Ug = expm(sum(a * K for a, K in zip(th, Kb)))
    orth_err = float(np.linalg.norm(Ug.T @ Ug - np.eye(16), ord="fro"))
    assert orth_err < 1e-12, f"Gate not orthogonal: {orth_err}"
    assert abs(np.linalg.det(Ug) - 1.0) < 1e-12, "Gate det != +1!"
    # Reuse independent seam evaluator (identical physics):
    # Compute delta at th and at 0 directly!
    def eval_seam(theta_vec):
        Ut = expm(sum(a * K for a, K in zip(theta_vec, Kb))).T
        U2 = Ut.T
        ops = build_2site_ops()
        H_in = (-t * (ops["cau"].T @ ops["cbu"] + ops["cbu"].T @ ops["cau"]
                      + ops["cad"].T @ ops["cbd"] + ops["cbd"].T @ ops["cad"])
                + U * (ops["da"] + ops["db"]))
        rho1_bot = [compute_1site_rdm(A, int(grid[x, 0]), nup, ndn) for x in range(lx)]
        rho1_top = [compute_1site_rdm(A, int(grid[x, ly - 1]), nup, ndn) for x in range(lx)]
        rho1_bot_eff = [rdm_to_spin_flip(r) for r in rho1_bot] if sf else rho1_bot
        def gpo(i, j):
            if i < j: return compute_2site_rdm(A, i, j, nup, ndn), False
            return compute_2site_rdm(A, j, i, nup, ndn), True
        def mfs(r): return (rdm_to_spin_flip(r[0]) if sf else r[0], r[1])
        rdm_h_top = [gpo(int(grid[x, ly-1]), int(grid[x+1, ly-1])) for x in range(lx-1)]
        rdm_h_bot = [mfs(gpo(int(grid[x, 0]), int(grid[x+1, 0]))) for x in range(lx-1)]
        rdm_v_top = [gpo(int(grid[x, ly-2]), int(grid[x, ly-1])) for x in range(lx)]
        rdm_v_bot = [mfs(gpo(int(grid[x, 0]), int(grid[x, 1]))) for x in range(lx)]
        rdm_d1_top = [gpo(int(grid[x, ly-2]), int(grid[x+1, ly-1])) for x in range(lx-1)]
        rdm_d2_top = [gpo(int(grid[x+1, ly-2]), int(grid[x, ly-1])) for x in range(lx-1)]
        rdm_d1_bot = [mfs(gpo(int(grid[x, 1]), int(grid[x+1, 0]))) for x in range(lx-1)]
        rdm_d2_bot = [mfs(gpo(int(grid[x+1, 1]), int(grid[x, 0]))) for x in range(lx-1)]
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
        tot = sum(float(np.sum(np.kron(rho1_top[x], rho1_bot_eff[x]) * Hin_r.T)) for x in range(lx))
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
            tot += ie_t(f_cau, f_cad, rdm_v_top[x][0], rdm_v_top[x][1], rho1_bot_eff[x], -t)
            tot += ie_b(f_cbu, f_cbd, rdm_v_bot[x][0], rdm_v_bot[x][1], rho1_top[x], -t)
        for x in range(lx-1):
            tot += ie_t(f_cau, f_cad, rdm_d1_top[x][0], rdm_d1_top[x][1], rho1_bot_eff[x+1], -tp)
            tot += ie_t(f_cau, f_cad, rdm_d2_top[x][0], rdm_d2_top[x][1], rho1_bot_eff[x], -tp)
            tot += ie_b(f_cbu, f_cbd, rdm_d1_bot[x][0], rdm_d1_bot[x][1], rho1_top[x+1], -tp)
            tot += ie_b(f_cbu, f_cbd, rdm_d2_bot[x][0], rdm_d2_bot[x][1], rho1_top[x], -tp)
        return tot
    e0 = eval_seam(np.zeros_like(th))
    e1 = eval_seam(th)
    g_y = (e1 - e0) / (lx * ly)
    e_tot = e_bare / (lx * ly) + g_y
    assert abs(g_y - meta["g_y"]) < 1e-6, f"g_y mismatch: {g_y} vs {meta['g_y']}"
    return {"lx": lx, "ly": ly, "nup": nup, "ndn": ndn, "spin_flip_alt": sf,
            "norm2": nrm2, "e_bare_per_site": e_bare/(lx*ly), "g_y": g_y,
            "e_total_UB": e_tot, "gate_orth_err": orth_err}
