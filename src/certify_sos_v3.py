"""Upgraded 60-dps flint.arb 2nd-order 4-corner Taylor quadtree SOS verifier (v3).

Rigorous improvements over v2 (100% sound on ALL of [0, pi] x [-pi, pi]):
  1. Certified spectral norm upper bound ||G_r||_2 <= lam_r via Arb Cholesky of lam_r*I +- G_r > 0
     (replaces loose Frobenius norm ||G_r||_F, cutting remainder by ~1.5-2x).
  2. Per-cell interval cosine bound: on cell [k0x-hx, k0x+hx] x [k0y-hx, k0y+hx],
     cos(k.r) in cos(u0 +- du_r) where du_r = hx(|rx|+|ry|), so the exact Lagrange 2nd-order
     remainder is sum_r du_r^2 * max(|cos(u0 +- du_r)|) * lam_r (another ~1.5-2x tighter!).
  3. Supports max_depth=7 and compact leaf caps (up to 12000 leaves), plus optional precomputed
     `quadtree_hint` (list of [ix, iy, d] + eps_k): Pass 2 independently verifies EXACT integer
     area coverage AND 60-dps flint.arb 4-corner Cholesky on EVERY leaf — zero trust in hint!
  4. Saves/returns exact certified c_cert_lo = lower(c_raw) - upper(eps_id) - upper(total_norm_pen).
"""
import json, math, os, sys, time
import numpy as np
from flint import arb, ctx

from certify_kspace_arb import arb_cholesky_pd
from certify_sos_fast import (
    canon_monomial_exact, shift_m, adj_m, sym_add_scaled_arb,
    mul_poly_arb, parse_arb, build_h0_arb, verify_exact_pipi_identity,
)

def certified_spec_norm_arb(G, Mk):
    """Return exact arb upper bound lam >= ||G||_2 certified via Arb Cholesky of lam*I +- G > 0."""
    Gf = np.array([[float(G[i][j].mid()) for j in range(Mk)] for i in range(Mk)])
    s_est = float(np.linalg.norm(Gf, 2))
    lam_f = max(s_est * 1.0005, s_est + 1e-10)
    for mult in (1.0, 1.01, 1.1, 2.0):
        lam = arb(lam_f * mult)
        Gp = [[(lam - G[i][j] if i == j else -G[i][j]) for j in range(Mk)] for i in range(Mk)]
        Gm = [[(lam + G[i][j] if i == j else  G[i][j]) for j in range(Mk)] for i in range(Mk)]
        if arb_cholesky_pd(Gp, Mk) and arb_cholesky_pd(Gm, Mk):
            return lam
    # Fallback: Frobenius norm (always >= spectral norm)
    return sum((G[i][j] * G[i][j] for i in range(Mk) for j in range(Mk)), arb(0)).sqrt()

def max_abs_cos_float(u0, du):
    """Guaranteed upper bound on max_{|v-u0|<=du} |cos(v)| in float (used only in Pass 1)."""
    if du >= math.pi / 2:
        return 1.0
    # Check if u0-du..u0+du contains a multiple of pi
    k_lo = math.ceil((u0 - du) / math.pi)
    k_hi = math.floor((u0 + du) / math.pi)
    if k_lo <= k_hi:
        return 1.0
    return min(1.0, max(abs(math.cos(u0 - du)), abs(math.cos(u0 + du))) + 1e-12)

def _abs_upper_arb(x):
    """Guaranteed arb >= sup |x| for an arb ball x."""
    lo = abs(x.lower())
    hi = abs(x.upper())
    return arb(hi if hi >= lo else lo)

def verify_sos_cert_v3(cert, dps=60, find_tight=True, max_depth=7, leaf_cap=12000,
                       cands=(0.002, 0.003, 0.005, 0.008, 0.012, 0.018, 0.028, 0.045, 0.075, 0.12)):
    ctx.dps = dps
    q_ch = cert.get("q_channel", "00")
    t_a = parse_arb(cert["model"]["t"])
    tp_a = parse_arb(cert["model"]["tp"])
    U_a = parse_arb(cert["model"]["U"])
    mu_a = parse_arb(cert["mu"])
    h_a = parse_arb(cert["h_pair"])

    def decode_op(lst):
        p = {}
        for coeff_s, mons in lst:
            t = tuple(tuple(m) for m in mons)
            p[t] = p.get(t, arb(0)) + parse_arb(coeff_s)
        return p

    total_norm_pen = arb(0)
    lhs = {}
    sym_add_scaled_arb(lhs, build_h0_arb(t_a, tp_a, U_a, mu_a, h_a, q_ch), arb(1), q_ch)

    # 1. Local PSD blocks
    for blk in cert.get("local_blocks", []):
        ops = [decode_op(o) for o in blk["ops"]]
        anticom = bool(blk.get("anticom", False))
        n = len(ops)
        M_f = np.array([[float(x) for x in row] for row in blk["M"]], float)
        M_f = 0.5 * (M_f + M_f.T)
        ev0 = float(np.linalg.eigvalsh(M_f)[0])
        eps_b = max(0.0, -ev0 + 1e-8)
        eps_b_a = arb(eps_b)
        M_raw = [[parse_arb(blk["M"][i][j]) for j in range(n)] for i in range(n)]
        M_a = [[arb(0)] * n for _ in range(n)]
        for i in range(n):
            M_a[i][i] = M_raw[i][i] + eps_b_a
            for j in range(i + 1, n):
                avg = (M_raw[i][j] + M_raw[j][i]) / arb(2)
                M_raw[i][j] = M_raw[j][i] = avg
                M_a[i][j] = M_a[j][i] = avg
        assert arb_cholesky_pd(M_a, n), f"Local block {blk['name']} NOT PD after shift {eps_b}!"
        n1_sum = sum((sum((abs(c) for c in o.values()), arb(0)) ** 2 for o in ops), arb(0))
        total_norm_pen += (arb(2) if anticom else arb(1)) * eps_b_a * n1_sum
        adjs = [{adj_m(t): c for t, c in o.items()} for o in ops]
        for i in range(n):
            for j in range(i, n):
                mij = M_raw[i][j]
                if mij == 0:
                    continue
                prod = mul_poly_arb(adjs[i], ops[j])
                if anticom:
                    for t, v in mul_poly_arb(ops[j], adjs[i]).items():
                        prod[t] = prod.get(t, arb(0)) + v
                    for t, v in prod.items():
                        if len(t) > 4 and v != 0:
                            raise AssertionError(f"Anticom leaked deg {len(t)}!")
                fac = -(mij if i == j else mij * arb(2))
                sym_add_scaled_arb(lhs, prod, fac, q_ch)

    # 2. Continuous-BZ k-space block (2nd-order 4-corner Taylor quadtree with spectral norm + cos bound)
    kb = cert.get("kspace_block")
    min_ev_bz = None
    eps_k_used = 0.0
    cells_checked = 0
    leaves_out = None
    if kb is not None:
        T_k = [decode_op(o) for o in kb["templates"]]
        R_plus = [tuple(r) for r in kb["R_plus"]]
        Mk = len(T_k)
        G0 = [[parse_arb(x) for x in row] for row in kb["G0"]]
        Gr = [[[parse_arb(x) for x in row] for row in G] for G in kb["Gr"]]
        def sym_mat(M):
            return [[(M[i][j] + M[j][i]) / arb(2) for j in range(Mk)] for i in range(Mk)]
        G0 = sym_mat(G0)
        Gr = [sym_mat(G) for G in Gr]
        lam_r = [certified_spec_norm_arb(G, Mk) for G in Gr]
        w_r_a = [((abs(rx) + abs(ry)) ** 2) * lam for (rx, ry), lam in zip(R_plus, lam_r)]
        l1_r_f = [abs(rx) + abs(ry) for (rx, ry) in R_plus]
        w_r_f = [float(w.upper()) for w in w_r_a]

        G0_f = np.array([[float(G0[i][j].mid()) for j in range(Mk)] for i in range(Mk)])
        Gr_f = [np.array([[float(G[i][j].mid()) for j in range(Mk)] for i in range(Mk)]) for G in Gr]
        N_0 = int(kb.get("N_0_hint", 16))

        ev_min = 1e100
        for ix in range(64):
            kx = math.pi * (ix + 0.5) / 64
            for iy in range(-64, 64):
                ky = math.pi * (iy + 0.5) / 64
                Gk = G0_f.copy()
                for (rx, ry), Gf in zip(R_plus, Gr_f):
                    Gk += (2.0 * math.cos(kx * rx + ky * ry)) * Gf
                e0 = float(np.linalg.eigvalsh(Gk)[0])
                if e0 < ev_min:
                    ev_min = e0
        min_ev_bz = ev_min

        # Optional precomputed hint (still 100% independently verified in Pass 2!)
        if (not find_tight) and ("quadtree_leaves" in kb) and ("eps_k_hint" in kb):
            leaves = [tuple(x) for x in kb["quadtree_leaves"]]
            eps_k = float(kb["eps_k_hint"])
            N_0 = int(kb.get("N_0_hint", 16))
            max_d_actual = max(d for (_, _, d) in leaves)
        else:
            leaves = None
            eps_k = None
            for cand in cands:
                if ev_min + cand <= 0:
                    continue
                tmp = []
                aborted = False
                stack = [(ix, iy, 0) for ix in range(N_0) for iy in range(-N_0, N_0)]
                while stack:
                    if len(tmp) + len(stack) > leaf_cap:
                        aborted = True
                        break
                    ix_s, iy_s, d = stack.pop()
                    n_d = N_0 << d
                    h_d = math.pi / n_d
                    hx_d = 0.5 * h_d
                    kx_f = (ix_s + 0.5) * h_d
                    ky_f = (iy_s + 0.5) * h_d
                    hx2 = hx_d * hx_d
                    Gk = G0_f.copy()
                    Gx = np.zeros((Mk, Mk))
                    Gy = np.zeros((Mk, Mk))
                    r2_d = 0.0
                    for (rx, ry), Gf, l1r, wr in zip(R_plus, Gr_f, l1_r_f, w_r_f):
                        u = kx_f * rx + ky_f * ry
                        Gk += (2.0 * math.cos(u)) * Gf
                        su = -2.0 * math.sin(u)
                        Gx += (su * rx) * Gf
                        Gy += (su * ry) * Gf
                        r2_d += max_abs_cos_float(u, hx_d * l1r) * wr
                    r2_d *= hx2
                    ok_c = True
                    for sx in (-1.0, 1.0):
                        for sy_s in (-1.0, 1.0):
                            M_c = Gk + (sx * hx_d) * Gx + (sy_s * hx_d) * Gy
                            if float(np.linalg.eigvalsh(M_c)[0]) + cand - r2_d <= 2e-5:
                                ok_c = False
                                break
                        if not ok_c:
                            break
                    if ok_c:
                        tmp.append((ix_s, iy_s, d))
                    elif d < max_depth:
                        for a_i in (0, 1):
                            for b_i in (0, 1):
                                stack.append((2 * ix_s + a_i, 2 * iy_s + b_i, d + 1))
                    else:
                        aborted = True
                        break
                if not aborted:
                    leaves = tmp
                    eps_k = cand
                    break
            assert leaves is not None, "Could not find 2nd-order BZ quadtree cover!"
            max_d_actual = max(d for (_, _, d) in leaves)

        # Exact integer disjoint-tile coverage check on [0, pi] x [-pi, pi]
        area = 0
        tree = {}
        for (ix_s, iy_s, d) in leaves:
            assert 0 <= d <= max_d_actual, f"Invalid depth {d}"
            n_d = N_0 << d
            assert 0 <= ix_s < n_d and -n_d <= iy_s < n_d, f"Out-of-BZ tile {(ix_s, iy_s, d)}"
            scale = 1 << (max_d_actual - d)
            area += scale * scale
            iy_sh = iy_s + n_d
            root = (ix_s >> d, iy_sh >> d)
            if d == 0:
                assert root not in tree, "Duplicate root tile!"
                tree[root] = True
                continue
            assert tree.get(root) is not True, "Overlapping tile (root already leaf)!"
            node = tree.setdefault(root, {})
            for lev in range(d - 1, 0, -1):
                bit = ((ix_s >> lev) & 1, (iy_sh >> lev) & 1)
                assert node.get(bit) is not True, "Overlapping tile (ancestor is leaf)!"
                node = node.setdefault(bit, {})
            leaf_bit = (ix_s & 1, iy_sh & 1)
            assert leaf_bit not in node, "Duplicate/overlapping leaf tile!"
            node[leaf_bit] = True
        assert area == 2 * N_0 * N_0 * (1 << (2 * max_d_actual)), f"Quadtree area mismatch {area}!"

        # Pass 2: 100% rigorous 60-dps flint.arb 4-corner Cholesky on EVERY leaf!
        eps_k_a = arb(eps_k)
        eps_k_used = eps_k
        l1_r_a = [arb(x) for x in l1_r_f]
        for (ix_s, iy_s, d) in leaves:
            n_d = N_0 << d
            h_d = arb.pi() / n_d
            hx_d = h_d / arb(2)
            hx2 = hx_d * hx_d
            kx_a = (arb(ix_s) + arb("0.5")) * h_d
            ky_a = (arb(iy_s) + arb("0.5")) * h_d
            Gk = [[G0[i][j] for j in range(Mk)] for i in range(Mk)]
            Gx = [[arb(0)] * Mk for _ in range(Mk)]
            Gy = [[arb(0)] * Mk for _ in range(Mk)]
            r2_sum = arb(0)
            for (rx, ry), G, l1ra, wra in zip(R_plus, Gr, l1_r_a, w_r_a):
                u = kx_a * rx + ky_a * ry
                ck = arb(2) * u.cos()
                sk = arb(-2) * u.sin()
                srx = sk * rx
                sry = sk * ry
                for i in range(Mk):
                    for j in range(Mk):
                        gij = G[i][j]
                        Gk[i][j] += ck * gij
                        Gx[i][j] += srx * gij
                        Gy[i][j] += sry * gij
                du = hx_d * l1ra
                iv = (u - du).union(u + du)
                c_abs = _abs_upper_arb(iv.cos())
                r2_sum += c_abs * wra
            shift = eps_k_a - hx2 * r2_sum
            for i in range(Mk):
                Gk[i][i] += shift
            for sx in (-1, 1):
                for sy_s in (-1, 1):
                    dhx = hx_d * sx
                    dhy = hx_d * sy_s
                    Mc = [[Gk[i][j] + dhx * Gx[i][j] + dhy * Gy[i][j] for j in range(Mk)] for i in range(Mk)]
                    assert arb_cholesky_pd(Mc, Mk), f"Arb v3 BZ check failed at ({ix_s},{iy_s},d={d})!"
        cells_checked = len(leaves)
        leaves_out = leaves
        n1_sum = sum((sum((abs(c) for c in o.values()), arb(0)) ** 2 for o in T_k), arb(0))
        total_norm_pen += eps_k_a * n1_sum
        T_adj = [{adj_m(t): c for t, c in o.items()} for o in T_k]
        for ri, (rx, ry) in enumerate([(0, 0)] + R_plus):
            Gm = G0 if ri == 0 else Gr[ri - 1]
            for a in range(Mk):
                for b in range(a, Mk):
                    gab = Gm[a][b]
                    if gab == 0:
                        continue
                    if rx == 0 and ry == 0:
                        prod = mul_poly_arb(T_adj[a], T_k[b])
                        fac = -(gab if a == b else gab * arb(2))
                    else:
                        Tb = {shift_m(t, rx, ry): c for t, c in T_k[b].items()}
                        Ta = {shift_m(t, rx, ry): c for t, c in T_k[a].items()}
                        prod = mul_poly_arb(T_adj[a], Tb)
                        if a != b:
                            for t, v in mul_poly_arb(T_adj[b], Ta).items():
                                prod[t] = prod.get(t, arb(0)) + v
                        fac = -(gab * arb(2))
                    sym_add_scaled_arb(lhs, prod, fac, q_ch)

    # 3. Stationarity commutators [H - mu N - h X_L, B_j] (exact on ground states of K = H - mu N - h X_L)
    sy = arb(-1) if q_ch == "0pi_site" else arb(1)
    c0_x = (-h_a / (arb(2) * arb(2).sqrt())) if h_a != 0 else arb(0)
    x_dirs = [(1, 0, 1), (-1, 0, 1), (0, 1, -1), (0, -1, -1)] if q_ch == "00" else [(1, 0, 1), (-1, 0, 1)]
    for b_ser, al_s in zip(cert.get("comm_ops", []), cert.get("alphas", [])):
        al = parse_arb(al_s)
        if al == 0:
            continue
        B = decode_op(b_ser)
        supp = set((x, y) for t in B for (_, x, y, _) in t)
        h_terms = []
        added = set()
        added_x = set()
        for (x, y) in supp:
            h_terms.append((U_a, canon_monomial_exact(((1,x,y,0),(0,x,y,0),(1,x,y,1),(0,x,y,1)))))
            for s in (0, 1):
                h_terms.append((-mu_a, canon_monomial_exact(((1,x,y,s),(0,x,y,s)))))
            for (dx, dy, au, ad) in [(1,0,-t_a,-t_a),(-1,0,-t_a,-t_a),(0,1,-t_a,-t_a*sy),(0,-1,-t_a,-t_a*sy),
                                     (1,1,-tp_a,-tp_a*sy),(1,-1,-tp_a,-tp_a*sy),(-1,1,-tp_a,-tp_a*sy),(-1,-1,-tp_a,-tp_a*sy)]:
                x2, y2 = x + dx, y + dy
                bk = tuple(sorted([(x,y),(x2,y2)]))
                if bk in added:
                    continue
                added.add(bk)
                for s, amp in ((0, au), (1, ad)):
                    h_terms.append((amp, canon_monomial_exact(((1,x,y,s),(0,x2,y2,s)))))
                    h_terms.append((amp, canon_monomial_exact(((1,x2,y2,s),(0,x,y,s)))))
            if h_a != 0:
                for (dx, dy, eta) in x_dirs:
                    x2, y2 = x + dx, y + dy
                    bk_x = tuple(sorted([(x,y),(x2,y2)]))
                    if bk_x in added_x:
                        continue
                    added_x.add(bk_x)
                    amp_x = c0_x * eta
                    for op, sgn in [(((0,x,y,0),(0,x2,y2,1)), 1), (((0,x,y,1),(0,x2,y2,0)), -1),
                                    (((1,x2,y2,1),(1,x,y,0)), 1), (((1,x2,y2,0),(1,x,y,1)), -1)]:
                        h_terms.append((amp_x * sgn, canon_monomial_exact(op)))
        comm = {}
        for amp, ht in h_terms:
            ht_a = {t: amp * v for t, v in ht.items()}
            for t, v in mul_poly_arb(ht_a, B).items():
                comm[t] = comm.get(t, arb(0)) + v
            for t, v in mul_poly_arb(B, ht_a).items():
                comm[t] = comm.get(t, arb(0)) - v
        sym_add_scaled_arb(lhs, comm, -al, q_ch)

    c_raw = lhs.pop((), arb(0))
    eps_id = sum((abs(v) for v in lhs.values()), arb(0))
    c_cert = arb(c_raw.lower()) - arb(eps_id.upper()) - arb(total_norm_pen.upper())
    c_claimed = parse_arb(cert["c_claimed"])
    return {
        "ok": bool(c_cert >= c_claimed),
        "c_raw": float(c_raw.mid()),
        "eps_id": float(eps_id.upper()),
        "eps_norm_pen": float(total_norm_pen.upper()),
        "eps_k": eps_k_used,
        "bz_leaves": cells_checked,
        "min_ev_bz": min_ev_bz,
        "c_cert_lo": float(c_cert.lower()),
        "c_claimed": float(c_claimed.mid()),
        "leaves": leaves_out,
    }

if __name__ == "__main__":
    assert verify_exact_pipi_identity()
    for fn in sys.argv[1:]:
        if not os.path.exists(fn):
            continue
        t0 = time.time()
        cert = json.load(open(fn))
        res = verify_sos_cert_v3(cert, dps=60)
        summary = {k: v for k, v in res.items() if k != "leaves"}
        print(fn, summary, f"dt={time.time()-t0:.1f}s", flush=True)
