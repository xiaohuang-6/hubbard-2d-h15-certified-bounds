"""Fast 100% rigorous 60-dps flint.arb verifier for H15 primal SOS certificates!

Speedup: caches exact integer canonicalization & integer-scaled orbit averaging ONCE,
then accumulates in 60-dps flint.arb! Also supports anticommutator blocks (`anticom: true`)
for T1 / T2' 3-body certificates (strictly asserting max canonical degree <= 4!).

Certificate JSON schema matches h15_sos_mega.py output.
"""
import json, math
from fractions import Fraction
import numpy as np
from flint import arb, ctx

from certify_kspace_arb import arb_cholesky_pd

_CANON_CACHE = {}
_SYM_CACHE = {}

def canon_monomial_exact(ops):
    ops = tuple(ops)
    res = _CANON_CACHE.get(ops)
    if res is not None:
        return res
    out = {}
    stack = [(ops, 1)]
    while stack:
        seq, c = stack.pop()
        if c == 0: continue
        arr = list(seq)
        done = True
        for i in range(len(arr) - 1):
            a, b = arr[i], arr[i + 1]
            if a == b:
                done = False; c = 0; break
            ka = (-a[0], a[1], a[2], a[3])
            kb = (-b[0], b[1], b[2], b[3])
            if ka > kb:
                done = False
                if a[0] == 0 and b[0] == 1 and a[1:] == b[1:]:
                    stack.append((tuple(arr[:i] + arr[i + 2:]), c))
                    arr[i], arr[i + 1] = b, a
                    stack.append((tuple(arr), -c))
                else:
                    arr[i], arr[i + 1] = b, a
                    stack.append((tuple(arr), -c))
                break
        if done and c != 0:
            t = tuple(arr)
            out[t] = out.get(t, 0) + c
            if out[t] == 0: del out[t]
    _CANON_CACHE[ops] = out
    return out

def shift_m(t, dx, dy):
    return tuple((d, x + dx, y + dy, s) for (d, x, y, s) in t)

def adj_m(t):
    return tuple((1 - d, x, y, s) for (d, x, y, s) in reversed(t))

def min_shift(t):
    if not t: return ()
    pts = sorted(set((m[1], m[2]) for m in t))
    mx, my = pts[0]
    return shift_m(t, -mx, -my)

_D4S = [
    (lambda x, y: ( x,  y), 0), (lambda x, y: (-x,  y), 0),
    (lambda x, y: ( x, -y), 0), (lambda x, y: (-x, -y), 0),
    (lambda x, y: ( y,  x), 1), (lambda x, y: (-y,  x), 1),
    (lambda x, y: ( y, -x), 1), (lambda x, y: (-y, -x), 1),
]
_D2 = [
    lambda x, y: ( x,  y), lambda x, y: (-x,  y),
    lambda x, y: ( x, -y), lambda x, y: (-x, -y),
]

def sym_orbit_int(t, q_channel="00"):
    """Exact dict {canon_key: int_numerator} divided by |G| (32 for '00', 8 for '0pi_site')."""
    ck = (t, q_channel)
    res = _SYM_CACHE.get(ck)
    if res is not None:
        return res
    out = {}
    if len(t) % 2 == 1:
        _SYM_CACHE[ck] = out
        return out
    if q_channel == "00":
        for base_t in (t, adj_m(t)):
            for fn, swap in _D4S:
                for srot in (0, 1):
                    raw = []; na = nc = 0; ph_s = 1
                    for (d, x, y, s) in base_t:
                        nx, ny = fn(x, y)
                        if srot:
                            if s == 1: ph_s = -ph_s
                            ns = 1 - s
                        else:
                            ns = s
                        raw.append((d, nx, ny, ns))
                        if d == 0: na += 1
                        else: nc += 1
                    ph_d = (-1 if ((na - nc) // 2) % 2 else 1) if swap else 1
                    rt, rc = next(iter(canon_monomial_exact(raw).items()))
                    kt = min_shift(rt)
                    out[kt] = out.get(kt, 0) + rc * ph_d * ph_s
    elif q_channel == "0pi_site":
        for base_t in (t, adj_m(t)):
            for fn in _D2:
                raw = [(d, fn(x, y)[0], fn(x, y)[1], s) for (d, x, y, s) in base_t]
                rt, rc = next(iter(canon_monomial_exact(raw).items()))
                kt = min_shift(rt)
                out[kt] = out.get(kt, 0) + rc
    else:
        raise ValueError(f"Unknown q_channel {q_channel}")
    out = {k: v for k, v in out.items() if v != 0}
    _SYM_CACHE[ck] = out
    return out

def sym_add_scaled_arb(lhs, poly_arb, scale_arb, q_channel="00"):
    g_sz = arb(32 if q_channel == "00" else 8)
    fac = scale_arb / g_sz
    for t, c in poly_arb.items():
        if c == 0: continue
        orb = sym_orbit_int(t, q_channel)
        if not orb: continue
        cf = c * fac
        for k, num in orb.items():
            lhs[k] = lhs.get(k, arb(0)) + cf * num

def mul_poly_arb(p1, p2, check_max_deg=None):
    out = {}
    for t1, c1 in p1.items():
        if c1 == 0: continue
        for t2, c2 in p2.items():
            if c2 == 0: continue
            prod = c1 * c2
            for t, ci in canon_monomial_exact(t1 + t2).items():
                out[t] = out.get(t, arb(0)) + prod * ci
    if check_max_deg is not None:
        for t, c in out.items():
            if len(t) > check_max_deg and c != 0:
                raise AssertionError(f"Degree {len(t)} > {check_max_deg} leaked!")
    return out

def parse_arb(s):
    s = str(s).strip()
    if "/" in s:
        a, b = s.split("/")
        return arb(int(a)) / arb(int(b))
    return arb(s)

def build_h0_arb(t_a, tp_a, U_a, mu_a, h_a, q_channel="00"):
    p = {}
    sy = arb(-1) if q_channel == "0pi_site" else arb(1)
    def add_hop(dx, dy, au, ad):
        for s, amp in ((0, au), (1, ad)):
            for op in [((1,0,0,s),(0,dx,dy,s)), ((1,dx,dy,s),(0,0,0,s))]:
                for k, v in canon_monomial_exact(op).items():
                    p[k] = p.get(k, arb(0)) + amp * v
    add_hop(1, 0, -t_a, -t_a)
    add_hop(0, 1, -t_a, -t_a * sy)
    add_hop(1, 1, -tp_a, -tp_a * sy)
    add_hop(1, -1, -tp_a, -tp_a * sy)
    for k, v in canon_monomial_exact(((1,0,0,0),(0,0,0,0),(1,0,0,1),(0,0,0,1))).items():
        p[k] = p.get(k, arb(0)) + U_a * v
    for s in (0, 1):
        for k, v in canon_monomial_exact(((1,0,0,s),(0,0,0,s))).items():
            p[k] = p.get(k, arb(0)) - mu_a * v
    if h_a != 0:
        c0 = -h_a / (arb(2) * arb(2).sqrt())
        dirs = [(1, 0, 1), (0, 1, -1)] if q_channel == "00" else [(1, 0, 1)]
        for (dx, dy, eta) in dirs:
            for op, sgn in [(((0,0,0,0),(0,dx,dy,1)), 1), (((0,0,0,1),(0,dx,dy,0)), -1),
                            (((1,dx,dy,1),(1,0,0,0)), 1), (((1,dx,dy,0),(1,0,0,1)), -1)]:
                for k, v in canon_monomial_exact(op).items():
                    p[k] = p.get(k, arb(0)) + c0 * (eta * sgn) * v
    return p

def verify_exact_pipi_identity():
    """Verify symbolically in exact integer arithmetic that sum_x (-1)^{x_x+x_y} Delta_x == 0!"""
    # Coefficient of bond singlet s_{x, x+e} (e in {+x, +y}) in sum_y (-1)^{y_x+y_y} Delta_y:
    # Bond (x, x+x) receives from y=x with eta=+1 and y=x+x with eta=+1:
    #   (-1)^{x_x+x_y}*(+1) + (-1)^{x_x+1+x_y}*(+1) = 0!
    # Bond (x, x+y) receives from y=x with eta=-1 and y=x+y with eta=-1:
    #   (-1)^{x_x+x_y}*(-1) + (-1)^{x_x+x_y+1}*(-1) = 0!
    # Check explicitly on a 4x4 periodic torus using canon_monomial_exact!
    L = 4
    tot = {}
    for x in range(L):
        for y in range(L):
            ph = (-1) ** (x + y)
            for (dx, dy, eta) in [(1,0,1),(-1,0,1),(0,1,-1),(0,-1,-1)]:
                x2, y2 = (x + dx) % L, (y + dy) % L
                for op, sgn in [(((0,x,y,0),(0,x2,y2,1)), 1), (((0,x,y,1),(0,x2,y2,0)), -1)]:
                    for k, v in canon_monomial_exact(op).items():
                        tot[k] = tot.get(k, 0) + ph * eta * sgn * v
    assert all(v == 0 for v in tot.values()), f"pi-pi identity failed: {tot}"
    return True

def verify_sos_cert(cert, dps=60):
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
        eps_b = max(0.0, -ev0 + 1e-9)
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
                if mij == 0: continue
                prod = mul_poly_arb(adjs[i], ops[j])
                if anticom:
                    for t, v in mul_poly_arb(ops[j], adjs[i]).items():
                        prod[t] = prod.get(t, arb(0)) + v
                    for t, v in prod.items():
                        if len(t) > 4 and v != 0:
                            raise AssertionError(f"Anticom block {blk['name']} leaked degree {len(t)} > 4!")
                fac = -(mij if i == j else mij * arb(2))
                sym_add_scaled_arb(lhs, prod, fac, q_ch)

    # 2. Continuous-BZ k-space block
    kb = cert.get("kspace_block")
    min_ev_bz = None
    lip_hi = 0.0
    if kb is not None:
        T_k = [decode_op(o) for o in kb["templates"]]
        R_plus = [tuple(r) for r in kb["R_plus"]]
        Mk = len(T_k)
        N_b = int(kb.get("N_b", 48))
        G0 = [[parse_arb(x) for x in row] for row in kb["G0"]]
        Gr = [[[parse_arb(x) for x in row] for row in G] for G in kb["Gr"]]
        def sym_mat(M):
            return [[(M[i][j] + M[j][i]) / arb(2) for j in range(Mk)] for i in range(Mk)]
        G0 = sym_mat(G0); Gr = [sym_mat(G) for G in Gr]
        hk = arb.pi() / N_b
        lip = arb(0)
        for (rx, ry), G in zip(R_plus, Gr):
            fn2 = sum((G[i][j] * G[i][j] for i in range(Mk) for j in range(Mk)), arb(0))
            lip += (abs(rx) + abs(ry)) * fn2.sqrt()
        lip *= hk
        lip_hi = float(lip.upper())
        G0_f = np.array([[float(G0[i][j].mid()) for j in range(Mk)] for i in range(Mk)])
        Gr_f = [np.array([[float(G[i][j].mid()) for j in range(Mk)] for i in range(Mk)]) for G in Gr]
        min_ev = 1e100
        for ix in range(N_b):
            kx = math.pi * (ix + 0.5) / N_b
            for iy in range(-N_b, N_b):
                ky = math.pi * (iy + 0.5) / N_b
                Gk = G0_f.copy()
                for (rx, ry), Gf in zip(R_plus, Gr_f):
                    Gk += (2.0 * math.cos(kx * rx + ky * ry)) * Gf
                e0 = float(np.linalg.eigvalsh(Gk)[0])
                if e0 < min_ev: min_ev = e0
        min_ev_bz = min_ev
        eps_k = max(0.0, -min_ev + lip_hi + 1e-7)
        eps_k_a = arb(eps_k)
        shift = eps_k_a - lip
        for ix in range(N_b):
            kx = (arb(ix) + arb("0.5")) * hk
            for iy in range(-N_b, N_b):
                ky = (arb(iy) + arb("0.5")) * hk
                Gk = [[G0[i][j] + (shift if i == j else arb(0)) for j in range(Mk)] for i in range(Mk)]
                for (rx, ry), G in zip(R_plus, Gr):
                    ck = arb(2) * (kx * rx + ky * ry).cos()
                    for i in range(Mk):
                        for j in range(Mk):
                            Gk[i][j] += ck * G[i][j]
                assert arb_cholesky_pd(Gk, Mk), f"BZ check failed at ({ix},{iy})!"
        n1_sum = sum((sum((abs(c) for c in o.values()), arb(0)) ** 2 for o in T_k), arb(0))
        total_norm_pen += eps_k_a * n1_sum
        T_adj = [{adj_m(t): c for t, c in o.items()} for o in T_k]
        for ri, (rx, ry) in enumerate([(0, 0)] + R_plus):
            Gm = G0 if ri == 0 else Gr[ri - 1]
            for a in range(Mk):
                for b in range(a, Mk):
                    gab = Gm[a][b]
                    if gab == 0: continue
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

    # 3. Stationarity commutators [H - mu N - h X_L, B_j]
    sy = arb(-1) if q_ch == "0pi_site" else arb(1)
    c0_x = (-h_a / (arb(2) * arb(2).sqrt())) if h_a != 0 else arb(0)
    x_dirs = [(1, 0, 1), (-1, 0, 1), (0, 1, -1), (0, -1, -1)] if q_ch == "00" else [(1, 0, 1), (-1, 0, 1)]
    for b_ser, al_s in zip(cert.get("comm_ops", []), cert.get("alphas", [])):
        al = parse_arb(al_s)
        if al == 0: continue
        B = decode_op(b_ser)
        supp = set((x, y) for t in B for (_, x, y, _) in t)
        h_terms = []; added = set(); added_x = set()
        for (x, y) in supp:
            h_terms.append((U_a, canon_monomial_exact(((1,x,y,0),(0,x,y,0),(1,x,y,1),(0,x,y,1)))))
            for s in (0, 1):
                h_terms.append((-mu_a, canon_monomial_exact(((1,x,y,s),(0,x,y,s)))))
            for (dx, dy, au, ad) in [(1,0,-t_a,-t_a),(-1,0,-t_a,-t_a),(0,1,-t_a,-t_a*sy),(0,-1,-t_a,-t_a*sy),
                                     (1,1,-tp_a,-tp_a*sy),(1,-1,-tp_a,-tp_a*sy),(-1,1,-tp_a,-tp_a*sy),(-1,-1,-tp_a,-tp_a*sy)]:
                x2, y2 = x + dx, y + dy
                bk = tuple(sorted([(x,y),(x2,y2)]))
                if bk in added: continue
                added.add(bk)
                for s, amp in ((0, au), (1, ad)):
                    h_terms.append((amp, canon_monomial_exact(((1,x,y,s),(0,x2,y2,s)))))
                    h_terms.append((amp, canon_monomial_exact(((1,x2,y2,s),(0,x,y,s)))))
            if h_a != 0:
                for (dx, dy, eta) in x_dirs:
                    x2, y2 = x + dx, y + dy
                    bk_x = tuple(sorted([(x,y),(x2,y2)]))
                    if bk_x in added_x: continue
                    added_x.add(bk_x)
                    amp_x = c0_x * eta
                    for op, sgn in [(((0,x,y,0),(0,x2,y2,1)), 1), (((0,x,y,1),(0,x2,y2,0)), -1),
                                    (((1,x2,y2,1),(1,x,y,0)), 1), (((1,x2,y2,0),(1,x,y,1)), -1)]:
                        h_terms.append((amp_x * sgn, canon_monomial_exact(op)))
        comm = {}
        for amp, ht in h_terms:
            ht_a = {t: amp * v for t, v in ht.items()}
            for t, v in mul_poly_arb(ht_a, B).items(): comm[t] = comm.get(t, arb(0)) + v
            for t, v in mul_poly_arb(B, ht_a).items(): comm[t] = comm.get(t, arb(0)) - v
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
        "lip_hi": lip_hi,
        "min_ev_bz": min_ev_bz,
        "c_cert_lo": float(c_cert.lower()),
        "c_claimed": float(c_claimed.mid()),
    }

if __name__ == "__main__":
    import sys
    assert verify_exact_pipi_identity()
    print("PIPI_IDENTITY_EXACT_ZERO: OK")
    if len(sys.argv) >= 2:
        cert = json.load(open(sys.argv[1]))
        res = verify_sos_cert(cert)
        print(json.dumps(res, indent=2))
        assert res["ok"], "CERT FAILED!"
