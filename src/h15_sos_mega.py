"""Supercharged Primal SOS SDP generator + direct JSON exporter for H15 (t=1, t'=-0.2, U=8)!

Builds 100% sound infinite-lattice Z^2 primal SOS certificates:
  h_0 - mu n_0 - h D_q - sum_b <M_b, O_b^+ O_b> - sum_a <A_a, {W_a^+, W_a}>
    - sum_r <G_r, T^+ T_r> - sum_j alpha_j [H - mu N, B_j] = c + residual
Supports:
  - q_channel = '00' (D4 d-wave * i*sigma_y * adj) AND '0pi_site' (D2 * adj, gauge-transformed!)
  - Local PSD blocks: 2x2 ('even4', 'odd4') and 2x2+cross ('even4','odd4','even5','odd5')
  - Optional anticommutator 3-body blocks: T1, T2' on 2x2 (ZERO 6-body leakage!)
  - High-range continuous-BZ k-space block G(k) = G_0 + 2 sum_{r in R+} cos(k.r) G_r >= 0
    with r_cc = 6..8, r_cd = 2..3 (G_r[d,d] = 0 for r != 0!)
  - Rich set of 40-70 anti-Hermitian 1-body and 2-body stationarity commutators [H - mu N, B_j]!
  - Exports exact JSON certificate compatible with certify_sos_full.py (60-dps flint.arb)!
"""
import json, math, os, sys, time
if os.environ.get("SDP_PKGS"):
    sys.path.insert(0, os.environ["SDP_PKGS"])
import numpy as np
import scipy.sparse as sp
import scs

from probe_sos_h15 import canon_insert, shift_term, adj_term, mul_poly, add_poly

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

def min_shift(t):
    if not t: return ()
    pts = sorted(set((m[1], m[2]) for m in t))
    mx, my = pts[0]
    return shift_term(t, -mx, -my)

def sym_q(poly, q_channel="00"):
    out = {}
    if q_channel == "00":
        inv_g = 1.0 / 32.0
        for t, c in poly.items():
            if abs(c) < 1e-15 or len(t) % 2 == 1: continue
            for base_t in (t, adj_term(t)):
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
                        rt, rc = next(iter(canon_insert(tuple(raw)).items()))
                        kt = min_shift(rt)
                        out[kt] = out.get(kt, 0.0) + c * rc * ph_d * ph_s * inv_g
    else:
        # 0pi_site: gauge c~_{x,d} = (-1)^y c_{x,d} -> D2 * adj (8 elements)
        inv_g = 1.0 / 8.0
        for t, c in poly.items():
            if abs(c) < 1e-15 or len(t) % 2 == 1: continue
            for base_t in (t, adj_term(t)):
                for fn in _D2:
                    raw = [(d, fn(x, y)[0], fn(x, y)[1], s) for (d, x, y, s) in base_t]
                    rt, rc = next(iter(canon_insert(tuple(raw)).items()))
                    kt = min_shift(rt)
                    out[kt] = out.get(kt, 0.0) + c * rc * inv_g
    return {k: v for k, v in out.items() if abs(v) > 1e-13}

def build_h0(t=1.0, tp=-0.2, U=8.0, mu=1.5, h_pair=0.0, q_channel="00"):
    p = {}
    sy = -1.0 if q_channel == "0pi_site" else 1.0
    def add_hop(dx, dy, au, ad):
        for s, amp in ((0, au), (1, ad)):
            for op in [((1,0,0,s),(0,dx,dy,s)), ((1,dx,dy,s),(0,0,0,s))]:
                for k, v in canon_insert(op).items():
                    p[k] = p.get(k, 0.0) + amp * v
    add_hop(1, 0, -t, -t)
    add_hop(0, 1, -t, -t * sy)
    add_hop(1, 1, -tp, -tp * sy)
    add_hop(1, -1, -tp, -tp * sy)
    for k, v in canon_insert(((1,0,0,0),(0,0,0,0),(1,0,0,1),(0,0,0,1))).items():
        p[k] = p.get(k, 0.0) + U * v
    for s in (0, 1):
        for k, v in canon_insert(((1,0,0,s),(0,0,0,s))).items():
            p[k] = p.get(k, 0.0) - mu * v
    if abs(h_pair) > 0:
        c0 = -h_pair / (2.0 * math.sqrt(2.0))
        dirs = [(1, 0, 1.0), (0, 1, -1.0)] if q_channel == "00" else [(1, 0, 1.0)]
        for (dx, dy, eta) in dirs:
            for op, sgn in [(((0,0,0,0),(0,dx,dy,1)), 1.0), (((0,0,0,1),(0,dx,dy,0)), -1.0),
                            (((1,dx,dy,1),(1,0,0,0)), 1.0), (((1,dx,dy,0),(1,0,0,1)), -1.0)]:
                for k, v in canon_insert(op).items():
                    p[k] = p.get(k, 0.0) + c0 * eta * sgn * v
    return p

def dedup(lst):
    seen = set(); out = []
    for p in lst:
        if not p: continue
        k = tuple(sorted(p.items()))
        if k not in seen: seen.add(k); out.append(p)
    return out

def make_even(sl, max_d2=8):
    ops = [{(): 1.0}]
    for (x, y) in sl:
        ops.append({((1,x,y,0),(0,x,y,0)): 1.0})
        ops.append({((1,x,y,1),(0,x,y,1)): 1.0})
        ops.append({((0,x,y,0),(0,x,y,1)): 1.0})
        ops.append({((1,x,y,1),(1,x,y,0)): 1.0})
    for i, (x1, y1) in enumerate(sl):
        for j, (x2, y2) in enumerate(sl):
            if i == j or (x1-x2)**2 + (y1-y2)**2 > max_d2: continue
            ops.append(canon_insert(((1,x1,y1,0),(0,x2,y2,0))))
            ops.append(canon_insert(((1,x1,y1,1),(0,x2,y2,1))))
            if i < j:
                ops.append(canon_insert(((0,x1,y1,0),(0,x2,y2,1))))
                ops.append(canon_insert(((0,x1,y1,1),(0,x2,y2,0))))
                ops.append(canon_insert(((1,x1,y1,1),(1,x2,y2,0))))
                ops.append(canon_insert(((1,x1,y1,0),(1,x2,y2,1))))
    return [{}] + dedup(ops[1:])

def make_odd(sl, d2max=2):
    ops = []
    for (x, y) in sl:
        ops.append({((0,x,y,0),): 1.0})
        ops.append({((1,x,y,1),): 1.0})
        ops.append(canon_insert(((1,x,y,1),(0,x,y,1),(0,x,y,0))))
        ops.append(canon_insert(((1,x,y,0),(0,x,y,0),(1,x,y,1))))
    for i, (x1, y1) in enumerate(sl):
        for j, (x2, y2) in enumerate(sl):
            if i == j or (x1-x2)**2 + (y1-y2)**2 > d2max: continue
            ops.append(canon_insert(((1,x2,y2,1),(0,x2,y2,1),(0,x1,y1,0))))
            ops.append(canon_insert(((1,x2,y2,0),(0,x2,y2,0),(1,x1,y1,1))))
            ops.append(canon_insert(((1,x2,y2,1),(0,x2,y2,0),(1,x1,y1,0))))
            ops.append(canon_insert(((1,x2,y2,1),(0,x2,y2,0),(0,x1,y1,1))))
    return dedup(ops)

def make_t1_2x2(sl, max_d2=1):
    ops = []
    n = len(sl)
    for i in range(n):
        for j in range(i + 1, n):
            if (sl[i][0]-sl[j][0])**2 + (sl[i][1]-sl[j][1])**2 > max_d2: continue
            for k in range(n):
                if max((sl[i][0]-sl[k][0])**2+(sl[i][1]-sl[k][1])**2,
                       (sl[j][0]-sl[k][0])**2+(sl[j][1]-sl[k][1])**2) > max_d2: continue
                ops.append(canon_insert(((0,sl[i][0],sl[i][1],0),(0,sl[j][0],sl[j][1],0),(0,sl[k][0],sl[k][1],1))))
    return dedup(ops)

def make_t2p_2x2(sl, max_d2=1):
    ops = []
    for (x, y) in sl:
        ops.append({((0,x,y,0),): 1.0})
        ops.append({((1,x,y,1),): 1.0})
    n = len(sl)
    for i in range(n):
        xi, yi = sl[i]
        for j in range(n):
            xj, yj = sl[j]
            if (xi-xj)**2+(yi-yj)**2 > max_d2: continue
            for k in range(n):
                xk, yk = sl[k]
                if max((xi-xk)**2+(yi-yk)**2, (xj-xk)**2+(yj-yk)**2) > max_d2: continue
                ops.append(canon_insert(((1,xi,yi,1),(0,xj,yj,1),(0,xk,yk,0))))
                if j < k: ops.append(canon_insert(((1,xi,yi,0),(0,xj,yj,0),(0,xk,yk,0))))
                ops.append(canon_insert(((1,xi,yi,0),(1,xj,yj,1),(0,xk,yk,0))))
                if i < j: ops.append(canon_insert(((1,xi,yi,1),(1,xj,yj,1),(0,xk,yk,1))))
    return dedup(ops)

def make_rich_comm_ops(q_channel="00", max_hop_d2=5, include_2body=True):
    """Generate ~40-65 linearly-distinct anti-Hermitian 1-body and 2-body B_j operators!"""
    Bs = []
    # 1-body hops c+_0 c_r - h.c. (both spins if q_channel == '0pi_site'!)
    spins = [0] if q_channel == "00" else [0, 1]
    disps = [(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(2,1),(1,2),(2,2),(3,0),(0,3)]
    for (dx, dy) in disps:
        if dx*dx + dy*dy > max_hop_d2: continue
        if q_channel == "00" and (dx < dy or dy < 0): continue
        for s in spins:
            Bs.append(add_poly({((1,0,0,s),(0,dx,dy,s)): 1.0}, {((1,dx,dy,s),(0,0,0,s)): 1.0}, -1.0))
    # 1-body pairs c_{0u} c_{rd} - h.c.
    for (dx, dy) in [(0,0),(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(2,1),(2,2)]:
        if dx*dx + dy*dy > max_hop_d2: continue
        if q_channel == "00" and (dx < dy or dy < 0): continue
        Bs.append(add_poly(canon_insert(((0,0,0,0),(0,dx,dy,1))),
                           canon_insert(((1,dx,dy,1),(1,0,0,0))), -1.0))
    if include_2body:
        # Neutral n_a * (c+_b c_c - h.c.) and charged n_a * (c_bu c_cd - h.c.)
        # Keep support strictly compact (within 2x2 or NN star!) so zero bloat in eq_map!
        hops = [((0,0),(1,0)), ((0,0),(0,1)), ((0,0),(1,1)), ((1,0),(0,1))]
        specs = [(0,0),(1,0),(0,1),(1,1)]
        seen = set()
        def add_B(p):
            sp_d = sym_q(p, q_channel)
            if not sp_d: return
            # Wait: check [H, B] is nonzero later; here dedup B by its own sym!
            k = tuple(sorted((t, round(c, 8)) for t, c in p.items() if abs(c) > 1e-12))
            if k not in seen: seen.add(k); Bs.append(p)
        for (ax, ay) in specs:
            na_d = {((1,ax,ay,1),(0,ax,ay,1)): 1.0}
            na_u = {((1,ax,ay,0),(0,ax,ay,0)): 1.0}
            for ((bx,by),(cx,cy)) in hops:
                if q_channel == "00" and (bx,by,cx,cy) not in ((0,0,1,0),(0,0,1,1),(1,0,0,1)): continue
                h1 = add_poly(canon_insert(((1,bx,by,0),(0,cx,cy,0))), canon_insert(((1,cx,cy,0),(0,bx,by,0))), -1.0)
                add_B(mul_poly(na_d, h1))
                p1 = add_poly(canon_insert(((0,bx,by,0),(0,cx,cy,1))), canon_insert(((1,cx,cy,1),(1,bx,by,0))), -1.0)
                add_B(mul_poly(na_d, p1))
                add_B(mul_poly(na_u, p1))
        # On-site pair * neighbor density
        for (ax, ay) in [(1,0),(0,1),(1,1)]:
            na_d = {((1,ax,ay,1),(0,ax,ay,1)): 1.0}
            p0 = add_poly({((0,0,0,0),(0,0,0,1)): 1.0}, {((1,0,0,1),(1,0,0,0)): 1.0}, -1.0)
            add_B(mul_poly(na_d, p0))
        # Spin current S+_0 S-_r - h.c.
        for (dx, dy) in [(1,0),(0,1),(1,1)]:
            if q_channel == "00" and (dx,dy) == (0,1): continue
            add_B(add_poly(canon_insert(((1,0,0,0),(0,0,0,1),(1,dx,dy,1),(0,dx,dy,0))),
                           canon_insert(((1,dx,dy,0),(0,dx,dy,1),(1,0,0,1),(0,0,0,0))), -1.0))
        # Pair hopping c+_0u c+_0d c_rd c_ru - h.c.
        for (dx, dy) in [(1,0),(0,1),(1,1)]:
            if q_channel == "00" and (dx,dy) == (0,1): continue
            add_B(add_poly(canon_insert(((1,0,0,0),(1,0,0,1),(0,dx,dy,1),(0,dx,dy,0))),
                           canon_insert(((1,dx,dy,0),(1,dx,dy,1),(0,0,0,1),(0,0,0,0))), -1.0))
    return Bs

def serialize_op(p):
    return [[f"{c:.17g}", [list(m) for m in t]] for t, c in sorted(p.items()) if abs(c) > 1e-15]

def solve_mega_sos(q_channel="00", cluster="2x2", mu=1.5, h_pair=0.0, tp=-0.2, U=8.0,
                   r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=5, include_2body_comm=True,
                   max_iters=45000, eps=1e-6, save_json=None, N_b_cert=36):
    t0 = time.time()
    loc_blocks = []
    s4 = [(0,0),(1,0),(0,1),(1,1)]
    loc_blocks.append(("even4", make_even(s4), False))
    loc_blocks.append(("odd4",  make_odd(s4, d2max=2), False))
    if cluster == "2x2+cross":
        s5 = [(0,0),(1,0),(-1,0),(0,1),(0,-1)]
        loc_blocks.append(("even5", make_even(s5, max_d2=2), False))
        loc_blocks.append(("odd5",  make_odd(s5, d2max=1), False))
    if use_t1t2:
        loc_blocks.append(("T1_2x2", make_t1_2x2(s4, max_d2=1), True))
        loc_blocks.append(("T2p_2x2", make_t2p_2x2(s4, max_d2=1), True))

    T_k = [
        {((0,0,0,0),): 1.0}, {((1,0,0,1),): 1.0},
        canon_insert(((1,0,0,1),(0,0,0,1),(0,0,0,0))),
        canon_insert(((1,0,0,0),(0,0,0,0),(1,0,0,1))),
    ]
    Mk = len(T_k)
    T_adj = [{adj_term(t): c for t, c in p.items()} for p in T_k]

    def get_R_plus(rmax):
        out = []
        for rx in range(-rmax, rmax + 1):
            for ry in range(-rmax, rmax + 1):
                if rx == 0 and ry == 0: continue
                if (rx, ry) > (0, 0) and (rx*rx + ry*ry <= rmax*rmax + 1):
                    out.append((rx, ry))
        return out

    R_cc = get_R_plus(r_cc)
    R_cd = set(get_R_plus(r_cd))
    R_all = sorted(set(R_cc) | R_cd)

    nvar = 1
    eq_map = {(): {0: 1.0}}
    loc_var_info = []
    for name, ops, anticom in loc_blocks:
        n = len(ops)
        adjs = [{adj_term(t): c for t, c in p.items()} for p in ops]
        v_idx = {}
        for i in range(n):
            for j in range(i, n):
                p1 = mul_poly(adjs[i], ops[j])
                if anticom:
                    p1 = add_poly(p1, mul_poly(ops[j], adjs[i]), 1.0)
                if i == j:
                    poly = p1
                else:
                    p2 = mul_poly(adjs[j], ops[i])
                    if anticom: p2 = add_poly(p2, mul_poly(ops[i], adjs[j]), 1.0)
                    poly = add_poly(p1, p2, 1.0)
                sp_d = sym_q(poly, q_channel)
                if not sp_d: continue
                vid = nvar; nvar += 1
                v_idx[(i, j)] = vid
                for k, v in sp_d.items():
                    eq_map.setdefault(k, {})[vid] = eq_map.get(k, {}).get(vid, 0.0) + v
        loc_var_info.append((name, ops, anticom, n, v_idx))

    g_idx = {}
    R_list = [(0, 0)] + R_all
    for ri, (rx, ry) in enumerate(R_list):
        for a in range(Mk):
            for b in range(a, Mk):
                if ri > 0:
                    if a >= 2 and b >= 2: continue
                    if (a < 2 and b >= 2) and ((rx, ry) not in R_cd): continue
                    if (a < 2 and b < 2) and ((rx, ry) not in R_cc): continue
                if ri == 0:
                    poly = mul_poly(T_adj[a], T_k[b]) if a == b else add_poly(mul_poly(T_adj[a], T_k[b]), mul_poly(T_adj[b], T_k[a]), 1.0)
                else:
                    Tb = {shift_term(t, rx, ry): c for t, c in T_k[b].items()}
                    Ta = {shift_term(t, rx, ry): c for t, c in T_k[a].items()}
                    poly = {t: 2.0 * c for t, c in (mul_poly(T_adj[a], Tb) if a == b else add_poly(mul_poly(T_adj[a], Tb), mul_poly(T_adj[b], Ta), 1.0)).items()}
                sp_d = sym_q(poly, q_channel)
                if not sp_d: continue
                vid = nvar; nvar += 1
                g_idx[(ri, a, b)] = vid
                for k, v in sp_d.items():
                    eq_map.setdefault(k, {})[vid] = eq_map.get(k, {}).get(vid, 0.0) + v

    # Rich commutators with FULL K = H - mu N - h X_L (exact on ground states of K!)
    sy = -1.0 if q_channel == "0pi_site" else 1.0
    c0_x = (-h_pair / (2.0 * math.sqrt(2.0))) if abs(h_pair) > 0 else 0.0
    x_dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)] if q_channel == "00" else [(1, 0, 1.0), (-1, 0, 1.0)]
    B_cands = make_rich_comm_ops(q_channel, max_hop_d2=max_hop_d2, include_2body=include_2body_comm)
    kept_Bs = []; alpha_vids = []; seen_comm = set()
    for B in B_cands:
        supp = set((x, y) for t in B for (_, x, y, _) in t)
        h_terms = []; added = set(); added_x = set()
        for (x, y) in supp:
            h_terms.append((U, canon_insert(((1,x,y,0),(0,x,y,0),(1,x,y,1),(0,x,y,1)))))
            for s in (0, 1): h_terms.append((-mu, canon_insert(((1,x,y,s),(0,x,y,s)))))
            for (dx, dy, au, ad) in [(1,0,-1.0,-1.0),(-1,0,-1.0,-1.0),(0,1,-1.0,-1.0*sy),(0,-1,-1.0,-1.0*sy),
                                     (1,1,-tp,-tp*sy),(1,-1,-tp,-tp*sy),(-1,1,-tp,-tp*sy),(-1,-1,-tp,-tp*sy)]:
                x2, y2 = x + dx, y + dy
                bk = tuple(sorted([(x,y),(x2,y2)]))
                if bk in added: continue
                added.add(bk)
                for s, amp in ((0, au), (1, ad)):
                    h_terms.append((amp, canon_insert(((1,x,y,s),(0,x2,y2,s)))))
                    h_terms.append((amp, canon_insert(((1,x2,y2,s),(0,x,y,s)))))
            if abs(h_pair) > 0:
                for (dx, dy, eta) in x_dirs:
                    x2, y2 = x + dx, y + dy
                    bk_x = tuple(sorted([(x,y),(x2,y2)]))
                    if bk_x in added_x: continue
                    added_x.add(bk_x)
                    amp_x = c0_x * eta
                    for op, sgn in [(((0,x,y,0),(0,x2,y2,1)), 1.0), (((0,x,y,1),(0,x2,y2,0)), -1.0),
                                    (((1,x2,y2,1),(1,x,y,0)), 1.0), (((1,x2,y2,0),(1,x,y,1)), -1.0)]:
                        h_terms.append((amp_x * sgn, canon_insert(op)))
        comm = {}
        for amp, ht in h_terms:
            for t, c in mul_poly(ht, B).items(): comm[t] = comm.get(t, 0.0) + amp * c
            for t, c in mul_poly(B, ht).items(): comm[t] = comm.get(t, 0.0) - amp * c
        sp_d = sym_q(comm, q_channel)
        if not sp_d: continue
        # Deduplicate proportional/identical commutator vectors (tiny speed/conditioning win!)
        nrm_c = math.sqrt(sum(v*v for v in sp_d.values()))
        if nrm_c < 1e-12: continue
        sig = tuple(sorted((k, round(v / nrm_c, 7)) for k, v in sp_d.items() if abs(v/nrm_c) > 1e-7))
        if sig in seen_comm: continue
        seen_comm.add(sig)
        # Scale B so commutator has O(1) norm!
        inv_n = 1.0 / nrm_c
        kept_Bs.append({t: c * inv_n for t, c in B.items()})
        vid = nvar; nvar += 1
        alpha_vids.append(vid)
        for k, v in sp_d.items():
            eq_map.setdefault(k, {})[vid] = eq_map.get(k, {}).get(vid, 0.0) + v * inv_n

    h0 = build_h0(t=1.0, tp=tp, U=U, mu=mu, h_pair=h_pair, q_channel=q_channel)
    h_sym = sym_q(h0, q_channel)
    for k in h_sym: eq_map.setdefault(k, {})

    q = np.zeros(nvar); q[0] = -1.0
    rows, cols, vals, b_list = [], [], [], []
    r0 = 0
    for k, d in eq_map.items():
        rhs = h_sym.get(k, 0.0)
        if not d and abs(rhs) < 1e-15: continue
        for vid, coef in d.items():
            rows.append(r0); cols.append(vid); vals.append(coef)
        b_list.append(rhs); r0 += 1
    neq = r0

    s2 = math.sqrt(2.0)
    def svec_scs(i, j, n): return i * n - i * (i - 1) // 2 + (j - i)

    for (name, ops, anticom, n, v_idx) in loc_var_info:
        bdim = n * (n + 1) // 2
        for i in range(n):
            for j in range(i, n):
                if (i, j) not in v_idx: continue
                idx = svec_scs(i, j, n)
                sc = 1.0 if i == j else s2
                rows.append(r0 + idx); cols.append(v_idx[(i, j)]); vals.append(-sc)
        b_list.extend([0.0] * bdim); r0 += bdim

    n_k_blks = 0
    bdim = Mk * (Mk + 1) // 2
    for ix in range(G + 1):
        kx = math.pi * ix / G
        iy0 = 0 if (ix == 0 or ix == G) else -G + 1
        for iy in range(iy0, G + 1):
            ky = math.pi * iy / G
            for a in range(Mk):
                for b in range(a, Mk):
                    idx = svec_scs(a, b, Mk)
                    sc = 1.0 if a == b else s2
                    if (0, a, b) in g_idx:
                        rows.append(r0 + idx); cols.append(g_idx[(0, a, b)]); vals.append(-sc)
                    for ri, (rx, ry) in enumerate(R_all, start=1):
                        if (ri, a, b) not in g_idx: continue
                        ck = 2.0 * math.cos(kx * rx + ky * ry)
                        if abs(ck) > 1e-14:
                            rows.append(r0 + idx); cols.append(g_idx[(ri, a, b)]); vals.append(-ck * sc)
            b_list.extend([0.0] * bdim); r0 += bdim
            n_k_blks += 1

    P = sp.csc_matrix((nvar, nvar))
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r0, nvar))
    b = np.array(b_list)
    psd_sizes = [n for (_, _, _, n, _) in loc_var_info] + [Mk] * n_k_blks
    sol = scs.solve({"P": P, "A": A, "b": b, "c": q}, {"z": neq, "s": psd_sizes},
                    verbose=False, eps_abs=eps, eps_rel=eps, max_iters=max_iters,
                    normalize=True, scale=1.0, acceleration_lookback=10)
    x = sol["x"]
    c_val = float(x[0])
    res_eq = float(np.linalg.norm(A[:neq] @ x - b[:neq], ord=1))
    print(f"MEGA q={q_channel:8s} {cluster:9s} t12={int(use_t1t2)} r=({r_cc},{r_cd}) G={G:2d} comm={len(kept_Bs):2d} "
          f"mu={mu:.2f} h={h_pair:.2f} | nv={nvar} neq={neq} | {sol['info']['status']:18s} | "
          f"c={c_val:.6f} eLB={c_val+0.875*mu:.6f} res={res_eq:.2e} dt={time.time()-t0:.1f}s", flush=True)

    if save_json is not None:
        loc_out = []
        for (name, ops, anticom, n, v_idx) in loc_var_info:
            M = np.zeros((n, n))
            for (i, j), vid in v_idx.items():
                M[i, j] = M[j, i] = float(x[vid])
            loc_out.append({
                "name": name, "anticom": anticom,
                "ops": [serialize_op(o) for o in ops],
                "M": [[f"{M[i,j]:.10g}" for j in range(n)] for i in range(n)]
            })
        G0 = np.zeros((Mk, Mk))
        Gr = [np.zeros((Mk, Mk)) for _ in R_all]
        for (ri, a, b), vid in g_idx.items():
            Gm = G0 if ri == 0 else Gr[ri - 1]
            Gm[a, b] = Gm[b, a] = float(x[vid])
        cert = {
            "model": {"t": "1", "tp": "-1/5", "U": "8"},
            "mu": f"{mu:.10g}", "h_pair": f"{h_pair:.10g}", "q_channel": q_channel,
            "local_blocks": loc_out,
            "kspace_block": {
                "templates": [serialize_op(o) for o in T_k],
                "R_plus": [list(r) for r in R_all],
                "G0": [[f"{G0[i,j]:.10g}" for j in range(Mk)] for i in range(Mk)],
                "Gr": [[[f"{G[i,j]:.10g}" for j in range(Mk)] for i in range(Mk)] for G in Gr],
                "N_b": N_b_cert,
            },
            "comm_ops": [serialize_op(B) for B in kept_Bs],
            "alphas": [f"{float(x[vid]):.10g}" for vid in alpha_vids],
            "c_claimed": f"{c_val - 1e-3:.10g}",
        }
        with open(save_json, "w") as f:
            json.dump(cert, f)
    return c_val, res_eq, sol

if __name__ == "__main__":
    import os
    print("=== [1] ABLATION: RICH COMMUTATORS + T1/T2' + CROSS ON H15 (mu=1.5, h=0) ===")
    solve_mega_sos("00", "2x2", mu=1.5, h_pair=0.0, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=5, include_2body_comm=False)
    solve_mega_sos("00", "2x2", mu=1.5, h_pair=0.0, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=9, include_2body_comm=True)
    solve_mega_sos("00", "2x2", mu=1.5, h_pair=0.0, r_cc=6, r_cd=2, G=12, use_t1t2=True,  max_hop_d2=9, include_2body_comm=True,
                   save_json="cert_sos_00_eLB_t12.json", N_b_cert=36)
    solve_mega_sos("00", "2x2+cross", mu=1.5, h_pair=0.0, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=9, include_2body_comm=True,
                   save_json="cert_sos_00_eLB_cross.json", N_b_cert=36)

    print("=== [2] PAIRING SWEEP q=(0,0) (2x2+comm_rich, r=(6,2), h=1..5) + SAVE BEST ===")
    best00 = (1e9, None)
    for h in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        fn = f"tmp_sos_00_h{h:.1f}.json"
        c, res, _ = solve_mega_sos("00", "2x2", mu=1.5, h_pair=h, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=9, include_2body_comm=True, save_json=fn, N_b_cert=36)
        b_ref = (-0.745 - 0.875 * 1.5 - c) / h
        print(f"    h={h:.1f}: e_UB=-0.745 -> A_00 <= {b_ref:.5f} | e_UB=-0.70 -> {(-0.70 - 0.875*1.5 - c)/h:.5f}", flush=True)
        if b_ref < best00[0] and res < 1e-4:
            best00 = (b_ref, (h, c, fn))
    if best00[1] is not None:
        h_b, c_b, fn_b = best00[1]
        os.replace(fn_b, "cert_sos_00_best.json")
        # Also test 2x2+cross and T1/T2' at the best h!
        for tag, cl, t12 in [("cross", "2x2+cross", False), ("t12", "2x2", True)]:
            c2, r2, _ = solve_mega_sos("00", cl, mu=1.5, h_pair=h_b, r_cc=6, r_cd=2, G=12, use_t1t2=t12, max_hop_d2=9, include_2body_comm=True,
                                       save_json=f"cert_sos_00_{tag}_best.json", N_b_cert=36)
            print(f"    BEST {tag} h={h_b:.1f}: e_UB=-0.745 -> A_00 <= {(-0.745 - 0.875*1.5 - c2)/h_b:.5f} | e_UB=-0.70 -> {(-0.70 - 0.875*1.5 - c2)/h_b:.5f}", flush=True)

    print("=== [3] PAIRING SWEEP q=(0,0) AT mu_lo=0.7, mu_mid=1.6, mu_hi=3.2 (phase-sep-proof!) ===")
    for mu_v in [0.7, 1.6, 2.5, 3.2]:
        c_m, _, _ = solve_mega_sos("00", "2x2", mu=mu_v, h_pair=2.5, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=5, include_2body_comm=True,
                                   save_json=f"cert_sos_00_mu{mu_v:.1f}_h2.5.json", N_b_cert=36)
        print(f"    mu={mu_v:.1f} h=2.5: e_UB=-0.70 -> A_00 <= {(-0.70 - 0.875*mu_v - c_m)/2.5:.5f}", flush=True)

    print("=== [4] PAIRING SWEEP q=(0,pi) site (2x2+comm_rich, r=(6,2), h=1..4) + SAVE BEST ===")
    bestpi = (1e9, None)
    for h in [1.0, 2.0, 3.0, 4.0]:
        fn = f"tmp_sos_0pi_h{h:.1f}.json"
        c, res, _ = solve_mega_sos("0pi_site", "2x2", mu=1.5, h_pair=h, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=5, include_2body_comm=True, save_json=fn, N_b_cert=36)
        b_ref = (-0.745 - 0.875 * 1.5 - c) / h
        print(f"    0pi h={h:.1f}: e_UB=-0.745 -> A_0pi <= {b_ref:.5f} | e_UB=-0.70 -> {(-0.70 - 0.875*1.5 - c)/h:.5f}", flush=True)
        if b_ref < bestpi[0] and res < 1e-4:
            bestpi = (b_ref, (h, c, fn))
    if bestpi[1] is not None:
        os.replace(bestpi[1][2], "cert_sos_0pi_best.json")
    for mu_v in [0.7, 3.2]:
        solve_mega_sos("0pi_site", "2x2", mu=mu_v, h_pair=2.5, r_cc=6, r_cd=2, G=12, use_t1t2=False, max_hop_d2=5, include_2body_comm=True,
                       save_json=f"cert_sos_0pi_mu{mu_v:.1f}_h2.5.json", N_b_cert=36)

    # Clean temp files
    for f in os.listdir("."):
        if f.startswith("tmp_sos_"):
            os.remove(f)
    print("=== [5] ARB 60-DPS SPOT VERIFICATION ===")
    from certify_sos_fast import verify_sos_cert, verify_exact_pipi_identity
    assert verify_exact_pipi_identity()
    for fn in ["cert_sos_00_best.json", "cert_sos_0pi_best.json"]:
        if os.path.exists(fn):
            print(fn, verify_sos_cert(json.load(open(fn)), dps=60), flush=True)
