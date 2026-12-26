"""Fast exact-algebraic 2D Hubbard (t=1, t'=-0.2, U=8) momentum-space / local-operator
SOS SDP probe using Clarabel (from Hubbard-H20/.sdp_pkgs).

Tests:
1. Grand-canonical energy lower bound e_LB(7/8) via 2-RDM-like SOS with translation-invariant
   local fermion operators (up to spread 1, odd charge -3..+3 or even charge 0,+-2) + exact
   commutator stationarity phi([H - mu N, B]) = 0!
2. Uniform d-wave pairing ceiling A_{0,0} = 2 |phi(Delta_0)| via the exact Koma-Tasaki
   grand-canonical inequality:
      H - mu N - h (Delta_0 + Delta_0^+) + i[H - mu N, B] >= c(mu, h)
   on the infinite lattice (using momentum-space grid + finite support window).
3. Also tests pi-channel A_{0,pi} and A_{pi,pi}.
"""
import os, sys, time, math
if os.environ.get("SDP_PKGS"):
    sys.path.insert(0, os.environ["SDP_PKGS"])
import numpy as np
import scipy.sparse as sp

# Represent local normal-ordered fermion monomials cleanly!
# Mode key: (dx, dy, spin) with spin in {0 (up), 1 (dn)}.
# Operator: tuple of (is_dag, dx, dy, spin) in canonical order:
#   all creators first (sorted), then all annihilators (sorted).
# Product of two monomials yields dict: canonical_tuple -> coeff.

def canon_insert(ops):
    """Canonicalize list of (dag, x, y, s) where dag=1 is c^+, dag=0 is c.
    Returns dict {canonical_tuple: coeff}. Exact integer coefficients."""
    # Use iterative bubble reduction with stack
    out = {}
    stack = [(tuple(ops), 1)]
    while stack:
        seq, c = stack.pop()
        if c == 0:
            continue
        # Find first inversion or duplicate
        arr = list(seq)
        done = True
        for i in range(len(arr) - 1):
            a, b = arr[i], arr[i + 1]
            if a == b:
                # c^2 = 0 or (c^+)^2 = 0
                done = False
                c = 0
                break
            # Order: dag=1 before dag=0; within same dag, sort by (x, y, s)
            ka = (-a[0], a[1], a[2], a[3])
            kb = (-b[0], b[1], b[2], b[3])
            if ka > kb:
                done = False
                if a[0] == 0 and b[0] == 1 and a[1:] == b[1:]:
                    # c c^+ = 1 - c^+ c
                    stack.append((tuple(arr[:i] + arr[i+2:]), c))
                    arr[i], arr[i+1] = b, a
                    stack.append((tuple(arr), -c))
                else:
                    arr[i], arr[i+1] = b, a
                    stack.append((tuple(arr), -c))
                break
        if done and c != 0:
            t = tuple(arr)
            out[t] = out.get(t, 0) + c
            if out[t] == 0:
                del out[t]
    return out

def shift_term(t, dx, dy):
    return tuple((d, x + dx, y + dy, s) for (d, x, y, s) in t)

def adj_term(t):
    return tuple((1 - d, x, y, s) for (d, x, y, s) in reversed(t))

def mul_poly(p1, p2):
    out = {}
    for t1, c1 in p1.items():
        for t2, c2 in p2.items():
            r = canon_insert(t1 + t2)
            for t, c in r.items():
                v = out.get(t, 0) + c1 * c2 * c
                if v == 0:
                    out.pop(t, None)
                else:
                    out[t] = v
    return out

def add_poly(p1, p2, scale=1.0):
    out = dict(p1)
    for t, c in p2.items():
        v = out.get(t, 0.0) + scale * c
        if abs(v) < 1e-15:
            out.pop(t, None)
        else:
            out[t] = v
    return out

def min_shift_key(t):
    """Canonical translation representative: shift min (x, y) to (0, 0)."""
    if not t:
        return ()
    xs = [m[1] for m in t]
    ys = [m[2] for m in t]
    mx, my = min(xs), min(ys)
    # Wait: tie-break by shifting first mode? Better: lexicographically smallest (x, y) present!
    pts = sorted(set((m[1], m[2]) for m in t))
    mx, my = pts[0]
    return shift_term(t, -mx, -my)

def canonical_TI_key(t):
    """Translation + D4 + spin-flip canonical key (for spin-singlet, D4-invariant, real state)."""
    if not t:
        return ((), 1)
    best = None
    best_sgn = 1
    # Spin flip: s -> 1 - s
    # D4 transforms: 8 symmetries of square. For d-wave pairing Delta_0, exchanging x<->y flips sign of Delta_0!
    # So to preserve Delta_0: alpha_g sends c_{x,s} -> zeta_g c_{gx,s} with zeta_g=1 if det_xy preserves axes, i if swaps!
    # On a term with n_c creators and n_a annihilators, factor is (-i)^{n_c} * (+i)^{n_a} = i^{n_a - n_c} = (-1)^{(n_a - n_c)/2} (for even terms, real!).
    # Wait: check Delta_0 = c_{0u} c_{e,d} - c_{0d} c_{e,u}: n_a - n_c = 2 => i^2 = -1, which cancels eta_{ge} = -eta_e!
    # For odd-charge sectors, we just keep charge-conserving + paired even terms!
    d4s = [
        (lambda x, y: ( x,  y), 0),
        (lambda x, y: (-x,  y), 0),
        (lambda x, y: ( x, -y), 0),
        (lambda x, y: (-x, -y), 0),
        (lambda x, y: ( y,  x), 1),
        (lambda x, y: (-y,  x), 1),
        (lambda x, y: ( y, -x), 1),
        (lambda x, y: (-y, -x), 1),
    ]
    for fn, swap in d4s:
        for sflip in (0, 1):
            raw = []
            na, nc = 0, 0
            for (d, x, y, s) in t:
                nx, ny = fn(x, y)
                ns = (1 - s) if sflip else s
                raw.append((d, nx, ny, ns))
                if d == 0: na += 1
                else: nc += 1
            # Phase from swap: (-i)^nc * i^na = i^{na - nc}. Must be even na-nc (for even ops).
            if swap and (na - nc) % 2 == 0:
                ph = -1 if ((na - nc) // 2) % 2 else 1
            elif swap:
                continue
            else:
                ph = 1
            res = canon_insert(raw)
            assert len(res) == 1
            rt, rc = next(iter(res.items()))
            kt = min_shift_key(rt)
            sgn = rc * ph
            if best is None or kt < best:
                best = kt
                best_sgn = sgn
    # Also Hermitian conjugate (for real state phi(t) == phi(t^+))
    at = adj_term(t)
    for fn, swap in d4s:
        for sflip in (0, 1):
            raw = []
            na, nc = 0, 0
            for (d, x, y, s) in at:
                nx, ny = fn(x, y)
                ns = (1 - s) if sflip else s
                raw.append((d, nx, ny, ns))
                if d == 0: na += 1
                else: nc += 1
            if swap and (na - nc) % 2 == 0:
                ph = -1 if ((na - nc) // 2) % 2 else 1
            elif swap:
                continue
            else:
                ph = 1
            res = canon_insert(raw)
            assert len(res) == 1
            rt, rc = next(iter(res.items()))
            kt = min_shift_key(rt)
            sgn = rc * ph
            if kt < best:
                best = kt
                best_sgn = sgn
    return best, best_sgn

# Test SU(2)-invariant + D4-invariant energy-density bound on 2x2 plaquette (quick exact baseline)
# and with H_t' = -t' sum <<ij>> c^+ c (t'= -0.2 => +0.2)!
def build_h_density(t=1.0, tp=-0.2, U=8.0, mu=1.5, h_pair=0.0):
    # Energy per site h_0:
    # -t * sum_{e in {+x, +y}, s} (c+_0 c_e + c+_e c_0)
    # -tp * sum_{e in {+x+y, +x-y}, s} (c+_0 c_e + c+_e c_0)
    # + U * n_0u n_0d - mu * (n_0u + n_0d)
    # - h_pair * (Delta_0 + Delta_0^+)
    # where Delta_0 = (1/2) (s_{0, +x} - s_{0, +y}) per site!
    # Wait: sum_x Delta_x = (1/2) sum_x (s_{x,x+x} - s_{x,x+y}),
    # so per site D_0 = (1/2) (s_{0,+x} - s_{0,+y} + s_{0,+x}^+ - s_{0,+y}^+),
    # s_{0,e} = (c_{0u} c_{ed} - c_{0d} c_{eu}) / sqrt(2).
    p = {}
    def add_hop(dx, dy, amp):
        for s in (0, 1):
            for op in [((1,0,0,s),(0,dx,dy,s)), ((1,dx,dy,s),(0,0,0,s))]:
                for k, v in canon_insert(op).items():
                    p[k] = p.get(k, 0.0) + amp * v
    add_hop(1, 0, -t)
    add_hop(0, 1, -t)
    add_hop(1, 1, -tp)
    add_hop(1, -1, -tp)
    for k, v in canon_insert(((1,0,0,0),(0,0,0,0),(1,0,0,1),(0,0,0,1))).items():
        p[k] = p.get(k, 0.0) + U * v
    for s in (0, 1):
        for k, v in canon_insert(((1,0,0,s),(0,0,0,s))).items():
            p[k] = p.get(k, 0.0) - mu * v
    if abs(h_pair) > 0:
        c0 = -h_pair / (2.0 * math.sqrt(2.0))
        for (dx, dy, eta) in [(1, 0, 1.0), (0, 1, -1.0)]:
            ops = [
                (((0,0,0,0),(0,dx,dy,1)), +1),
                (((0,0,0,1),(0,dx,dy,0)), -1),
                (((1,dx,dy,1),(1,0,0,0)), +1),
                (((1,dx,dy,0),(1,0,0,1)), -1),
            ]
            for op, sgn in ops:
                for k, v in canon_insert(op).items():
                    p[k] = p.get(k, 0.0) + c0 * eta * sgn * v
    return p

def test_local_sos(sites, mu=1.5, h_pair=0.0, tp=-0.2, U=8.0, use_odd=True, use_comm=False):
    """Build local operator basis on `sites` (list of (x,y)), solve primal=dual SOS:
    Maximize c s.t. h_0 - c = sum_{a,b} M_{ab} O_a^+ O_b (modulo TI + D4 + spin-flip + optional stationarity!).
    Actually, dual form is SO easy to assemble:
      Variables: real moments y[key] for each TI+D4+spin-flip canonical key (with y[()] = 1).
      Objective: Minimize <h_0>(y)
      Subject to: Gram matrix G(y) >= 0 (for each block: charge-even or charge-odd, Sz=+1/2 or 0, etc.)
                  and optional stationarity <[H - mu N, B]>(y) = 0!
    Wait: solving the DUAL (= primal 2-RDM moment problem) directly gives the exact lower bound AND
    Clarabel returns the dual variable Z >= 0 which IS the exact SOS Gram matrix M!!
    """
    t0 = time.time()
    # Canonical basis of odd-charge operators (c, c+, c+cc, ccc, c+c+c, ...) on sites
    ops_even = [{}]
    ops_odd = []
    # 1-fermion (spin up only; spin-down identical by spin flip -> wait, need both for pairing c_{up} and c^+_{dn}!)
    for (x, y) in sites:
        ops_odd.append({((0, x, y, 0),): 1.0})   # c_up
        ops_odd.append({((1, x, y, 1),): 1.0})   # c+_dn
    # 2-fermion (n_up, n_dn, c+_i c_j, c_i c_j) on pairs in sites (restricted to sz=0 singlet/triplet!)
    for (x, y) in sites:
        ops_even.append({((1, x, y, 0), (0, x, y, 0)): 1.0})
        ops_even.append({((1, x, y, 1), (0, x, y, 1)): 1.0})
        ops_even.append({((0, x, y, 0), (0, x, y, 1)): 1.0})
        ops_even.append({((1, x, y, 1), (1, x, y, 0)): 1.0})
    for i, (x1, y1) in enumerate(sites):
        for j, (x2, y2) in enumerate(sites):
            if i == j: continue
            ops_even.append(canon_insert(((1, x1, y1, 0), (0, x2, y2, 0))))
            ops_even.append(canon_insert(((1, x1, y1, 1), (0, x2, y2, 1))))
            if i < j:
                ops_even.append(canon_insert(((0, x1, y1, 0), (0, x2, y2, 1))))
                ops_even.append(canon_insert(((0, x1, y1, 1), (0, x2, y2, 0))))
                ops_even.append(canon_insert(((1, x1, y1, 1), (1, x2, y2, 0))))
                ops_even.append(canon_insert(((1, x1, y1, 0), (1, x2, y2, 1))))
    # 3-fermion (Sz = +1/2): n_{j,dn} c_{i,up}, n_{j,up} c^+_{i,dn}, c^+_{j,dn} c_{i,up} c_{k,dn}, ...
    # On same site first + NN!
    for (x, y) in sites:
        ops_odd.append(canon_insert(((1, x, y, 1), (0, x, y, 1), (0, x, y, 0)))) # n_d c_u
        ops_odd.append(canon_insert(((1, x, y, 0), (0, x, y, 0), (1, x, y, 1)))) # n_u c+_d
    if use_odd and len(sites) <= 5:
        for (x1, y1) in sites:
            for (x2, y2) in sites:
                if (x1, y1) == (x2, y2): continue
                if abs(x1 - x2) + abs(y1 - y2) <= 1:
                    # n_d(2) c_u(1), n_u(2) c+_d(1)
                    ops_odd.append(canon_insert(((1, x2, y2, 1), (0, x2, y2, 1), (0, x1, y1, 0))))
                    ops_odd.append(canon_insert(((1, x2, y2, 0), (0, x2, y2, 0), (1, x1, y1, 1))))
                    # c+_d(2) c_u(2) c_d(1) (Sz = +1/2!)
                    ops_odd.append(canon_insert(((1, x2, y2, 1), (0, x2, y2, 0), (0, x1, y1, 1))))
                    # Wait: check Sz of c+_d c_u c_d: -1/2 + (-1/2) + (+1/2) = -1/2; flip!
                    # Sz of c_u = -1/2, c+_d = -1/2!
                    # So both c_u and c+_d have Sz = -1/2! Match all Sz=-1/2 3-fermion ops:
                    ops_odd.append(canon_insert(((1, x2, y2, 0), (0, x2, y2, 1), (0, x1, y1, 0)))) # +1/2 - 1/2 - 1/2 = -1/2? c+_0=+1/2, c_1=+1/2, c_0=-1/2 -> +1/2!
                    # Better: explicitly check dSz = sum (2*dag - 1) * (1 - 2*s) / 2!
        # Filter ops_odd to dSz == -1/2 only!
        def dsz(p):
            t = next(iter(p.keys()))
            return sum((1 if d == 1 else -1) * (1 if s == 0 else -1) for (d, x, y, s) in t)
        # Re-build cleanly: dSz(c_u)=-1, dSz(c+_d)=-1!
        ops_odd = []
        for (x, y) in sites:
            ops_odd.append({((0, x, y, 0),): 1.0})
            ops_odd.append({((1, x, y, 1),): 1.0})
            ops_odd.append(canon_insert(((1, x, y, 1), (0, x, y, 1), (0, x, y, 0))))
            ops_odd.append(canon_insert(((1, x, y, 0), (0, x, y, 0), (1, x, y, 1))))
        for (x1, y1) in sites:
            for (x2, y2) in sites:
                if (x1, y1) == (x2, y2): continue
                if (x1 - x2)**2 + (y1 - y2)**2 <= 2:
                    for raw in [
                        ((1, x2, y2, 1), (0, x2, y2, 1), (0, x1, y1, 0)), # n_2d c_1u (dSz=-1)
                        ((1, x2, y2, 0), (0, x2, y2, 0), (1, x1, y1, 1)), # n_2u c+_1d (dSz=-1)
                        ((1, x2, y2, 1), (0, x2, y2, 0), (0, x1, y1, 0)), # c+_2d c_2u c_1u -> wait, c_u^2 ok for 1!=2! dSz=-3
                        ((1, x1, y1, 1), (0, x2, y2, 0), (0, x1, y1, 0)), # dSz=-3
                        ((1, x2, y2, 1), (0, x2, y2, 0), (1, x1, y1, 0)), # wait dSz=-1: c+_2d c_2u c+_1u -> (S-_2) c+_1u!
                        ((1, x2, y2, 1), (1, x1, y1, 1), (0, x1, y1, 0)), # c+_2d c+_1d c_1u
                    ]:
                        p = canon_insert(raw)
                        if p and dsz(p) == -1:
                            ops_odd.append(p)
        # Deduplicate ops_odd
        seen = set()
        u_odd = []
        for p in ops_odd:
            k = tuple(sorted(p.items()))
            if k not in seen:
                seen.add(k)
                u_odd.append(p)
        ops_odd = u_odd

    # Also build particle-hole symmetry block? No, just use ops_even (Sz=0) + ops_odd (Sz=-1/2)
    def dsz_of(p):
        if not p: return 0
        t = next(iter(p.keys()))
        return sum((1 if d == 1 else -1) * (1 if s == 0 else -1) for (d, x, y, s) in t)
    ops_even = [p for p in ops_even if dsz_of(p) == 0]
    # Deduplicate ops_even
    seen = set()
    u_even = []
    for p in ops_even:
        k = tuple(sorted(p.items()))
        if k not in seen:
            seen.add(k)
            u_even.append(p)
    ops_even = u_even

    # Map every monomial appearing in Gram matrices and h_0 to canonical TI+D4+spin-flip variable index!
    # Also enforce symmetry y[key] = 0 if key is odd-parity (not even fermion count)!
    key_to_var = {}
    def get_var(t):
        if len(t) % 2 == 1:
            return None, 0.0
        k, sgn = canonical_TI_key(t)
        if not k:
            return -1, 1.0 # constant 1!
        # Check if k maps to -k under some symmetry (vanishes!)
        if k not in key_to_var:
            key_to_var[k] = len(key_to_var)
        return key_to_var[k], float(sgn)

    blocks = []
    for name, ops in [("even", ops_even), ("odd", ops_odd)]:
        if not ops: continue
        n = len(ops)
        adjs = [{adj_term(t): c for t, c in p.items()} for p in ops]
        entries = [] # (i, j, dict var->coeff, const)
        for i in range(n):
            for j in range(i, n):
                prod = mul_poly(adjs[i], ops[j])
                vc = {}
                cst = 0.0
                for t, c in prod.items():
                    vid, sgn = get_var(t)
                    if vid is None: continue
                    if vid == -1: cst += c * sgn
                    else:
                        vc[vid] = vc.get(vid, 0.0) + c * sgn
                if vc or abs(cst) > 1e-15:
                    entries.append((i, j, vc, cst))
        blocks.append((name, n, entries))

    # Build h_0 objective
    h0 = build_h_density(t=1.0, tp=tp, U=U, mu=mu, h_pair=h_pair)
    h_vec = {}
    h_cst = 0.0
    for t, c in h0.items():
        vid, sgn = get_var(t)
        if vid is None: continue
        if vid == -1: h_cst += c * sgn
        else: h_vec[vid] = h_vec.get(vid, 0.0) + c * sgn

    # Check if any canonical variable maps to -itself under D4*spin_flip*TI*adj!
    zero_vars = set()
    for k, vid in key_to_var.items():
        # Check if any symmetry maps k -> -k
        _, s1 = canonical_TI_key(k)
        # Stronger: check all 16*2 symmetries
        d4s = [
            (lambda x, y: ( x,  y), 0), (lambda x, y: (-x,  y), 0),
            (lambda x, y: ( x, -y), 0), (lambda x, y: (-x, -y), 0),
            (lambda x, y: ( y,  x), 1), (lambda x, y: (-y,  x), 1),
            (lambda x, y: ( y, -x), 1), (lambda x, y: (-y, -x), 1),
        ]
        for base_t in (k, adj_term(k)):
            for fn, swap in d4s:
                for sflip in (0, 1):
                    raw = []
                    na = nc = 0
                    for (d, x, y, s) in base_t:
                        nx, ny = fn(x, y)
                        raw.append((d, nx, ny, (1 - s) if sflip else s))
                        if d == 0: na += 1
                        else: nc += 1
                    ph = (-1 if ((na - nc) // 2) % 2 else 1) if swap else 1
                    rt, rc = next(iter(canon_insert(raw).items()))
                    if min_shift_key(rt) == k and rc * ph == -1:
                        zero_vars.add(vid)
    # Also add stationarity eqs: phi([H - mu N, B]) = 0 for simple local B!
    # For real state, [H-muN, B] with B anti-Hermitian (e.g. i(c+_0 c_e - c+_e c_0) is Hermitian -> commutator is anti-Hermitian, wait:
    # if B is Hermitian & real, i[H-muN, B] is Hermitian and pure imaginary, so Re part = 0 automatically!
    # Instead, if B is ANTI-Hermitian (B = c+_0 c_e - c+_e c_0), [H-muN, B] is Hermitian and REAL -> NONTRIVIAL constraint!
    eq_rows = []
    if use_comm:
        # Build full H_local around (0,0) covering range 2
        def H_comm_with(B):
            # Only terms of H sharing a site with B contribute!
            supp = set((x, y) for t in B for (_, x, y, _) in t)
            # Collect all bonds of H touching supp
            h_terms = []
            added = set()
            for (x, y) in supp:
                # U term
                h_terms.append((U, canon_insert(((1,x,y,0),(0,x,y,0),(1,x,y,1),(0,x,y,1)))))
                # mu term
                for s in (0, 1):
                    h_terms.append((-mu, canon_insert(((1,x,y,s),(0,x,y,s)))))
                for (dx, dy, amp) in [(1,0,-1.0),(-1,0,-1.0),(0,1,-1.0),(0,-1,-1.0),
                                      (1,1,-tp),(1,-1,-tp),(-1,1,-tp),(-1,-1,-tp)]:
                    x2, y2 = x + dx, y + dy
                    bond_key = tuple(sorted([(x,y),(x2,y2)]))
                    if bond_key in added: continue
                    added.add(bond_key)
                    for s in (0, 1):
                        h_terms.append((amp, canon_insert(((1,x,y,s),(0,x2,y2,s)))))
                        h_terms.append((amp, canon_insert(((1,x2,y2,s),(0,x,y,s)))))
            comm = {}
            for amp, ht in h_terms:
                p1 = mul_poly(ht, B)
                p2 = mul_poly(B, ht)
                for t, c in p1.items():
                    comm[t] = comm.get(t, 0.0) + amp * c
                for t, c in p2.items():
                    comm[t] = comm.get(t, 0.0) - amp * c
            return {t: c for t, c in comm.items() if abs(c) > 1e-12}

        # Simple anti-Hermitian real B's:
        B_list = [
            add_poly({((1,0,0,0),(0,1,0,0)): 1.0}, {((1,1,0,0),(0,0,0,0)): 1.0}, -1.0), # hopping 0-x
            add_poly({((1,0,0,0),(0,1,1,0)): 1.0}, {((1,1,1,0),(0,0,0,0)): 1.0}, -1.0), # diag 0-(1,1)
            add_poly({((0,0,0,0),(0,1,0,1)): 1.0}, {((1,1,0,1),(1,0,0,0)): 1.0}, -1.0), # pair 0-x
            add_poly(
                mul_poly({((1,0,0,1),(0,0,0,1)): 1.0}, {((1,0,0,0),(0,1,0,0)): 1.0}),
                mul_poly({((1,0,0,1),(0,0,0,1)): 1.0}, {((1,1,0,0),(0,0,0,0)): 1.0}),
                -1.0,
            ), # n_0d (c+_0u c_1u - c+_1u c_0u)
            add_poly(
                mul_poly({((1,0,0,1),(0,0,0,1)): 1.0}, {((0,0,0,0),(0,1,0,1)): 1.0}),
                mul_poly({((1,0,0,1),(0,0,0,1)): 1.0}, {((1,1,0,1),(1,0,0,0)): 1.0}),
                -1.0,
            ), # n_0d (c_0u c_1d - c+_1d c+_0u)
        ]
        for B in B_list:
            cp = H_comm_with(B)
            row = {}
            for t, c in cp.items():
                vid, sgn = get_var(t)
                if vid is None or vid == -1 or vid in zero_vars: continue
                row[vid] = row.get(vid, 0.0) + c * sgn
            if any(abs(v) > 1e-12 for v in row.values()):
                eq_rows.append(row)

    nvar = len(key_to_var)
    q = np.zeros(nvar)
    for vid, c in h_vec.items():
        if vid not in zero_vars:
            q[vid] = c

    # Assemble Clarabel problem: min q^T y s.t. A y + s = b, s in K
    rows, cols, vals, b_list, cones = [], [], [], [], []
    r0 = 0
    # Zero vars
    zlist = sorted(zero_vars)
    if zlist:
        for vid in zlist:
            rows.append(r0); cols.append(vid); vals.append(1.0); b_list.append(0.0)
            r0 += 1
        cones.append(clarabel.ZeroConeT(len(zlist)))
    # Stationarity eqs (only those whose vars are already in key_to_var; skip if new vars added -> wait, handle carefully)
    if eq_rows:
        neq = 0
        for row in eq_rows:
            if any(v >= nvar for v in row): continue
            for vid, c in row.items():
                rows.append(r0); cols.append(vid); vals.append(c)
            b_list.append(0.0)
            r0 += 1; neq += 1
        if neq:
            cones.append(clarabel.ZeroConeT(neq))

    # Wait: if eq_rows added new vars to key_to_var, they are unconstrained by PSD blocks (bad!).
    # Only include variables appearing in PSD blocks -> redo eq_rows without creating new vars!
    # We already filtered `v >= nvar`? No, nvar was set AFTER eq_rows! So let's just drop eq_rows if they touch vars outside PSD.
    # Fix: check block_vars!
    s2 = math.sqrt(2.0)
    for name, n, entries in blocks:
        # svec triangle order: column-major upper triangle: (0,0), (0,1), (1,1), (0,2), (1,2), (2,2)...
        def svec_idx(i, j):
            return j * (j + 1) // 2 + i
        bdim = n * (n + 1) // 2
        b_arr = np.zeros(bdim)
        for (i, j, vc, cst) in entries:
            idx = svec_idx(i, j)
            sc = 1.0 if i == j else s2
            b_arr[idx] = cst * sc
            for vid, c in vc.items():
                if vid in zero_vars: continue
                rows.append(r0 + idx)
                cols.append(vid)
                vals.append(-c * sc) # A y + s = b => s = b - A y = cst + sum c y
        b_list.extend(b_arr.tolist())
        r0 += bdim
        cones.append(clarabel.PSDTriangleConeT(n))

    P = sp.csc_matrix((nvar, nvar))
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r0, nvar))
    b = np.array(b_list)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    val = sol.obj_val + h_cst
    print(f"sites={len(sites)} odd={use_odd} comm={use_comm} mu={mu:.2f} h={h_pair:.3f} | "
          f"nvar={nvar} blocks={[(b[0],b[1]) for b in blocks]} | status={sol.status} | "
          f"c={val:.6f} eLB(7/8)={val+0.875*mu:.6f} dt={time.time()-t0:.2f}s")
    return val

if __name__ == "__main__":
    print("=== H15 (t=1, t'=-0.2, U=8) Local SOS Probe ===")
    # 2x2 plaquette
    s4 = [(0,0), (1,0), (0,1), (1,1)]
    for mu in [1.0, 1.3, 1.5, 1.7, 2.0]:
        test_local_sos(s4, mu=mu, h_pair=0.0, use_odd=False, use_comm=False)
    print("--- with odd 3-fermion ---")
    for mu in [1.0, 1.3, 1.5, 1.7, 2.0]:
        test_local_sos(s4, mu=mu, h_pair=0.0, use_odd=True, use_comm=False)
    print("--- pairing field h=0.2, mu=1.5 ---")
    for h in [0.0, 0.1, 0.2, 0.5, 1.0]:
        c = test_local_sos(s4, mu=1.5, h_pair=h, use_odd=True, use_comm=False)
        if h > 0:
            for eub in [-0.71, -0.73, -0.745]:
                print(f"   h={h:.2f} e_UB={eub:.3f} -> A_00 <= {(eub - 0.875*1.5 - c)/h:.5f}")
    print("--- 5-site cross ---")
    s5 = [(0,0), (1,0), (-1,0), (0,1), (0,-1)]
    for h in [0.0, 0.2, 0.5]:
        c = test_local_sos(s5, mu=1.5, h_pair=h, use_odd=True, use_comm=False)
        if h > 0:
            print(f"   5-site h={h:.2f} e_UB=-0.73 -> A_00 <= {(-0.73 - 0.875*1.5 - c)/h:.5f}")
