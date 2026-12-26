"""Exact H15 pair-correlator analyzer & cross-check against #7185 (ref_7185).

Operator definitions (PC-4354 / H15 problem specification):
  s_{a,b} = (c_{a,up} c_{b,dn} - c_{a,dn} c_{b,up}) / sqrt(2)   (times boundary sign if seam bond)
  Delta_x = (1/4) * sum_{e in {+x,-x,+y,-y}} eta_e * s_{x, x+e},  eta_{+-x}=+1, eta_{+-y}=-1
  Delta_x^{(pi)} = (-1)^{x_y} * Delta_x   (ring-alternating channel! Check vs #7185!)
  C(x, y) = <Delta_x^+ Delta_y>
  C_conn(x, y) = <Delta_x^+ Delta_y> - <Delta_x^+ Delta_y>_Wick
  where Wick (disconnected, uncorrelated, spin-symmetric) part is:
    <s_{ab}^+ s_{cd}>_Wick = rho_{ac} rho_{bd} + rho_{ad} rho_{bc}
    (check: for singlet s_{ab} = (c_{au} c_{bd} - c_{ad} c_{bu})/sqrt(2),
     <c^+_{bd} c^+_{au} c_{cu} c_{dd}>_Wick = rho^u_{ac} rho^d_{bd},
     <c^+_{bd} c^+_{au} (-c_{cd} c_{bu})>_Wick = 0 (spin-diag!),
     <c^+_{bu} c^+_{ad} c_{cu} c_{dd}>_Wick = 0,
     <c^+_{bu} c^+_{ad} c_{cd} c_{bu}>_Wick = rho^u_{bc} rho^d_{ad},
     Wait: also cross terms <c^+_{bd} c^+_{au} c_{cu} c_{dd}> = +rho_{ac} rho_{bd}
     and <(-c^+_{ad} c^+_{bu}) c_{cu} c_{dd}> = -(-rho_{bc} rho_{ad}) = +rho_{bc} rho_{ad}!
     Avg of all 4 terms / 2 = (rho^u_{ac} rho^d_{bd} + rho^u_{bc} rho^d_{ad}
                                + rho^u_{ad} rho^d_{bc} + rho^u_{bd} rho^d_{ac}) / 2
     = rho_{ac} rho_{bd} + rho_{ad} rho_{bc} when rho^u == rho^d == rho!)
  Verify exact sign with #7185 ref_7185/torus_4x4_exact.json!
"""
import json, math, os
import numpy as np

def analyze_ed(data, is_torus_x=True, is_torus_y=True):
    lx, ly = data["lx"], data["ly"]
    ns = lx * ly
    bx, by = data["bx"], data["by"]
    rho = 0.5 * (np.array(data["rho_up"]) + np.array(data["rho_dn"]))
    ru = np.array(data["rho_up"])
    rd = np.array(data["rho_dn"])
    nnp = data["nn_pairs"]
    C_p = np.array(data["C_pairs"])
    np_ = len(nnp)

    # Apply boundary gauge signs to pair matrix: s_p' = sgn_p * s_p
    sgns = np.array([p[3] for p in nnp])
    C_ps = C_p * np.outer(sgns, sgns)

    # Wick matrix on bonds
    W_p = np.zeros((np_, np_))
    for p, (a, b, _, sp) in enumerate(nnp):
        for q, (c, d, _, sq) in enumerate(nnp):
            val = 0.5 * (ru[a, c] * rd[b, d] + ru[b, d] * rd[a, c]
                         + ru[a, d] * rd[b, c] + ru[b, c] * rd[a, d])
            W_p[p, q] = sp * sq * val

    # Map (site x, dir e) -> (bond_idx, eta)
    # Build lookup by unordered (a, b) -> bond_idx
    bond_map = {}
    for p, (a, b, d, s) in enumerate(nnp):
        bond_map[(a, b)] = p
        bond_map[(b, a)] = p

    def idx(x, y): return x + lx * y

    # Build Delta_x matrix B[x, p] so Delta_x = sum_p B[x, p] s'_p
    # Only include existing bonds on open boundaries; for periodic/antiperiodic wrap!
    B = np.zeros((ns, np_))
    B_pi = np.zeros((ns, np_))
    # Also check vertical-odd (d_y-odd) operator: eta_{+-x}=0, eta_{+y}=+1, eta_{-y}=-1
    for y in range(ly):
        for x in range(lx):
            ix = idx(x, y)
            for (dx, dy, eta) in [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0)]:
                x2, y2 = x + dx, y + dy
                if x2 < 0 or x2 >= lx:
                    if bx == 0: continue
                    x2 %= lx
                if y2 < 0 or y2 >= ly:
                    if by == 0: continue
                    y2 %= ly
                p = bond_map[(ix, idx(x2, y2))]
                B[ix, p] += 0.25 * eta
                B_pi[ix, p] += 0.25 * eta * ((-1) ** y)

    M = B @ C_ps @ B.T
    Mw = B @ W_p @ B.T
    Mc = M - Mw

    Mpi = B_pi @ C_ps @ B_pi.T
    Mwpi = B_pi @ W_p @ B_pi.T
    Mcpi = Mpi - Mwpi

    P_L = float(np.sum(M) / (ns * ns))
    P_L_conn = float(np.sum(Mc) / (ns * ns))
    P_L_pi = float(np.sum(Mpi) / (ns * ns))

    # Distance matrix (periodic shortest image if torus, else Euclidean)
    def dist(i, j):
        xi, yi = i % lx, i // lx
        xj, yj = j % lx, j // ly if False else j // lx
        dx = abs(xi - xj)
        dy = abs(yi - yj)
        if bx != 0: dx = min(dx, lx - dx)
        if by != 0: dy = min(dy, ly - dy)
        return math.hypot(dx, dy)

    # C(a,b) averaged over displacements (a,b) and mirror images (for torus)
    Cab = {}
    for i in range(ns):
        xi, yi = i % lx, i // lx
        for j in range(ns):
            xj, yj = j % lx, j // lx
            dx = abs(xi - xj)
            dy = abs(yi - yj)
            if bx != 0: dx = min(dx, lx - dx)
            if by != 0: dy = min(dy, ly - dy)
            key = tuple(sorted((dx, dy))) if (lx == ly and bx == by) else (dx, dy)
            Cab.setdefault(key, []).append(Mc[i, j])
    Cab_mean = {k: float(np.mean(v)) for k, v in sorted(Cab.items())}

    # Q_L(r_c) where r_c = d_max / 2 (matches #7185!)
    dmat = np.zeros((ns, ns))
    for i in range(ns):
        for j in range(ns):
            dmat[i, j] = dist(i, j)
    dmax = float(np.max(dmat))
    rc = 0.5 * dmax
    mask_Q = dmat >= rc - 1e-12
    Q_L = float(np.mean(Mc[mask_Q]))
    Q_L_raw = float(np.mean(M[mask_Q]))

    # S(d): rung-averaged correlator from ref rung x0 = 0 (torus) or x0 = lx//4 (cylinder)
    x0 = 0 if bx != 0 else max(0, lx // 4)
    Sd = {}
    pid = {}
    for dx in range(0, lx // 2 + 1 if bx != 0 else lx - x0):
        x1 = (x0 + dx) % lx
        vals = [Mc[idx(x0, y), idx(x1, y2)] for y in range(ly) for y2 in range(ly)]
        vals_pi = [Mcpi[idx(x0, y), idx(x1, y2)] for y in range(ly) for y2 in range(ly)]
        Sd[dx] = float(np.mean(vals)) * ly # Wait: check normalization vs #7185 (mean over y,y' or sum over y'?)
        pid[dx] = float(np.mean(vals_pi)) * ly
    # Also mean without *ly for checking:
    Sd_mean = {dx: v / ly for dx, v in Sd.items()}
    return {
        "P_L": P_L,
        "P_L_conn": P_L_conn,
        "P_L_pi": P_L_pi,
        "Q_L": Q_L,
        "Q_L_raw": Q_L_raw,
        "r_c": rc,
        "Cab_1e5": {str(k): v * 1e5 for k, v in Cab_mean.items()},
        "Sd_mean_1e5": {d: v * 1e5 for d, v in Sd_mean.items()},
        "pi_mean_1e5": {d: v / ly * 1e5 for d, v in pid.items()},
    }

def check_ref_7185():
    p = os.environ.get("REF_7185_TORUS", "ref_7185/torus_4x4_exact.json")
    d = json.load(open(p))
    print("ref_7185 keys:", list(d.keys()), "E=", d["E"], "res=", d["residual"], "E_odd=", d["E_odd_spin"])
    rho = np.array(d["rho"])
    print("ref_7185 rho[0,:5]:", rho[0, :5], "diag mean:", np.mean(np.diag(rho)))
    p2 = os.environ.get("REF_7185_CYL", "ref_7185/cylinder_4x4_A_exact.json")
    d2 = json.load(open(p2))
    print("ref_7185 4x4 A-cyl E=", d2["E"], "res=", d2["residual"], "E_odd=", d2["E_odd_spin"])
    print("ref_7185 4x4 A-cyl levels:", d2["levels"])

if __name__ == "__main__":
    check_ref_7185()
    import glob
    for fn in sorted(glob.glob("data/ed_*.json")):
        d = json.load(open(fn))
        res = {"E0": d["E0"], "res0": d["res0"], "S2_0": d["S2_0"], "E1": d["E1"]}
        if d["C_pairs"]:
            res.update(analyze_ed(d))
        print(os.path.basename(fn), json.dumps(res, indent=None))
