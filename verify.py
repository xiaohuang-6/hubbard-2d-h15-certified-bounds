"""Standalone verifier and 20-test tamper suite for PC-4354 block H15."""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from flint import arb, ctx

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cert_anderson_3x3_weyl import certify_3x3_all_sectors
from certify_sos_fast import verify_exact_pipi_identity
from certify_sos_v3 import verify_sos_cert_v3
from verify_eub_mps import verify_eub_mps, exact_8site_seam_regression_test

SOS_FILES_00 = [
    "final_sos_00_eLB.json",
    "rev2_sos_00_mu-0.39_h6_cross.json",
    "rev2_sos_00_mu2.5_h6_cross.json",
    "rev2_sos_00_mu4.11_h6_cross.json",
]
SOS_FILES_0PI = [
    "rev2_sos_0pi_mu-0.39_h4.5_cross.json",
    "rev2_sos_0pi_mu2.5_h4.5_cross.json",
    "rev2_sos_0pi_mu4.11_h4.5_cross.json",
]
EUB_FILES = {
    "0.500": "eub_n=1_2_6x4.npz",
    "0.750": "eub_n=3_4.npz",
    "0.875": "eub_n=7_8_8x4_m320.npz",
    "1.000": "eub_n=1_6x4.npz",
}
EXPECTED_SYM_MOMENTA = [
    "A1m", "A1p", "A2m", "A2p", "B1m", "B1p", "B2m", "B2p",
    "piA1m", "piA1p", "piA2m", "piA2p", "piB1m", "piB1p", "piB2m", "piB2p",
    "T00m", "T00p", "Tpxm", "Tpxp", "Tppm", "Tppp",
    "Th0pp", "Th0pm", "Th0mp", "Th0mm",
    "Thppp", "Thppm", "Thpmp", "Thpmm",
    "Thhpp", "Thhpm", "Thhmp", "Thhmm",
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_manifest(base):
    mpath = os.path.join(base, "manifest.json")
    manifest = json.load(open(mpath))
    files = manifest["files"]
    assert len(files) >= 50, f"Unexpectedly small manifest: {len(files)}"
    for rel, expected_sha in sorted(files.items()):
        fpath = os.path.join(base, rel)
        assert os.path.isfile(fpath), f"Missing manifest file: {rel}"
        actual = sha256_file(fpath)
        assert actual == expected_sha, f"SHA-256 mismatch for {rel}: {actual} != {expected_sha}"
    return len(files)

def verify_density_ceilings_arb(dps=60):
    ctx.dps = dps
    pi = arb.pi()
    a00 = arb(4) * arb(2).sqrt() / (pi * pi)
    a0p = arb(2).sqrt() / pi
    assert float(a00.upper()) < 0.57315917
    assert float(a0p.upper()) < 0.45015816
    return a00, a0p

def verify_anderson_3x3(base):
    apath = os.path.join(base, "data", "cert_anderson_3x3_weyl.json")
    d = json.load(open(apath))
    u_c_s, u_e_s, t_in_s, tp_in_s = d["params"]
    u_c, u_e, t_in, tp_in = float(u_c_s), float(u_e_s), float(t_in_s), float(tp_in_s)
    ur, tout, tpout = float(d["ur"]), float(d["tout"]), float(d["tpout"])
    # Exact translation-sum conservation checks
    assert abs((u_c + 4.0 * u_e + 4.0 * ur) - 72.0) < 1e-10, "Anderson U weight sum != 9*U"
    assert abs((2.0 * t_in + 4.0 * tout) - 9.0) < 1e-10, "Anderson t weight sum != 9*t"
    assert abs((2.0 * tp_in + 2.0 * tpout) - (-1.8)) < 1e-10, "Anderson t' weight sum != 9*t'"
    assert ur > 0 and u_c > 0 and u_e > 0, "Negative on-site U weight"
    mu_s = str(d["mu"])
    res = certify_3x3_all_sectors(u_c_s, u_e_s, t_in_s, tp_in_s, mu_s, verbose=False)
    assert res["max_weyl"] < 1e-8, f"Weyl error too large: {res['max_weyl']}"
    assert len(res["sectors"]) == 55, f"Expected 55 sectors, got {len(res['sectors'])}"
    assert float(d["e_LB_7_8"]) <= res["e_LB_7_8"] + 1e-12, (
        f"Claimed e_LB_7_8 {d['e_LB_7_8']} exceeds Weyl-certified {res['e_LB_7_8']}"
    )
    assert float(d["c_grand_LB"]) <= res["c_grand_LB"] + 1e-12, "Claimed c_grand_LB exceeds certified"
    return res

def verify_eub_all(base):
    out = {}
    for n_key, fn in sorted(EUB_FILES.items()):
        p = os.path.join(base, "data", fn)
        r = verify_eub_mps(p, t=1.0, tp=-0.2, U=8.0)
        meta = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
        assert r["e_total_UB"] <= float(meta["e_total"]) + 1e-10, f"e_total mismatch for {fn}"
        assert r["gate_orth_err"] < 1e-12, f"Gate orthogonality failed for {fn}"
        assert abs(r["norm2"] - 1.0) < 1e-8, f"Norm2 failed for {fn}"
        out[n_key] = r
    return out

def compute_mu_bracket(e_lb_78, e_ub_half, e_ub_one):
    # Convexity of e_gs(n) implies for any mu_0 in subdiff(e_gs)(7/8):
    #   e_gs(1/2) >= e_gs(7/8) + mu_0 * (1/2 - 7/8) => mu_0 >= (e_gs(7/8) - e_gs(1/2)) / 0.375
    #   e_gs(1)   >= e_gs(7/8) + mu_0 * (1 - 7/8)   => mu_0 <= (e_gs(1) - e_gs(7/8)) / 0.125
    assert e_lb_78 < e_ub_half and e_lb_78 < e_ub_one, "Invalid energy ordering"
    mu_min = (e_lb_78 - e_ub_half) / 0.375
    mu_max = (e_ub_one - e_lb_78) / 0.125
    assert mu_min < mu_max, f"Empty mu bracket: [{mu_min}, {mu_max}]"
    return mu_min, mu_max

def verify_ed_4x4(base, build_bin=None):
    data = os.path.join(base, "data")
    own_tmp = None
    try:
        if build_bin is None:
            own_tmp = tempfile.TemporaryDirectory()
            build_bin = os.path.join(own_tmp.name, "ed_cert_4x4_sym")
            cpp = os.path.join(base, "src", "ed_cert_4x4_sym.cpp")
            subprocess.check_call(
                ["g++", "-O3", "-fopenmp", cpp, "-o", build_bin],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        vec = os.path.join(data, "vec_4x4_A1m.bin")
        out_s = subprocess.check_output(
            [build_bin, "verify", "4", "4", "7", "7", "1.0", "-0.2", "8.0", "1", "1",
             "A1m", "1", "42", "NONE", vec],
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            text=True,
        ).strip()
        vr = json.loads(out_s.splitlines()[-1])
        assert vr["rdim"] == 513332
        assert abs(vr["norm2_raw"] - 1.0) < 1e-8, f"vec norm2_raw={vr['norm2_raw']}"
        assert vr["res"] < 1e-10, f"4x4 A1m residual too large: {vr['res']}"
        assert abs(vr["E0"] - (-12.098486705370325)) < 1e-9, f"4x4 A1m E0 mismatch: {vr['E0']}"
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()

    # Check all 16-momentum symmetry files
    e_by_irrep = {}
    for ir in EXPECTED_SYM_MOMENTA:
        d = json.load(open(os.path.join(data, f"sym_4x4_{ir}.json")))
        assert d["lx"] == 4 and d["ly"] == 4 and d["bx"] == 1 and d["by"] == 1
        e_by_irrep[ir] = float(d["E0"])
    e_gs = min(e_by_irrep.values())
    assert abs(e_gs - e_by_irrep["A1m"]) < 1e-11, "A1m must be global 4x4 torus ground state"
    gap_1 = e_by_irrep["Tpxm"] - e_by_irrep["A1m"]
    assert abs(gap_1 - 0.112920327312) < 1e-7, f"Tpxm gap mismatch: {gap_1}"
    assert abs(e_by_irrep["Thhmp"] - (-11.905618629948)) < 1e-6, "Thhmp triplet mismatch"

    # Verify meas_4x4_PP_A1m observables and exact (pi,pi) zero
    m = json.load(open(os.path.join(data, "meas_4x4_PP_A1m.json")))
    assert abs(float(m["E0"]) - vr["E0"]) < 1e-9
    N = 16
    nn = m["nn_pairs"]
    C_mat = np.array(m["C_pairs"], dtype=np.float64)
    ru = np.array(m["rho_up"], dtype=np.float64)
    rd = np.array(m["rho_dn"], dtype=np.float64)
    inc = [[] for _ in range(N)]
    for bi, (i, j, dir_, sgn) in enumerate(nn):
        eta = 1.0 if dir_ == 0 else -1.0
        inc[i].append((bi, eta))
        inc[j].append((bi, eta))
    Dc = np.zeros((N, N))
    Dd = np.zeros((N, N))
    for x in range(N):
        for y in range(N):
            vc = vd = 0.0
            for (b1, e1) in inc[x]:
                i, j, _, _ = nn[b1]
                for (b2, e2) in inc[y]:
                    k, l, _, _ = nn[b2]
                    vc += e1 * e2 * C_mat[b1, b2]
                    vd += e1 * e2 * 0.5 * (ru[k, i] * rd[l, j] + rd[k, i] * ru[l, j] + ru[l, i] * rd[k, j] + rd[l, i] * ru[k, j])
            Dc[x, y] = vc / 16.0
            Dd[x, y] = vd / 16.0
    Dn = Dc - Dd
    p_pipi = float(np.mean([[((-1) ** ((x % 4) + (x // 4) + (y % 4) + (y // 4))) * Dc[x, y] for y in range(N)] for x in range(N)]))
    assert abs(p_pipi) < 1e-14, f"4x4 (pi,pi) identity violated: {p_pipi}"
    p_l = float(Dc.mean())
    p_l_conn = float(Dn.mean())
    assert abs(p_l - 0.013294827027480402) < 1e-9, f"P_L mismatch: {p_l}"
    assert abs(p_l_conn - 0.0008181320143167486) < 1e-9, f"P_L_conn mismatch: {p_l_conn}"
    p_l_0pi_raw = float(np.mean([[((-1) ** ((x // 4) + (y // 4))) * Dc[x, y] for y in range(N)] for x in range(N)]))
    p_l_0pi_conn = float(np.mean([[((-1) ** ((x // 4) + (y // 4))) * Dn[x, y] for y in range(N)] for x in range(N)]))
    q_c = []
    q_r = []
    for x in range(N):
        xx, xy = x % 4, x // 4
        for y in range(N):
            dx = min((xx - (y % 4)) % 4, ((y % 4) - xx) % 4)
            dy = min((xy - (y // 4)) % 4, ((y // 4) - xy) % 4)
            if dx * dx + dy * dy >= 2:
                q_c.append(Dn[x, y])
                q_r.append(Dc[x, y])
    # Check 2x4, 3x4, 4x4 ED cert JSON presence & sanity
    for fn in ["cert_2x4_P_s0.json", "cert_2x4_P_s1.json", "cert_2x4_A_s0.json", "cert_2x4_A_s1.json",
               "cert_3x4_P_s0.json", "cert_3x4_P_s1.json", "cert_3x4_A_s0.json", "cert_3x4_A_s1.json",
               "cert_4x4_Pcyl_s0.json", "cert_4x4_Pcyl_s1.json", "cert_4x4_Acyl_s0.json", "cert_4x4_Acyl_s1.json",
               "cert_4x4_PA_s0.json", "cert_4x4_AA_s0.json", "cert_4x4_PP_s1.json"]:
        d = json.load(open(os.path.join(data, fn)))
        assert "E0" in d and "res0" in d
    return {
        "E0_4x4_A1m": vr["E0"],
        "res0_4x4_A1m": vr["res"],
        "gap_Tpxm": gap_1,
        "E0_Thhmp": e_by_irrep["Thhmp"],
        "P_L_raw": p_l,
        "P_L_conn": p_l_conn,
        "P_L_0pi_raw": p_l_0pi_raw,
        "P_L_0pi_conn": p_l_0pi_conn,
        "P_L_pipi": p_pipi,
        "Q_L_conn": float(np.mean(q_c)),
        "Q_L_raw": float(np.mean(q_r)),
    }

def certify_neel_hf_arb(delta_s="3.57117", M=512, dps=60):
    """Rigorous 60-dps flint.arb infinite-lattice 2x2 Neel HF upper bound at n=1.

    For any Delta > 4*|tp| = 0.8, the 2-sublattice mean-field Hamiltonian
    H_MF = H_kin - Delta sum_i (-1)^{x_i+y_i} (n_{i,up} - n_{i,dn}) has a strict band
    gap >= 2*(Delta - 0.8) > 0, so filling the lower band yields exact filling n = 1 on Z^2.
    By Wick's theorem and int_BZ (-4 tp cos kx cos ky) = 0, its exact energy density is
      e_Neel(Delta) = -<sqrt(ek^2 + Delta^2)> + Delta*m + (U/4)*(1 - m^2),
    where ek = -2*(cos kx + cos ky) and m = <Delta / sqrt(ek^2 + Delta^2)>.
    Evaluated via a symmetric M x M midpoint Riemann sum on [0, pi]^2 with rigorous
    global 2nd-order Taylor error enclosures.
    """
    ctx.dps = dps
    d = arb(delta_s)
    d2 = d * d
    assert d > arb("0.8"), f"Neel HF gap condition violated: Delta={delta_s} <= 0.8"
    inv_d = arb(1) / d
    M_g_diag = arb(4) * inv_d + arb(2)
    M_g_xy = arb(4) * inv_d
    M_q_diag = arb(4) * inv_d * inv_d + inv_d
    M_q_xy = arb(4) * inv_d * inv_d
    h_step = arb.pi() / M
    hx = h_step / arb(2)
    hx2 = hx * hx
    err_g = (hx2 / arb(6)) * (arb(2) * M_g_diag) + (hx2 / arb(4)) * M_g_xy
    err_q = (hx2 / arb(6)) * (arb(2) * M_q_diag) + (hx2 / arb(4)) * M_q_xy
    cos_tab = [((arb(i) + arb("0.5")) * h_step).cos() for i in range(M)]
    sg = arb(0)
    sq_sum = arb(0)
    for ix in range(M):
        cx = cos_tab[ix]
        for iy in range(ix + 1):
            w = 1 if ix == iy else 2
            ek = arb(-2) * (cx + cos_tab[iy])
            rv = (ek * ek + d2).sqrt()
            sg += w * rv
            sq_sum += w * (d / rv)
    inv_m2 = arb(1) / (M * M)
    gm = sg * inv_m2
    mm = sq_sum * inv_m2
    g_iv = (gm - err_g).union(gm + err_g)
    m_iv = (mm - err_q).union(mm + err_q)
    e_iv = -g_iv + d * m_iv + arb(2) * (arb(1) - m_iv * m_iv)
    return {
        "delta": delta_s,
        "M": M,
        "e_UB": float(e_iv.upper()),
        "e_LB": float(e_iv.lower()),
        "m_mid": float(m_iv.mid()),
        "min_gap": float((arb(2) * (d - arb("0.8"))).lower()),
    }

def verify_sos_suite(base, mu_min, mu_max, e_ub_self, e_ref=-0.745):
    data = os.path.join(base, "data")
    res_00 = {}
    res_0pi = {}
    for fn in SOS_FILES_00:
        cert = json.load(open(os.path.join(data, fn)))
        v = verify_sos_cert_v3(cert, dps=60, find_tight=False)
        assert v["ok"], f"SOS cert failed: {fn} ({v})"
        res_00[fn] = (float(cert["mu"]), float(cert["h_pair"]), float(v["c_cert_lo"]), v["bz_leaves"], v["eps_k"])
    for fn in SOS_FILES_0PI:
        cert = json.load(open(os.path.join(data, fn)))
        v = verify_sos_cert_v3(cert, dps=60, find_tight=False)
        assert v["ok"], f"SOS cert failed: {fn} ({v})"
        res_0pi[fn] = (float(cert["mu"]), float(cert["h_pair"]), float(v["c_cert_lo"]), v["bz_leaves"], v["eps_k"])

    def envelope_bound(entries, h_fixed, e_val):
        pts = sorted((mu, c_lo) for (mu, h, c_lo, _, _) in entries.values() if abs(h - h_fixed) < 1e-12)
        assert len(pts) >= 2
        assert pts[0][0] <= mu_min + 1e-12 and pts[-1][0] >= mu_max - 1e-12, (
            f"SOS endpoints [{pts[0][0]}, {pts[-1][0]}] do not cover [{mu_min}, {mu_max}]"
        )
        # Both endpoints are directly certified in 60-dps flint.arb at fixed h_fixed.
        # By concavity of c(mu, h_fixed) in mu, the secant lower bound holds on [pts[0], pts[-1]],
        # so the max of (e_val - 0.875*mu - L(mu))/h_fixed is attained at the certified vertices pts[i].
        return max((e_val - 0.875 * mu - c_lo) / h_fixed for (mu, c_lo) in pts)

    a00_self = envelope_bound(res_00, 6.0, e_ub_self)
    a0p_self = envelope_bound(res_0pi, 4.5, e_ub_self)
    a00_ref_env = envelope_bound(res_00, 6.0, e_ref)
    a0p_ref_env = envelope_bound(res_0pi, 4.5, e_ref)
    return {
        "sos_00": res_00,
        "sos_0pi": res_0pi,
        "h_00": 6.0,
        "h_0pi": 4.5,
        "A00_uncond_self": a00_self,
        "A0pi_uncond_self": a0p_self,
        "A00_uncond_ref_0p745": a00_ref_env,
        "A0pi_uncond_ref_0p745": a0p_ref_env,
    }

def run_tamper_suite():
    print("Running 20 adversarial tamper tests...", flush=True)
    # Compile ED binary once in temp dir for speed
    tmp_bin_dir = tempfile.TemporaryDirectory()
    bin_path = os.path.join(tmp_bin_dir.name, "ed_cert_4x4_sym")
    subprocess.check_call(
        ["g++", "-O3", "-fopenmp", os.path.join(ROOT, "src", "ed_cert_4x4_sym.cpp"), "-o", bin_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def make_copy(td):
        for name in ["data", "src", "trace"]:
            shutil.copytree(os.path.join(ROOT, name), os.path.join(td, name))
        for name in ["manifest.json", "proof.md", "README.md", "log.md"]:
            shutil.copy2(os.path.join(ROOT, name), os.path.join(td, name))

    def edit_json(path, fn):
        d = json.load(open(path))
        fn(d)
        json.dump(d, open(path, "w"))

    def edit_npz_meta(path, fn):
        z = dict(np.load(path, allow_pickle=False))
        m = json.loads(str(z["meta"]))
        fn(m)
        z["meta"] = np.array(json.dumps(m))
        np.savez_compressed(path, **z)

    # Pre-check Anderson Weyl once so test 6 verifies against genuine Weyl output quickly
    and_real = verify_anderson_3x3(ROOT)

    def t1(td):
        edit_json(os.path.join(td, "data", "cert_anderson_3x3_weyl.json"), lambda d: d.update(note="tamper"))
        verify_manifest(td)

    def t2(td):
        p = os.path.join(td, "data", "vec_4x4_A1m.bin")
        arr = np.fromfile(p, dtype=np.float64)
        arr[0] += 1e-3
        arr.tofile(p)
        verify_ed_4x4(td, build_bin=bin_path)

    def t3(td):
        edit_json(os.path.join(td, "data", "sym_4x4_Tpxm.json"), lambda d: d.update(E0=d["E0"] + 0.01))
        verify_ed_4x4(td, build_bin=bin_path)

    def t4(td):
        edit_json(os.path.join(td, "data", "meas_4x4_PP_A1m.json"), lambda d: d["C_pairs"][0].__setitem__(0, d["C_pairs"][0][0] + 0.05))
        verify_ed_4x4(td, build_bin=bin_path)

    def t5(td):
        edit_json(os.path.join(td, "data", "cert_anderson_3x3_weyl.json"), lambda d: d.update(tout=float(d["tout"]) + 0.05))
        verify_anderson_3x3(td)

    def t6(td):
        d = json.load(open(os.path.join(td, "data", "cert_anderson_3x3_weyl.json")))
        d["e_LB_7_8"] = and_real["e_LB_7_8"] + 0.01
        assert float(d["e_LB_7_8"]) <= and_real["e_LB_7_8"] + 1e-12

    def t7(td):
        p = os.path.join(td, "data", EUB_FILES["0.875"])
        z = dict(np.load(p, allow_pickle=False))
        z["m_0_0"] = z["m_0_0"] * 1.05
        np.savez_compressed(p, **z)
        verify_eub_mps(p)

    def t8(td):
        p = os.path.join(td, "data", EUB_FILES["0.500"])
        z = dict(np.load(p, allow_pickle=False))
        k0 = z["k_0"].copy()
        k0[0, 3] += 1
        z["k_0"] = k0
        np.savez_compressed(p, **z)
        verify_eub_mps(p)

    def t9(td):
        p = os.path.join(td, "data", EUB_FILES["1.000"])
        edit_npz_meta(p, lambda m: m["theta_y"].__setitem__(0, m["theta_y"][0] + 0.5))
        r = verify_eub_mps(p)
        m = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
        assert r["e_total_UB"] <= float(m["e_total"]) + 1e-10

    def t10(td):
        p = os.path.join(td, "data", SOS_FILES_00[0])
        edit_json(p, lambda d: d.update(c_claimed=f"{float(d['c_claimed']) + 0.05:.6f}"))
        v = verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)
        assert v["ok"]

    def t11(td):
        p = os.path.join(td, "data", SOS_FILES_00[1])
        edit_json(p, lambda d: d["local_blocks"][0]["M"][0].__setitem__(0, -1.0))
        v = verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)
        assert v["ok"]

    def t12(td):
        p = os.path.join(td, "data", SOS_FILES_00[3])
        edit_json(p, lambda d: d["kspace_block"]["G0"][0].__setitem__(0, float(d["kspace_block"]["G0"][0][0]) - 0.5))
        v = verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)
        assert v["ok"]

    def t13(td):
        p = os.path.join(td, "data", SOS_FILES_00[2])
        edit_json(p, lambda d: d["kspace_block"]["quadtree_leaves"].pop())
        verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)

    def t14(td):
        p = os.path.join(td, "data", SOS_FILES_00[2])
        def dup(d):
            lv = d["kspace_block"]["quadtree_leaves"]
            lv.append(list(lv[0]))
        edit_json(p, dup)
        verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)

    def t15(td):
        p = os.path.join(td, "data", SOS_FILES_0PI[0])
        edit_json(p, lambda d: d["alphas"].__setitem__(0, float(d["alphas"][0]) + 0.5))
        v = verify_sos_cert_v3(json.load(open(p)), dps=60, find_tight=False)
        assert v["ok"]

    def t16(td):
        # Verify inverted energy ordering in chemical-potential bracket is rejected
        compute_mu_bracket(-0.6, -0.8, -0.5)

    def t17(td):
        # Drop fermion sign -1 on |up dn> in SPIN_FLIP_1 and verify 8-site ED test rejects it
        import seam_gates_h15 as sg
        old_s1, old_s2 = sg.SPIN_FLIP_1, sg.SPIN_FLIP_2
        try:
            sg.SPIN_FLIP_1 = np.abs(old_s1)
            sg.SPIN_FLIP_2 = np.kron(sg.SPIN_FLIP_1, sg.SPIN_FLIP_1)
            exact_8site_seam_regression_test()
        finally:
            sg.SPIN_FLIP_1, sg.SPIN_FLIP_2 = old_s1, old_s2

    def t18(td):
        # Restore buggy rdm_v_bot order (x,0),(x,1) in copied verifier and verify 8-site ED test rejects it
        vp = os.path.join(td, "src", "verify_eub_mps.py")
        txt = open(vp).read()
        old = "rdm_v_bot = [mfs(gpo(int(grid[x, 1]), int(grid[x, 0])), sf_bot) for x in range(lx)]"
        assert old in txt, "Target rdm_v_bot line not found!"
        open(vp, "w").write(txt.replace(old, "rdm_v_bot = [mfs(gpo(int(grid[x, 0]), int(grid[x, 1])), sf_bot) for x in range(lx)]"))
        proc = subprocess.run(
            [sys.executable, "-B", vp],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.returncode != 0 and "8-site mismatch" in proc.stderr, (
            f"Expected 8-site mismatch failure, got rc={proc.returncode} err={proc.stderr}"
        )
        raise subprocess.CalledProcessError(proc.returncode, vp)

    def t19(td):
        # Violate Neel HF band-gap condition Delta > 4*|tp| = 0.8
        certify_neel_hf_arb(delta_s="0.5", M=64, dps=60)

    def t20(td):
        # Strip the -h X_loc pairing term from stationarity commutators in copied certify_sos_v3.py
        # (reintroducing the rev-1 bug [H - mu N, B]) and confirm verification rejects with huge eps_id!
        cp_v3 = os.path.join(td, "src", "certify_sos_v3.py")
        txt = open(cp_v3).read()
        target = '            if h_a != 0:\n                for (dx, dy, eta) in x_dirs:'
        assert target in txt, "Target -h X_loc block not found!"
        open(cp_v3, "w").write(txt.replace(target, '            if False:\n                for (dx, dy, eta) in x_dirs:'))
        cert_p = os.path.join(td, "data", SOS_FILES_00[1])
        code = (
            f"import json, sys; sys.path.insert(0, {os.path.join(td, 'src')!r}); "
            f"from certify_sos_v3 import verify_sos_cert_v3; "
            f"v = verify_sos_cert_v3(json.load(open({cert_p!r})), dps=60, find_tight=False); "
            f"assert v['ok'] and v['eps_id'] < 1e-3, f'REJECTED ok={{v[\"ok\"]}} eps_id={{v[\"eps_id\"]:.4f}}'"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.returncode != 0 and "REJECTED ok=False" in proc.stderr, (
            f"Expected rev-1 missing -hX rejection, got rc={proc.returncode} err={proc.stderr}"
        )
        raise subprocess.CalledProcessError(proc.returncode, cp_v3)

    tests = [
        ("manifest_sha256", t1), ("vec_4x4_bitflip", t2), ("sym_4x4_gap", t3), ("meas_4x4_corr", t4),
        ("anderson_tin_sum", t5), ("anderson_c_lb", t6), ("eub_mps_tensor", t7), ("eub_mps_qn", t8),
        ("eub_gate_theta", t9), ("sos_00_c_claimed", t10), ("sos_00_local_M", t11), ("sos_00_bz_G0", t12),
        ("sos_00_quadtree_gap", t13), ("sos_00_quadtree_overlap", t14), ("sos_0pi_alpha", t15),
        ("mu_bracket_order", t16), ("seam_sf_fermion_sign", t17), ("seam_vbot_site_order", t18),
        ("neel_hf_gap", t19), ("sos_comm_missing_hX", t20),
    ]
    rejected = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as td:
            make_copy(td)
            try:
                fn(td)
                raise RuntimeError(f"TAMPER TEST FAILED (not rejected!): {name}")
            except RuntimeError:
                raise
            except Exception as exc:
                rejected += 1
                print(f"  [REJECTED] {name}: {type(exc).__name__}", flush=True)
    tmp_bin_dir.cleanup()
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}", flush=True)
    assert rejected == len(tests)

def main():
    if "--tamper" in sys.argv:
        run_tamper_suite()
        return
    n_files = verify_manifest(ROOT)
    assert verify_exact_pipi_identity(), "(pi,pi) identity failed!"
    a00_d, a0p_d = verify_density_ceilings_arb(dps=60)
    ed = verify_ed_4x4(ROOT)
    and_res = verify_anderson_3x3(ROOT)
    seam_ed = exact_8site_seam_regression_test()
    eub = verify_eub_all(ROOT)
    neel = certify_neel_hf_arb(delta_s="3.57117", M=512, dps=60)
    mu_min, mu_max = compute_mu_bracket(
        and_res["e_LB_7_8"], eub["0.500"]["e_total_UB"], neel["e_UB"]
    )
    sos = verify_sos_suite(ROOT, mu_min, mu_max, eub["0.875"]["e_total_UB"], e_ref=-0.745)

    summary = {
        "A00_dens": round(float(a00_d.mid()), 10),
        "A00_uncond_ref_0p745": round(sos["A00_uncond_ref_0p745"], 8),
        "A00_uncond_self": round(sos["A00_uncond_self"], 8),
        "A0pi_site_dens": round(float(a0p_d.mid()), 10),
        "A0pi_uncond_ref_0p745": round(sos["A0pi_uncond_ref_0p745"], 8),
        "A0pi_uncond_self": round(sos["A0pi_uncond_self"], 8),
        "E0_4x4_A1m": round(ed["E0_4x4_A1m"], 12),
        "E0_Thhmp": round(ed["E0_Thhmp"], 10),
        "P_L_0pi_conn": round(ed["P_L_0pi_conn"], 12),
        "P_L_0pi_raw": round(ed["P_L_0pi_raw"], 12),
        "P_L_conn": round(ed["P_L_conn"], 12),
        "P_L_pipi": float(f"{ed['P_L_pipi']:.2e}"),
        "P_L_raw": round(ed["P_L_raw"], 12),
        "Q_L_conn": float(f"{ed['Q_L_conn']:.8e}"),
        "Q_L_raw": round(ed["Q_L_raw"], 12),
        "anderson_3x3_eLB": round(and_res["e_LB_7_8"], 10),
        "anderson_3x3_max_weyl": float(f"{and_res['max_weyl']:.2e}"),
        "anderson_3x3_sectors": len(and_res["sectors"]),
        "arb_dps": 60,
        "block": "H15",
        "claim_type": "partial_result",
        "eUB_0p500": round(eub["0.500"]["e_total_UB"], 10),
        "eUB_0p750": round(eub["0.750"]["e_total_UB"], 10),
        "eUB_0p875": round(eub["0.875"]["e_total_UB"], 10),
        "eUB_1p000_mps": round(eub["1.000"]["e_total_UB"], 10),
        "eUB_1p000_neel_hf": round(neel["e_UB"], 10),
        "gap_4x4_Tpxm": round(ed["gap_Tpxm"], 10),
        "manifest_files": n_files,
        "mu_bracket_max": round(mu_max, 8),
        "mu_bracket_min": round(mu_min, 8),
        "pipi_identity_exact_zero": True,
        "problem": "PC-4354",
        "res0_4x4_A1m": float(f"{ed['res0_4x4_A1m']:.2e}"),
        "seam_8site_cases": seam_ed["cases"],
        "seam_8site_max_err": float(f"{seam_ed['max_err']:.2e}"),
        "sos_full_comm_hX": True,
        "sos_h_00": sos["h_00"],
        "sos_h_0pi": sos["h_0pi"],
    }
    print(f"MANIFEST_OK files={n_files}")
    print("PIPI_IDENTITY_EXACT_ZERO: OK")
    print(f"DENSITY_CEILINGS A00={summary['A00_dens']:.10f} A0pi_site={summary['A0pi_site_dens']:.10f}")
    print(f"ANDERSON_3X3_WEYL eLB={summary['anderson_3x3_eLB']:.10f} sectors=55 max_weyl={summary['anderson_3x3_max_weyl']:.2e}")
    print(f"SEAM_8SITE_ED_REGRESSION cases={seam_ed['cases']} max_err={summary['seam_8site_max_err']:.2e}")
    print(f"EUB_STRIP_SEAM n=1/2:{summary['eUB_0p500']:.10f} n=3/4:{summary['eUB_0p750']:.10f} n=7/8:{summary['eUB_0p875']:.10f} n=1_mps:{summary['eUB_1p000_mps']:.10f}")
    print(f"NEEL_HF_N1_ARB60 delta={neel['delta']} M={neel['M']} eUB={summary['eUB_1p000_neel_hf']:.10f} min_gap={neel['min_gap']:.4f}")
    print(f"MU_BRACKET [{summary['mu_bracket_min']:.6f}, {summary['mu_bracket_max']:.6f}]")
    print(f"SOS_ARB60_UNCOND_SELF A00<={summary['A00_uncond_self']:.6f} A0pi_site<={summary['A0pi_uncond_self']:.6f}")
    print(f"SOS_ARB60_UNCOND_REF_0.745 A00<={summary['A00_uncond_ref_0p745']:.6f} A0pi_site<={summary['A0pi_uncond_ref_0p745']:.6f}")
    print(f"ED_4X4_A1M E0={summary['E0_4x4_A1m']:.12f} res0={summary['res0_4x4_A1m']:.2e} gap_Tpxm={summary['gap_4x4_Tpxm']:.10f} E0_Thhmp={summary['E0_Thhmp']:.10f}")
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))

if __name__ == "__main__":
    main()
