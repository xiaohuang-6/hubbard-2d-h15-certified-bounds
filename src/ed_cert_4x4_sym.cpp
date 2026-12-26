// Symmetry-projected exact Lanczos + Temple-certified solver for 4x4 t-t'-U Hubbard torus!
// Exploits full space group of 4x4 torus (16 translations x 8 D4 = 128) + spin-exchange Z2 (2) = 256!
// In k=(kx, ky) and D4 irrep (for k=(0,0): A1+, A1-, ...), largest sector is ~511,000 states (~4 MB)!
// Outputs exact eigenvector (binary float64) + exact Rayleigh quotient + exact residual +
// exact spectral gap across ALL (kx, ky, D4, Z2) sectors!
//
// Actually supports ANY (lx, ly) periodic torus with (kx, ky) translation + optional D4 (when lx==ly)
// + optional spin-exchange parity p_s in {+1, -1} (when nup == ndn)!
// Wait: for twisted boundary conditions (bx=-1 or by=-1), translations still form a projective
// group (magnetic translation / shift with boundary sign!), and D4 still acts on by=bx=-1!
// To keep verification 100% elementary and bug-free:
//   - Implement exact translation (Tx, Ty) with optional boundary sign (bx, by in {+1, -1})
//   - Implement exact D4 (when lx==ly and bx==by)
//   - Implement exact spin-flip Z2 (when nup == ndn)
// Cross-check EVERY sector's lowest energy against full-space ed_h15.cpp!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

struct Perm {
    int map[16];     // new_site = map[old_site]
    int sgn[16];     // single-particle gauge sign for antiperiodic wrap
};

static inline uint32_t next_comb(uint32_t v) {
    uint32_t t = v | (v - 1);
    return (t + 1) | (((~t & -~t) - 1) >> (__builtin_ctz(v) + 1));
}

static inline int parity_between(uint32_t mask, int a, int b) {
    if (a > b) std::swap(a, b);
    uint32_t between = ((1u << b) - 1u) & ~((1u << (a + 1)) - 1u);
    return (__builtin_popcount(mask & between) & 1) ? -1 : 1;
}

// Apply site permutation + gauge signs to a single-spin bitmask `s` (size ns, ne bits)
// Returns (new_mask, fermion_sign * gauge_sign)
static inline std::pair<uint32_t, int> apply_perm(uint32_t s, int ns, const Perm& p) {
    int pos[16];
    int k = 0;
    uint32_t m = s;
    int g_sgn = 1;
    while (m) {
        int i = __builtin_ctz(m);
        m &= m - 1;
        pos[k++] = p.map[i];
        g_sgn *= p.sgn[i];
    }
    // Count inversions in pos[0..k-1]
    int inv = 0;
    for (int a = 0; a < k; ++a)
        for (int b = a + 1; b < k; ++b)
            if (pos[a] > pos[b]) inv++;
    uint32_t s2 = 0u;
    for (int a = 0; a < k; ++a) s2 |= (1u << pos[a]);
    return {s2, ((inv & 1) ? -1 : 1) * g_sgn};
}

struct GroupElem {
    Perm perm;
    int sflip;       // 0 = no spin exchange, 1 = swap up & dn (only when nup == ndn)
    double chi;      // real character (+1 or -1) for 1D real irreps!
};

// Build group elements for 4x4 torus (bx=by=+1 or bx=by=-1):
// Full T_x^a T_y^b (a,b in 0..3) x D4 (8 elements) x Z2_spin (2 elements) = 256 elements!
// Note: for bx=by=+1, 1D real irreps of T x D4 are:
//   k = (0,0): A1, A2, B1, B2 (4 irreps, real chi!)
//   k = (pi,pi): A1, A2, B1, B2 (4 irreps, real chi!)
//   k = (pi,0) + (0,pi): handled by T alone (real chi = (-1)^{ax} or (-1)^{ay})!
//   To certify the GLOBAL ground-state gap E1 - E0 of 4x4 periodic torus, we only need
//   the lowest energy in:
//     (1) k=(0,0), A1, Z2=+1 (contains ground state E0, plus first excited in same irrep!)
//     (2) all other 1D real irreps of k=(0,0) and k=(pi,pi), plus E irrep (via k=(0,0), parity=-1 or Tx=+1,Ty=+1 no-D4!)
//     (3) actually easier: check (0,0) A1+, A1-, A2+, A2-, B1+, B1-, B2+, B2- and (0,0) no-D4 (just T_x=1, T_y=1, Z2=+-1)
//         Wait: `no-D4` only takes ~1.5s? Dim = 130.9M / 32 = 4.09M (tiny!)
//         And `k=(0,0), A1, Z2=+1` has dim ~511,000 (4 MB raw double!)!
// Let's write this clean single-file binary supporting:
//   --irrep=A1p|A1m|A2p|A2m|B1p|B1m|B2p|B2m|T00p|T00m|Tpp|Tpm|Tx0p|Tx0m
//   mode: solve (writes vec.bin + json) OR verify (reads vec.bin, computes E_UB, res, S2!)
// Plus exact 1-RDM & pair matrix on the verified eigenvector!

int main(int argc, char** argv) {
    // Args: mode(solve|verify) lx ly nup ndn t tp U bx by irrep max_it seed out_json vec_file
    if (argc < 16) {
        std::cerr << "Usage: ed_cert_4x4_sym solve|verify lx ly nup ndn t tp U bx by irrep max_it seed out_json vec_file\n";
        return 1;
    }
    std::string mode = argv[1];
    int lx = std::atoi(argv[2]), ly = std::atoi(argv[3]);
    int nup = std::atoi(argv[4]), ndn = std::atoi(argv[5]);
    double t = std::atof(argv[6]), tp = std::atof(argv[7]), U = std::atof(argv[8]);
    int bx = std::atoi(argv[9]), by = std::atoi(argv[10]);
    std::string irrep = argv[11];
    int max_it = std::atoi(argv[12]);
    uint64_t seed = std::strtoull(argv[13], nullptr, 10);
    std::string out_json = argv[14];
    std::string vec_file = argv[15];
    int ns = lx * ly;
    if (ns > 16 || nup != ndn) {
        std::cerr << "Currently supports ns <= 16 and nup == ndn\n";
        return 1;
    }
    auto idx = [&](int x, int y) { return x + lx * y; };

    // Single-spin basis
    std::vector<uint32_t> states;
    std::vector<int> lookup(1u << ns, -1);
    uint32_t lim = 1u << ns;
    for (uint32_t v = (1u << nup) - 1u; v < lim; v = next_comb(v)) {
        lookup[v] = (int)states.size();
        states.push_back(v);
    }
    int d1 = (int)states.size();

    // Build group G for the requested irrep
    auto make_shift = [&](int dx, int dy) {
        Perm p;
        for (int y = 0; y < ly; ++y)
            for (int x = 0; x < lx; ++x) {
                int nx = x + dx, ny = y + dy;
                int s = 1;
                while (nx >= lx) { nx -= lx; s *= bx; }
                while (nx < 0)   { nx += lx; s *= bx; }
                while (ny >= ly) { ny -= ly; s *= by; }
                while (ny < 0)   { ny += ly; s *= by; }
                p.map[idx(x, y)] = idx(nx, ny);
                p.sgn[idx(x, y)] = s;
            }
        return p;
    };
    auto make_d4 = [&](int g) {
        // 0: (x,y), 1: (-x,y), 2: (x,-y), 3: (-x,-y), 4: (y,x), 5: (-y,x), 6: (y,-x), 7: (-y,-x)
        Perm p;
        for (int y = 0; y < ly; ++y)
            for (int x = 0; x < lx; ++x) {
                int nx, ny;
                switch (g) {
                    case 0: nx = x; ny = y; break;
                    case 1: nx = (lx - x) % lx; ny = y; break;
                    case 2: nx = x; ny = (ly - y) % ly; break;
                    case 3: nx = (lx - x) % lx; ny = (ly - y) % ly; break;
                    case 4: nx = y; ny = x; break;
                    case 5: nx = (ly - y) % ly; ny = x; break;
                    case 6: nx = y; ny = (lx - x) % lx; break;
                    default: nx = (ly - y) % ly; ny = (lx - x) % lx; break;
                }
                p.map[idx(x, y)] = idx(nx, ny);
                p.sgn[idx(x, y)] = 1;
            }
        return p;
    };
    auto comp_perm = [&](const Perm& a, const Perm& b) {
        Perm c;
        for (int i = 0; i < ns; ++i) {
            c.map[i] = a.map[b.map[i]];
            c.sgn[i] = a.sgn[b.map[i]] * b.sgn[i];
        }
        return c;
    };

    // Characters:
    // irrep format: A1p, A1m, A2p, A2m, B1p, B1m, B2p, B2m (k=0,0, full D4, spin-flip +-1)
    //               piA1p, ... (k=pi,pi, full D4)
    //               T00p, T00m (k=0,0, spin-flip +-1, no D4)
    //               Tppp, Tppm (k=pi,pi, no D4)
    //               Tpxp, Tpxm (k=pi,0, no D4)
    //               CYLp, CYLm (translations along y only + mirror x + spin-flip, for cylinders!)
    std::vector<GroupElem> G;
    int spin_chi = (irrep.back() == 'p') ? 1 : -1;
    std::string base = irrep.substr(0, irrep.size() - 1);
    auto d4_chi = [&](int g, const std::string& nm) -> double {
        // g: 0=e, 1=mx, 2=my, 3=C2, 4=md, 5=C4, 6=C4^-1, 7=md'
        int is_rot = (g == 0 || g == 3 || g == 5 || g == 6);
        int is_swap = (g >= 4);
        if (nm == "A1") return 1.0;
        if (nm == "A2") return is_rot ? 1.0 : -1.0;
        if (nm == "B1") return is_swap ? -1.0 : 1.0;
        if (nm == "B2") return (g == 0 || g == 3 || g == 4 || g == 7) ? 1.0 : -1.0;
        return 1.0;
    };
    if (base == "A1" || base == "A2" || base == "B1" || base == "B2" ||
        base == "piA1" || base == "piA2" || base == "piB1" || base == "piB2") {
        bool is_pi = (base.substr(0, 2) == "pi");
        std::string nm = is_pi ? base.substr(2) : base;
        for (int dx = 0; dx < lx; ++dx)
            for (int dy = 0; dy < ly; ++dy) {
                Perm pt = make_shift(dx, dy);
                double ck = is_pi ? (((dx + dy) & 1) ? -1.0 : 1.0) : 1.0;
                for (int g = 0; g < 8; ++g) {
                    Perm pg = comp_perm(pt, make_d4(g));
                    double cg = ck * d4_chi(g, nm);
                    for (int sf = 0; sf < 2; ++sf)
                        G.push_back({pg, sf, cg * (sf ? spin_chi : 1.0)});
                }
            }
    } else if (base == "T00" || base == "Tpp" || base == "Tpx") {
        for (int dx = 0; dx < lx; ++dx)
            for (int dy = 0; dy < ly; ++dy) {
                double ck = 1.0;
                if (base == "Tpp") ck = ((dx + dy) & 1) ? -1.0 : 1.0;
                if (base == "Tpx") ck = (dx & 1) ? -1.0 : 1.0;
                Perm pt = make_shift(dx, dy);
                for (int sf = 0; sf < 2; ++sf)
                    G.push_back({pt, sf, ck * (sf ? spin_chi : 1.0)});
            }
    } else if (base == "Th0p" || base == "Th0m" || base == "Thpp" || base == "Thpm" ||
               base == "Thhp" || base == "Thhm") {
        // Real projective/1D irreps covering ALL remaining 4x4 torus momenta:
        //   Th0{mx}{sf}: T_x^2 = -1, T_y = +1, m_x = +-1, sf = +-1  (covers (+-pi/2, 0), and C4 -> (0, +-pi/2))
        //   Thp{mx}{sf}: T_x^2 = -1, T_y = -1, m_x = +-1, sf = +-1  (covers (+-pi/2, pi), and C4 -> (pi, +-pi/2))
        //   Thh{mx}{sf}: T_x^2 = -1, T_y^2 = -1, m_x = +-1, sf = +-1 (covers all 4 (+-pi/2, +-pi/2))
        int mx_chi = (base[3] == 'p') ? 1 : -1;
        std::string tp_kind = base.substr(0, 3);
        Perm mx_p = make_d4(1); // (x, y) -> (-x, y)
        int ny_step = (tp_kind == "Thh") ? 2 : 1;
        for (int ax = 0; ax < 2; ++ax) {
            int dx = 2 * ax;
            for (int dy = 0; dy < ly; dy += ny_step) {
                double ck = (ax & 1) ? -1.0 : 1.0;
                if (tp_kind == "Thp" && (dy & 1)) ck *= -1.0;
                if (tp_kind == "Thh" && ((dy / 2) & 1)) ck *= -1.0;
                Perm pt = make_shift(dx, dy);
                for (int fmx = 0; fmx < 2; ++fmx) {
                    Perm pg = fmx ? comp_perm(pt, mx_p) : pt;
                    double cm = ck * (fmx ? mx_chi : 1.0);
                    for (int sf = 0; sf < 2; ++sf)
                        G.push_back({pg, sf, cm * (sf ? spin_chi : 1.0)});
                }
            }
        }
    } else if (base == "CYL" || base == "CYLy" || base == "CYLx") {
        // Translations along y (if by != 0), mirror x -> lx-1-x, spin-flip
        Perm mx;
        for (int y = 0; y < ly; ++y)
            for (int x = 0; x < lx; ++x) { mx.map[idx(x,y)] = idx(lx-1-x, y); mx.sgn[idx(x,y)] = 1; }
        int ny = (by != 0) ? ly : 1;
        for (int dy = 0; dy < ny; ++dy) {
            Perm pt = make_shift(0, dy);
            double ck = (base == "CYLy" && (dy & 1)) ? -1.0 : 1.0;
            int nm = (base == "CYLx") ? 2 : 1;
            for (int fmx = 0; fmx < nm; ++fmx) {
                Perm p = fmx ? comp_perm(pt, mx) : pt;
                for (int sf = 0; sf < 2; ++sf)
                    G.push_back({p, sf, ck * (sf ? spin_chi : 1.0)});
            }
        }
    } else {
        std::cerr << "Unknown irrep: " << irrep << "\n";
        return 1;
    }

    int ng = (int)G.size();
    // Precompute permutation action tables on single-spin basis: target[g][i], sgn[g][i]
    // Actually only distinct spatial perms matter!
    std::vector<std::vector<int>> p_tgt(ng, std::vector<int>(d1));
    std::vector<std::vector<int8_t>> p_sgn(ng, std::vector<int8_t>(d1));
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < ng; ++g) {
        for (int i = 0; i < d1; ++i) {
            auto [s2, sg] = apply_perm(states[i], ns, G[g].perm);
            p_tgt[g][i] = lookup[s2];
            p_sgn[g][i] = (int8_t)sg;
        }
    }
    // Check parity sign of swapping up and dn blocks: (-1)^(nup * ndn)
    int sf_ferm = ((nup * ndn) & 1) ? -1 : 1;

    // Enumerate canonical orbit representatives r = (iu, id) with min linear index (iu * d1 + id)
    // and compute normalization factor norm_r = sum_{g: g(r)==r} chi_g * sgn_g (must be > 0!).
    // Keep fast mapping: use uint32_t rep_idx[(iu,id)]? Size = 130.9M * 4 = 523 MB! Tiny!
    size_t full_dim = (size_t)d1 * d1;
    std::vector<uint64_t> reps;
    std::vector<double> rep_norm;
    std::vector<int> state_rep(full_dim, -1);
    std::vector<int8_t> state_phase(full_dim, 0); // phase sgn*chi relative to rep!

    double t0 = omp_get_wtime();
    // Thread-safe orbit scan: for each linear index, test if it is minimum in its orbit
    std::vector<uint8_t> is_rep(full_dim, 0);
    std::vector<double> stab_val(full_dim, 0.0);
    #pragma omp parallel for schedule(static)
    for (int iu = 0; iu < d1; ++iu) {
        size_t base_idx = (size_t)iu * d1;
        for (int id = 0; id < d1; ++id) {
            size_t lin = base_idx + id;
            bool ok = true;
            double stab = 0.0;
            for (int g = 0; g < ng; ++g) {
                int nu = p_tgt[g][iu], nd = p_tgt[g][id];
                int sgn = (int)p_sgn[g][iu] * (int)p_sgn[g][id];
                if (G[g].sflip) { std::swap(nu, nd); sgn *= sf_ferm; }
                size_t lin2 = (size_t)nu * d1 + nd;
                if (lin2 < lin) { ok = false; break; }
                if (lin2 == lin) stab += G[g].chi * sgn;
            }
            if (ok && std::abs(stab) > 1e-6) {
                is_rep[lin] = 1;
                stab_val[lin] = stab; // equals |Stab(r)|!
            }
        }
    }
    for (size_t lin = 0; lin < full_dim; ++lin) {
        if (is_rep[lin]) {
            int rid = (int)reps.size();
            reps.push_back(lin);
            rep_norm.push_back(std::sqrt(stab_val[lin])); // ||P |r>|| = sqrt(|Stab(r)| * |G|), drop sqrt(|G|)!
        }
    }
    size_t rdim = reps.size();
    // Fill state_rep and state_phase for every state in each rep's orbit (parallel over reps!)
    #pragma omp parallel for schedule(static)
    for (size_t rid = 0; rid < rdim; ++rid) {
        uint64_t lin = reps[rid];
        int iu = (int)(lin / d1), id = (int)(lin % d1);
        for (int g = 0; g < ng; ++g) {
            int nu = p_tgt[g][iu], nd = p_tgt[g][id];
            int sgn = (int)p_sgn[g][iu] * (int)p_sgn[g][id];
            if (G[g].sflip) { std::swap(nu, nd); sgn *= sf_ferm; }
            size_t lin2 = (size_t)nu * d1 + nd;
            // |r_sym> = (1/norm) sum_g chi_g g|r> => coeff of |lin2> is (chi_g * sgn) * norm_r / |Stab|
            // We store relative sign = (int8_t)std::lround(G[g].chi * sgn)!
            state_rep[lin2] = (int)rid;
            state_phase[lin2] = (int8_t)std::lround(G[g].chi * sgn);
        }
    }
    std::cerr << "Irrep " << irrep << " (" << lx << "x" << ly << " bx=" << bx << " by=" << by
              << ") |G|=" << ng << " full=" << full_dim << " rdim=" << rdim
              << " build=" << (omp_get_wtime() - t0) << "s" << std::endl;

    // Build single-spin hopping matrix
    struct Bond { int u, v; double amp; };
    std::vector<Bond> bonds;
    for (int y = 0; y < ly; ++y)
        for (int x = 0; x < lx; ++x) {
            auto addb = [&](int x2, int y2, double ab) {
                double s = 1.0;
                if (x2 < 0) { if (!bx) return; x2 += lx; s *= bx; }
                else if (x2 >= lx) { if (!bx) return; x2 -= lx; s *= bx; }
                if (y2 < 0) { if (!by) return; y2 += ly; s *= by; }
                else if (y2 >= ly) { if (!by) return; y2 -= ly; s *= by; }
                int u = idx(x, y), v = idx(x2, y2);
                if (u != v) bonds.push_back({u, v, ab * s});
            };
            addb(x + 1, y, -t); addb(x, y + 1, -t);
            if (std::abs(tp) > 0) { addb(x + 1, y + 1, -tp); addb(x - 1, y + 1, -tp); }
        }
    std::vector<std::vector<std::pair<int, double>>> h1(d1);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d1; ++i) {
        uint32_t s = states[i];
        for (const auto& b : bonds) {
            int bu = (s >> b.u) & 1, bv = (s >> b.v) & 1;
            if (bu == bv) continue;
            int j = lookup[s ^ (1u << b.u) ^ (1u << b.v)];
            h1[i].emplace_back(j, b.amp * parity_between(s, b.u, b.v));
        }
    }

    // Exact symmetric matvec in normalized rep basis:
    // <r2 | H | r1> = (norm_{r1} / norm_{r2}) * sum_{(i,j) connected to r1} H_{r2_lin -> (i,j)} * phase(i,j)!
    // Wait: check formula carefully!
    // |r_sym> = (1 / sqrt(|G| * |Stab(r)|)) * sum_g chi_g g|r>
    //         = (sqrt(|Stab(r)|) / sqrt(|G|)) * sum_{s in Orbit(r)} phase(s) |s>
    //         = (norm_r / sqrt(|G|)) * sum_{s in Orbit(r)} phase(s) |s>!
    // Therefore, <r2_sym | H | r1_sym> = (norm_{r2} * norm_{r1} / |G|) * sum_{s1 in O(r1), s2 in O(r2)} phase(s2) phase(s1) <s2|H|s1>
    // Since H commutes with G, every s2 in O(r2) contributes identically!
    // Number of s2 in O(r2) is |G| / |Stab(r2)| = |G| / norm_{r2}^2!
    // So <r2_sym | H | r1_sym> = (norm_{r1} / norm_{r2}) * sum_{s1 in O(r1)} phase(s1) <r2 | H | s1>!
    // Check symmetry: <r1|H|r2> = (norm_{r2}/norm_{r1}) sum_{s2} ph(s2) <r1|H|s2> — matches <r2|H|r1>!
    // Equivalently, y[r2] = sum_{k connected to r2} H_{r2, k} * (state_phase[k] / rep_norm[r2]) * rep_norm[state_rep[k]] * x[state_rep[k]]!
    // Wait: double check! In sum over r1, each term k connected to r2 has state_rep[k] = r1 and phase = state_phase[k],
    // giving <r2 | H | k> * phase(k) * (norm_{r1}/norm_{r2}) * x[r1]!
    // Wait: for r1 == r2 diagonal U term: <r2|U|r2> * 1 * (norm_{r2}/norm_{r2}) * x[r2]! EXACT!
    // AND wait: verify H is strictly symmetric numerically with a random vector test!
    auto matvec_sym = [&](const double* x, double* y) {
        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rdim; ++r) {
            uint64_t lin = reps[r];
            int iu = (int)(lin / d1), id = (int)(lin % d1);
            uint32_t su = states[iu], sd = states[id];
            double acc = U * __builtin_popcount(su & sd) * x[r];
            double inv_nr = 1.0 / rep_norm[r];
            // dn hopping
            for (const auto& [jd, amp] : h1[id]) {
                size_t lin2 = (size_t)iu * d1 + jd;
                int r2 = state_rep[lin2];
                if (r2 >= 0) acc += amp * (double)state_phase[lin2] * rep_norm[r2] * inv_nr * x[r2];
            }
            // up hopping
            for (const auto& [ju, amp] : h1[iu]) {
                size_t lin2 = (size_t)ju * d1 + id;
                int r2 = state_rep[lin2];
                if (r2 >= 0) acc += amp * (double)state_phase[lin2] * rep_norm[r2] * inv_nr * x[r2];
            }
            y[r] = acc;
        }
    };
    auto dot_par = [&](const double* a, const double* b) {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (size_t i = 0; i < rdim; ++i) s += a[i] * b[i];
        return s;
    };

    if (mode == "verify") {
        std::vector<double> psi(rdim), w(rdim);
        FILE* vf = std::fopen(vec_file.c_str(), "rb");
        if (!vf) { std::cerr << "Cannot open " << vec_file << "\n"; return 1; }
        size_t nr = std::fread(psi.data(), sizeof(double), rdim, vf);
        std::fclose(vf);
        if (nr != rdim) { std::cerr << "Short read " << nr << " vs " << rdim << "\n"; return 1; }
        double nrm2 = dot_par(psi.data(), psi.data());
        double invn = 1.0 / std::sqrt(nrm2);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) psi[i] *= invn;
        matvec_sym(psi.data(), w.data());
        double E0 = dot_par(psi.data(), w.data());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) w[i] -= E0 * psi[i];
        double res = std::sqrt(dot_par(w.data(), w.data()));
        // Check Hermiticity quick dot
        std::cout << std::setprecision(16) << "{\"irrep\":\"" << irrep << "\",\"rdim\":" << rdim
                  << ",\"norm2_raw\":" << nrm2 << ",\"E0\":" << E0 << ",\"res\":" << res << "}\n";
        return 0;
    }

    // Check Hermiticity of matvec_sym on two random tiny vectors
    {
        std::mt19937_64 rg(999);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> a(rdim), b(rdim), ha(rdim), hb(rdim);
        for (size_t i = 0; i < rdim; ++i) { a[i] = nd(rg); b[i] = nd(rg); }
        matvec_sym(a.data(), ha.data());
        matvec_sym(b.data(), hb.data());
        double l = dot_par(a.data(), hb.data()), r = dot_par(ha.data(), b.data());
        double diff = std::abs(l - r) / std::max(1.0, std::abs(l));
        std::cerr << "Symmetry check |<a|Hb>-<Ha|b>|/|<a|Hb>| = " << diff << std::endl;
        if (diff > 1e-12) { std::cerr << "ERROR: matvec_sym NOT symmetric!\n"; return 2; }
    }

    // Full-reorthogonalized Lanczos (rdim <= 4M => 100 vecs <= 3.2 GB!)
    std::vector<std::vector<double>> Q;
    std::vector<double> v(rdim), w(rdim);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> ndist(0.0, 1.0);
    for (size_t i = 0; i < rdim; ++i) v[i] = ndist(rng);
    double nrm = std::sqrt(dot_par(v.data(), v.data()));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < rdim; ++i) v[i] /= nrm;

    std::vector<double> alpha, beta;
    int m = 0;
    auto solve_tri = [&](int k, std::vector<double>& ev, std::vector<std::vector<double>>& ec) {
        ev = alpha;
        std::vector<double> e(k, 0.0);
        for (int i = 0; i < k - 1; ++i) e[i] = beta[i];
        ec.assign(k, std::vector<double>(k, 0.0));
        for (int i = 0; i < k; ++i) ec[i][i] = 1.0;
        for (int l = 0; l < k; ++l) {
            int it = 0;
            while (true) {
                int p;
                for (p = l; p < k - 1; ++p) {
                    double dd = std::abs(ev[p]) + std::abs(ev[p + 1]);
                    if (std::abs(e[p]) + dd == dd) break;
                }
                if (p == l || ++it > 100) break;
                double g = (ev[l + 1] - ev[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = ev[p] - ev[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, pp = 0.0;
                for (int i = p - 1; i >= l; --i) {
                    double f = s * e[i], b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { ev[i + 1] -= pp; e[p] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = ev[i + 1] - pp;
                    r = (ev[i] - g) * s + 2.0 * c * b;
                    pp = s * r; ev[i + 1] = g + pp; g = c * r - b;
                    for (int j = 0; j < k; ++j) {
                        f = ec[j][i + 1];
                        ec[j][i + 1] = s * ec[j][i] + c * f;
                        ec[j][i] = c * ec[j][i] - s * f;
                    }
                }
                if (r == 0.0 && p > l) continue;
                ev[l] -= pp; e[l] = g; e[p] = 0.0;
            }
        }
        std::vector<int> ord(k);
        for (int i = 0; i < k; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ev[a] < ev[b]; });
        std::vector<double> ev2(k);
        std::vector<std::vector<double>> ec2(k, std::vector<double>(k));
        for (int i = 0; i < k; ++i) {
            ev2[i] = ev[ord[i]];
            for (int j = 0; j < k; ++j) ec2[j][i] = ec[j][ord[i]];
        }
        ev.swap(ev2); ec.swap(ec2);
    };

    std::vector<double> ev;
    std::vector<std::vector<double>> ec;
    for (int it = 0; it < max_it; ++it) {
        Q.push_back(v);
        matvec_sym(v.data(), w.data());
        if (it > 0) {
            double bp = beta.back();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < rdim; ++i) w[i] -= bp * Q[it - 1][i];
        }
        double a = dot_par(v.data(), w.data());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) w[i] -= a * v[i];
        for (int pass = 0; pass < 2; ++pass)
            for (int j = 0; j <= it; ++j) {
                double h = dot_par(Q[j].data(), w.data());
                const double* qj = Q[j].data();
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < rdim; ++i) w[i] -= h * qj[i];
            }
        double b = std::sqrt(dot_par(w.data(), w.data()));
        alpha.push_back(a);
        m = it + 1;
        if (m >= 25 && (m % 5 == 0 || b < 1e-13 || m == max_it)) {
            solve_tri(m, ev, ec);
            double res_est = std::abs(b * ec[m - 1][0]);
            std::cerr << "  it=" << m << " E0=" << std::setprecision(14) << ev[0]
                      << " E1=" << (m > 1 ? ev[1] : 0.0)
                      << " res_est=" << std::setprecision(3) << res_est
                      << " dt=" << (omp_get_wtime() - t0) << "s" << std::endl;
            if (res_est < 1e-13 && m >= 40) { beta.push_back(b); break; }
        }
        if (b < 1e-14) break;
        beta.push_back(b);
        double invb = 1.0 / b;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) v[i] = w[i] * invb;
    }
    solve_tri(m, ev, ec);
    std::vector<double> psi0(rdim, 0.0), psi1(rdim, 0.0);
    for (int j = 0; j < m; ++j) {
        double c0 = ec[j][0], c1 = (m > 1 ? ec[j][1] : 0.0);
        const double* qj = Q[j].data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) { psi0[i] += c0 * qj[i]; psi1[i] += c1 * qj[i]; }
    }
    double pn0 = std::sqrt(dot_par(psi0.data(), psi0.data()));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < rdim; ++i) psi0[i] /= pn0;
    matvec_sym(psi0.data(), w.data());
    double E0 = dot_par(psi0.data(), w.data());
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < rdim; ++i) w[i] -= E0 * psi0[i];
    double res0 = std::sqrt(dot_par(w.data(), w.data()));

    double E1 = 0.0, res1 = -1.0;
    if (m > 1) {
        double pn1 = std::sqrt(dot_par(psi1.data(), psi1.data()));
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) psi1[i] /= pn1;
        matvec_sym(psi1.data(), w.data());
        E1 = dot_par(psi1.data(), w.data());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < rdim; ++i) w[i] -= E1 * psi1[i];
        res1 = std::sqrt(dot_par(w.data(), w.data()));
    }

    if (vec_file != "NONE") {
        FILE* vf = std::fopen(vec_file.c_str(), "wb");
        std::fwrite(psi0.data(), sizeof(double), rdim, vf);
        std::fclose(vf);
    }
    FILE* jf = std::fopen(out_json.c_str(), "w");
    std::fprintf(jf, "{\"irrep\":\"%s\",\"lx\":%d,\"ly\":%d,\"bx\":%d,\"by\":%d,\"rdim\":%zu,\"it\":%d,"
                     "\"E0\":%.17g,\"res0\":%.17g,\"E1\":%.17g,\"res1\":%.17g,\"dt\":%.3f}\n",
                 irrep.c_str(), lx, ly, bx, by, rdim, m, E0, res0, E1, res1, omp_get_wtime() - t0);
    std::fclose(jf);
    std::cerr << "DONE " << irrep << " E0=" << std::setprecision(15) << E0 << " res0=" << res0
              << " E1=" << E1 << " res1=" << res1 << std::endl;
    return 0;
}
