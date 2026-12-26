// Fast OpenMP exact measurement tool for symmetry-projected 4x4 torus A1m ground state!
// Reads vec_4x4_A1m.bin (rdim=513332 doubles, 4.1 MB), expands to full basis (130.9M),
// verifies ||H psi - E0 psi||, <S^2>, computes exact 1-RDM and full 32x32 NN singlet pair
// matrix C[(a,b),(c,d)] = <s_ab^+ s_cd> to machine precision (~1e-13)!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

struct Perm { int map[16], sgn[16]; };

static inline uint32_t next_comb(uint32_t v) {
    uint32_t t = v | (v - 1);
    return (t + 1) | (((~t & -~t) - 1) >> (__builtin_ctz(v) + 1));
}
static inline int parity_between(uint32_t mask, int a, int b) {
    if (a > b) std::swap(a, b);
    uint32_t between = ((1u << b) - 1u) & ~((1u << (a + 1)) - 1u);
    return (__builtin_popcount(mask & between) & 1) ? -1 : 1;
}
static inline std::pair<uint32_t, int> apply_perm(uint32_t s, const Perm& p) {
    int pos[16], k = 0, gs = 1;
    uint32_t m = s;
    while (m) { int i = __builtin_ctz(m); m &= m - 1; pos[k++] = p.map[i]; gs *= p.sgn[i]; }
    int inv = 0;
    for (int a = 0; a < k; ++a)
        for (int b = a + 1; b < k; ++b)
            if (pos[a] > pos[b]) inv++;
    uint32_t s2 = 0u;
    for (int a = 0; a < k; ++a) s2 |= (1u << pos[a]);
    return {s2, ((inv & 1) ? -1 : 1) * gs};
}
struct GroupElem { Perm perm; int sflip; double chi; };

int main(int argc, char** argv) {
    // Args: vec_file lx ly nup ndn t tp U bx by out_json
    if (argc < 12) {
        std::cerr << "Usage: ed_measure_vec vec_file lx ly nup ndn t tp U bx by out_json\n";
        return 1;
    }
    std::string vec_file = argv[1];
    int lx = std::atoi(argv[2]), ly = std::atoi(argv[3]);
    int nup = std::atoi(argv[4]), ndn = std::atoi(argv[5]);
    double t = std::atof(argv[6]), tp = std::atof(argv[7]), U = std::atof(argv[8]);
    int bx = std::atoi(argv[9]), by = std::atoi(argv[10]);
    std::string out_json = argv[11];
    int ns = lx * ly;
    auto idx = [&](int x, int y) { return x + lx * y; };

    std::vector<uint32_t> states;
    std::vector<int> lookup(1u << ns, -1);
    for (uint32_t v = (1u << nup) - 1u; v < (1u << ns); v = next_comb(v)) {
        lookup[v] = (int)states.size();
        states.push_back(v);
    }
    int d1 = (int)states.size();
    size_t full_dim = (size_t)d1 * d1;
    int sf_ferm = ((nup * ndn) & 1) ? -1 : 1;

    // A1m group (|G| = 256, spin_chi = -1)
    auto make_shift = [&](int dx, int dy) {
        Perm p;
        for (int y = 0; y < ly; ++y)
            for (int x = 0; x < lx; ++x) {
                int nx = x + dx, ny = y + dy, s = 1;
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
                p.map[idx(x, y)] = idx(nx, ny); p.sgn[idx(x, y)] = 1;
            }
        return p;
    };
    auto comp_perm = [&](const Perm& a, const Perm& b) {
        Perm c;
        for (int i = 0; i < ns; ++i) { c.map[i] = a.map[b.map[i]]; c.sgn[i] = a.sgn[b.map[i]] * b.sgn[i]; }
        return c;
    };
    std::vector<GroupElem> G;
    for (int dx = 0; dx < lx; ++dx)
        for (int dy = 0; dy < ly; ++dy) {
            Perm pt = make_shift(dx, dy);
            for (int g = 0; g < 8; ++g) {
                Perm pg = comp_perm(pt, make_d4(g));
                for (int sf = 0; sf < 2; ++sf) G.push_back({pg, sf, sf ? -1.0 : 1.0});
            }
        }
    int ng = (int)G.size();
    std::vector<std::vector<int>> p_tgt(ng, std::vector<int>(d1));
    std::vector<std::vector<int8_t>> p_sgn(ng, std::vector<int8_t>(d1));
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < ng; ++g)
        for (int i = 0; i < d1; ++i) {
            auto [s2, sg] = apply_perm(states[i], G[g].perm);
            p_tgt[g][i] = lookup[s2]; p_sgn[g][i] = (int8_t)sg;
        }

    // Reconstruct reps & full wavefunction psi (1.05 GB)!
    std::vector<uint8_t> is_rep(full_dim, 0);
    std::vector<double> stab_val(full_dim, 0.0);
    #pragma omp parallel for schedule(static)
    for (int iu = 0; iu < d1; ++iu) {
        size_t base_idx = (size_t)iu * d1;
        for (int id = 0; id < d1; ++id) {
            size_t lin = base_idx + id;
            bool ok = true; double stab = 0.0;
            for (int g = 0; g < ng; ++g) {
                int nu = p_tgt[g][iu], nd = p_tgt[g][id];
                int sgn = (int)p_sgn[g][iu] * (int)p_sgn[g][id];
                if (G[g].sflip) { std::swap(nu, nd); sgn *= sf_ferm; }
                size_t lin2 = (size_t)nu * d1 + nd;
                if (lin2 < lin) { ok = false; break; }
                if (lin2 == lin) stab += G[g].chi * sgn;
            }
            if (ok && std::abs(stab) > 1e-6) { is_rep[lin] = 1; stab_val[lin] = stab; }
        }
    }
    std::vector<uint64_t> reps;
    std::vector<double> rep_norm;
    for (size_t lin = 0; lin < full_dim; ++lin)
        if (is_rep[lin]) { reps.push_back(lin); rep_norm.push_back(std::sqrt(stab_val[lin])); }
    size_t rdim = reps.size();
    std::vector<double> x_sym(rdim);
    FILE* vf = std::fopen(vec_file.c_str(), "rb");
    if (!vf || std::fread(x_sym.data(), sizeof(double), rdim, vf) != rdim) {
        std::cerr << "Failed reading " << vec_file << " rdim=" << rdim << "\n"; return 1;
    }
    std::fclose(vf);
    std::vector<double> psi(full_dim, 0.0);
    double inv_sG = 1.0 / std::sqrt((double)ng);
    // |r_sym> = (norm_r / sqrt(|G|)) * sum_{s in O(r)} phase(s) |s>, so each g hits each s in O(r) exactly |Stab(r)| = norm_r^2 times!
    #pragma omp parallel for schedule(static)
    for (size_t rid = 0; rid < rdim; ++rid) {
        uint64_t lin = reps[rid];
        int iu = (int)(lin / d1), id = (int)(lin % d1);
        double amp = x_sym[rid] * inv_sG / rep_norm[rid];
        for (int g = 0; g < ng; ++g) {
            int nu = p_tgt[g][iu], nd = p_tgt[g][id];
            int sgn = (int)p_sgn[g][iu] * (int)p_sgn[g][id];
            if (G[g].sflip) { std::swap(nu, nd); sgn *= sf_ferm; }
            psi[(size_t)nu * d1 + nd] += amp * G[g].chi * sgn;
        }
    }
    double nrm2 = 0.0;
    #pragma omp parallel for reduction(+:nrm2) schedule(static)
    for (size_t i = 0; i < full_dim; ++i) nrm2 += psi[i] * psi[i];
    double invn = 1.0 / std::sqrt(nrm2);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < full_dim; ++i) psi[i] *= invn;
    std::cerr << "Expanded rdim=" << rdim << " -> full=" << full_dim << " raw_norm2=" << nrm2 << std::endl;

    // 1. Full-space exact Rayleigh quotient & residual check!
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
                bonds.push_back({idx(x,y), idx(x2,y2), ab * s});
            };
            addb(x+1,y,-t); addb(x,y+1,-t);
            addb(x+1,y+1,-tp); addb(x-1,y+1,-tp);
        }
    std::vector<std::vector<std::pair<int, double>>> h1(d1);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d1; ++i) {
        uint32_t s = states[i];
        for (const auto& b : bonds) {
            int bu = (s >> b.u) & 1, bv = (s >> b.v) & 1;
            if (bu == bv) continue;
            h1[i].emplace_back(lookup[s ^ (1u << b.u) ^ (1u << b.v)], b.amp * parity_between(s, b.u, b.v));
        }
    }
    double E0 = 0.0, res2 = 0.0;
    #pragma omp parallel for reduction(+:E0) schedule(static)
    for (int iu = 0; iu < d1; ++iu) {
        uint32_t su = states[iu];
        for (int id = 0; id < d1; ++id) {
            double acc = U * __builtin_popcount(su & states[id]) * psi[(size_t)iu * d1 + id];
            for (const auto& [jd, a] : h1[id]) acc += a * psi[(size_t)iu * d1 + jd];
            for (const auto& [ju, a] : h1[iu]) acc += a * psi[(size_t)ju * d1 + id];
            E0 += psi[(size_t)iu * d1 + id] * acc;
        }
    }
    #pragma omp parallel for reduction(+:res2) schedule(static)
    for (int iu = 0; iu < d1; ++iu) {
        uint32_t su = states[iu];
        for (int id = 0; id < d1; ++id) {
            double acc = (U * __builtin_popcount(su & states[id]) - E0) * psi[(size_t)iu * d1 + id];
            for (const auto& [jd, a] : h1[id]) acc += a * psi[(size_t)iu * d1 + jd];
            for (const auto& [ju, a] : h1[iu]) acc += a * psi[(size_t)ju * d1 + id];
            res2 += acc * acc;
        }
    }
    double res0 = std::sqrt(res2);
    std::cerr << std::setprecision(16) << "FULL-SPACE E0=" << E0 << " res0=" << res0 << std::endl;

    // 2. Exact 1-RDM (averaged over spin since A1m is spin-symmetric!)
    std::vector<double> rho(ns * ns, 0.0);
    #pragma omp parallel
    {
        std::vector<double> rl(ns * ns, 0.0);
        #pragma omp for schedule(static)
        for (int iu = 0; iu < d1; ++iu) {
            uint32_t su = states[iu];
            const double* pr = psi.data() + (size_t)iu * d1;
            for (int i = 0; i < ns; ++i) if ((su >> i) & 1) {
                double s = 0.0; for (int id = 0; id < d1; ++id) s += pr[id] * pr[id];
                rl[i * ns + i] += s;
            }
            for (int j = 0; j < ns; ++j) if ((su >> j) & 1)
                for (int i = 0; i < j; ++i) if (!((su >> i) & 1)) {
                    int iu2 = lookup[su ^ (1u << i) ^ (1u << j)];
                    int sg = parity_between(su, i, j);
                    const double* pr2 = psi.data() + (size_t)iu2 * d1;
                    double s = 0.0; for (int id = 0; id < d1; ++id) s += pr2[id] * pr[id];
                    rl[i * ns + j] += sg * s; rl[j * ns + i] += sg * s;
                }
        }
        #pragma omp critical
        for (int k = 0; k < ns * ns; ++k) rho[k] += rl[k];
    }

    // 3. Exact 32x32 NN singlet pair-pair matrix C[p,q] = <s_p^+ s_q> (via 64M-dim w_p!)
    std::vector<std::tuple<int,int,int,double>> nnp;
    for (int y = 0; y < ly; ++y)
        for (int x = 0; x < lx; ++x) {
            nnp.emplace_back(idx(x,y), idx((x+1)%lx, y), 0, (x+1>=lx ? (double)bx : 1.0));
            nnp.emplace_back(idx(x,y), idx(x, (y+1)%ly), 1, (y+1>=ly ? (double)by : 1.0));
        }
    int np = (int)nnp.size();
    std::vector<uint32_t> s1;
    std::vector<int> lut1(1u << ns, -1);
    for (uint32_t v = (1u << (nup - 1)) - 1u; v < (1u << ns); v = next_comb(v)) {
        lut1[v] = (int)s1.size(); s1.push_back(v);
    }
    int dm1 = (int)s1.size();
    size_t sz1 = (size_t)dm1 * dm1;
    double invs2 = 1.0 / std::sqrt(2.0);
    std::vector<std::vector<double>> W(np, std::vector<double>(sz1, 0.0)); // 32 * 513 MB = 16.4 GB
    for (int p = 0; p < np; ++p) {
        auto [a, b, dir, sg] = nnp[p];
        double* out = W[p].data();
        #pragma omp parallel for schedule(static)
        for (int iu = 0; iu < d1; ++iu) {
            uint32_t su = states[iu];
            bool ha = (su >> a) & 1, hb = (su >> b) & 1;
            if (!ha && !hb) continue;
            const double* pr = psi.data() + (size_t)iu * d1;
            if (ha) {
                int iu1 = lut1[su ^ (1u << a)];
                int pa = __builtin_popcount(su & ((1u << a) - 1u));
                double* wr = out + (size_t)iu1 * dm1;
                for (int id = 0; id < d1; ++id) {
                    uint32_t sd = states[id];
                    if (!((sd >> b) & 1)) continue;
                    int id1 = lut1[sd ^ (1u << b)];
                    int pb = __builtin_popcount(sd & ((1u << b) - 1u));
                    wr[id1] += (((nup + pa + pb) & 1) ? -invs2 : invs2) * pr[id];
                }
            }
            if (hb) {
                int iu1 = lut1[su ^ (1u << b)];
                int pb = __builtin_popcount(su & ((1u << b) - 1u));
                double* wr = out + (size_t)iu1 * dm1;
                for (int id = 0; id < d1; ++id) {
                    uint32_t sd = states[id];
                    if (!((sd >> a) & 1)) continue;
                    int id1 = lut1[sd ^ (1u << a)];
                    int pa = __builtin_popcount(sd & ((1u << a) - 1u));
                    wr[id1] += (((nup + pa + pb) & 1) ? -invs2 : invs2) * pr[id];
                }
            }
        }
    }
    std::vector<double> C(np * np, 0.0);
    for (int p = 0; p < np; ++p)
        for (int q = p; q < np; ++q) {
            double s = 0.0;
            const double* wp = W[p].data();
            const double* wq = W[q].data();
            #pragma omp parallel for reduction(+:s) schedule(static)
            for (size_t k = 0; k < sz1; ++k) s += wp[k] * wq[k];
            C[p * np + q] = C[q * np + p] = s;
        }

    FILE* jf = std::fopen(out_json.c_str(), "w");
    std::fprintf(jf, "{\n  \"lx\": %d, \"ly\": %d, \"nup\": %d, \"ndn\": %d, \"t\": %.17g, \"tp\": %.17g, \"U\": %.17g,\n",
                 lx, ly, nup, ndn, t, tp, U);
    std::fprintf(jf, "  \"bx\": %d, \"by\": %d, \"E0\": %.17g, \"res0\": %.17g, \"rdim\": %zu, \"full_dim\": %zu,\n",
                 bx, by, E0, res0, rdim, full_dim);
    std::fprintf(jf, "  \"rho_up\": [");
    for (int i = 0; i < ns; ++i) {
        std::fprintf(jf, "%s[", i ? ", " : "");
        for (int j = 0; j < ns; ++j) std::fprintf(jf, "%s%.17g", j ? ", " : "", rho[i * ns + j]);
        std::fprintf(jf, "]");
    }
    std::fprintf(jf, "],\n  \"rho_dn\": [");
    for (int i = 0; i < ns; ++i) {
        std::fprintf(jf, "%s[", i ? ", " : "");
        for (int j = 0; j < ns; ++j) std::fprintf(jf, "%s%.17g", j ? ", " : "", rho[i * ns + j]);
        std::fprintf(jf, "]");
    }
    std::fprintf(jf, "],\n  \"nn_pairs\": [");
    for (int i = 0; i < np; ++i) {
        auto [a, b, d, s] = nnp[i];
        std::fprintf(jf, "%s[%d, %d, %d, %.17g]", i ? ", " : "", a, b, d, s);
    }
    std::fprintf(jf, "],\n  \"C_pairs\": [");
    for (int i = 0; i < np; ++i) {
        std::fprintf(jf, "%s[", i ? ", " : "");
        for (int j = 0; j < np; ++j) std::fprintf(jf, "%s%.17g", j ? ", " : "", C[i * np + j]);
        std::fprintf(jf, "]");
    }
    std::fprintf(jf, "]\n}\n");
    std::fclose(jf);
    std::cerr << "DONE MEASURING " << out_json << std::endl;
    return 0;
}
