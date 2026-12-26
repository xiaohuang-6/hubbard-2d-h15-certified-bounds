// Fast OpenMP exact Lanczos solver for the 2D t-t'-U Hubbard model on small lattices.
// Supports periodic/antiperiodic/open boundaries, arbitrary (N_up, N_dn),
// computes E0, E1 (via deflation/Ritz), residual ||(H-E0)psi||, <S^2>, 1-RDM,
// and full NN singlet pair-pair correlator C[(a,b),(c,d)] = <s_ab^+ s_cd>.
// Convention: H = -t sum_<ij>,s (c+_is c_js + h.c.) - tp sum_<<ij>>,s (c+_is c_js + h.c.) + U sum_i n_iu n_id
//             s_ab = (c_au c_bd - c_ad c_bu) / sqrt(2)
//             Delta_x = (1/4) sum_{e in {+x,-x,+y,-y}} eta_e s_{x, x+e}, eta_{+-x}=+1, eta_{+-y}=-1.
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

struct Bond {
    int u, v;
    double amp; // matrix element coeff: H += amp * (c+_u c_v + c+_v c_u)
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

struct Basis {
    int ns, ne;
    std::vector<uint32_t> states;
    std::vector<int> lookup; // size 2^ns (ns <= 16 => 65536 ints = 256 KB)

    Basis(int ns_, int ne_) : ns(ns_), ne(ne_), lookup(1u << ns_, -1) {
        if (ne == 0) {
            states.push_back(0u);
            lookup[0] = 0;
            return;
        }
        uint32_t limit = 1u << ns;
        uint32_t v = (1u << ne) - 1u;
        while (v < limit) {
            lookup[v] = (int)states.size();
            states.push_back(v);
            v = next_comb(v);
        }
    }
    size_t dim() const { return states.size(); }
};

struct HopEntry {
    int target;
    float coeff; // float or double? Use double for exactness!
};

struct HopEntryD {
    int target;
    double coeff;
};

struct OneSpinH {
    size_t dim;
    std::vector<int> offsets;
    std::vector<HopEntryD> entries;
};

OneSpinH build_one_spin_h(const Basis& b, const std::vector<Bond>& bonds) {
    OneSpinH h;
    h.dim = b.dim();
    h.offsets.resize(h.dim + 1, 0);
    std::vector<std::vector<HopEntryD>> rows(h.dim);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < h.dim; ++i) {
        uint32_t s = b.states[i];
        std::vector<std::pair<int, double>> tmp;
        for (const auto& bd : bonds) {
            int bu = (s >> bd.u) & 1;
            int bv = (s >> bd.v) & 1;
            if (bu == bv) continue;
            uint32_t s2 = s ^ (1u << bd.u) ^ (1u << bd.v);
            int j = b.lookup[s2];
            int sgn = parity_between(s, bd.u, bd.v);
            tmp.emplace_back(j, bd.amp * sgn);
        }
        std::sort(tmp.begin(), tmp.end());
        for (auto& p : tmp) {
            if (!rows[i].empty() && rows[i].back().target == p.first) {
                rows[i].back().coeff += p.second;
                if (std::abs(rows[i].back().coeff) < 1e-15) rows[i].pop_back();
            } else {
                rows[i].push_back({p.first, p.second});
            }
        }
    }
    size_t total = 0;
    for (size_t i = 0; i < h.dim; ++i) {
        h.offsets[i] = (int)total;
        total += rows[i].size();
    }
    h.offsets[h.dim] = (int)total;
    h.entries.resize(total);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < h.dim; ++i) {
        int off = h.offsets[i];
        for (size_t k = 0; k < rows[i].size(); ++k)
            h.entries[off + k] = rows[i][k];
    }
    return h;
}

std::vector<Bond> build_lattice_bonds(int lx, int ly, double t, double tp,
                                      int bx, int by) {
    // bx, by: 0 = open, 1 = periodic (+1), -1 = antiperiodic (-1)
    auto idx = [&](int x, int y) { return x + lx * y; };
    std::vector<Bond> bonds;
    auto add_bond = [&](int x1, int y1, int x2, int y2, double amp_base) {
        double sgn = 1.0;
        if (x2 < 0) {
            if (bx == 0) return;
            x2 += lx;
            sgn *= (double)bx;
        } else if (x2 >= lx) {
            if (bx == 0) return;
            x2 -= lx;
            sgn *= (double)bx;
        }
        if (y2 < 0) {
            if (by == 0) return;
            y2 += ly;
            sgn *= (double)by;
        } else if (y2 >= ly) {
            if (by == 0) return;
            y2 -= ly;
            sgn *= (double)by;
        }
        int u = idx(x1, y1), v = idx(x2, y2);
        if (u == v) return;
        bonds.push_back({u, v, amp_base * sgn});
    };
    for (int y = 0; y < ly; ++y) {
        for (int x = 0; x < lx; ++x) {
            add_bond(x, y, x + 1, y, -t);
            add_bond(x, y, x, y + 1, -t);
            if (std::abs(tp) > 0.0) {
                add_bond(x, y, x + 1, y + 1, -tp);
                add_bond(x, y, x - 1, y + 1, -tp);
            }
        }
    }
    // Combine duplicate undirected bonds (e.g. for lx=2 or ly=2 periodic!)
    std::vector<Bond> comb;
    for (auto b : bonds) {
        if (b.u > b.v) std::swap(b.u, b.v);
        bool found = false;
        for (auto& c : comb) {
            if (c.u == b.u && c.v == b.v) {
                c.amp += b.amp;
                found = true;
                break;
            }
        }
        if (!found) comb.push_back(b);
    }
    std::vector<Bond> out;
    for (auto& c : comb) if (std::abs(c.amp) > 1e-15) out.push_back(c);
    return out;
}

void matvec(const OneSpinH& hu, const OneSpinH& hd,
            const Basis& bu, const Basis& bd, double U,
            const double* x, double* y) {
    size_t du = hu.dim, dd = hd.dim;
    #pragma omp parallel for schedule(static)
    for (size_t iu = 0; iu < du; ++iu) {
        uint32_t su = bu.states[iu];
        int u0 = hu.offsets[iu], u1 = hu.offsets[iu + 1];
        double* yrow = y + iu * dd;
        const double* xrow = x + iu * dd;
        for (size_t id = 0; id < dd; ++id) {
            double acc = U * __builtin_popcount(su & bd.states[id]) * xrow[id];
            // dn hopping (same iu)
            int d0 = hd.offsets[id], d1 = hd.offsets[id + 1];
            for (int k = d0; k < d1; ++k) {
                acc += hd.entries[k].coeff * xrow[hd.entries[k].target];
            }
            // up hopping (same id)
            for (int k = u0; k < u1; ++k) {
                acc += hu.entries[k].coeff * x[(size_t)hu.entries[k].target * dd + id];
            }
            yrow[id] = acc;
        }
    }
}

double dot_par(const double* a, const double* b, size_t n) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void solve_tridiag(int m, const std::vector<double>& alpha,
                   const std::vector<double>& beta,
                   std::vector<double>& evals,
                   std::vector<std::vector<double>>& evecs) {
    // Simple QL/QR algorithm with implicit shifts (standard tql2)
    evals = alpha;
    std::vector<double> e(m, 0.0);
    for (int i = 0; i < m - 1; ++i) e[i] = beta[i];
    evecs.assign(m, std::vector<double>(m, 0.0));
    for (int i = 0; i < m; ++i) evecs[i][i] = 1.0;

    for (int l = 0; l < m; ++l) {
        int iter = 0;
        while (true) {
            int k;
            for (k = l; k < m - 1; ++k) {
                double dd = std::abs(evals[k]) + std::abs(evals[k + 1]);
                if (std::abs(e[k]) + dd == dd) break;
            }
            if (k == l) break;
            if (++iter > 100) break;
            double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            g = evals[k] - evals[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = k - 1; i >= l; --i) {
                double f = s * e[i];
                double b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    evals[i + 1] -= p;
                    e[k] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = evals[i + 1] - p;
                r = (evals[i] - g) * s + 2.0 * c * b;
                p = s * r;
                evals[i + 1] = g + p;
                g = c * r - b;
                for (int j = 0; j < m; ++j) {
                    f = evecs[j][i + 1];
                    evecs[j][i + 1] = s * evecs[j][i] + c * f;
                    evecs[j][i] = c * evecs[j][i] - s * f;
                }
            }
            if (r == 0.0 && k > l) continue;
            evals[l] -= p;
            e[l] = g;
            e[k] = 0.0;
        }
    }
    // Sort eigenpairs ascending
    std::vector<int> ord(m);
    for (int i = 0; i < m; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] < evals[b]; });
    std::vector<double> ev2(m);
    std::vector<std::vector<double>> vec2(m, std::vector<double>(m));
    for (int i = 0; i < m; ++i) {
        ev2[i] = evals[ord[i]];
        for (int j = 0; j < m; ++j) vec2[j][i] = evecs[j][ord[i]];
    }
    evals.swap(ev2);
    evecs.swap(vec2);
}

// Compute <psi|S^2|psi> = <psi|S-S+|psi> + Sz(Sz+1)
// For fixed N_up, N_dn: S-S+ = sum_i n_iu(1-n_id) - sum_{i!=j} c+_iu c_id c+_jd c_ju
double compute_s2(const Basis& bu, const Basis& bd, const double* psi, int nup, int ndn) {
    size_t du = bu.dim(), dd = bd.dim();
    double sz = 0.5 * (nup - ndn);
    double s_off = 0.0;
    // Wait: S-S+ = N_up - sum_i n_iu n_id - sum_{i != j} (c+_id c_iu)(c+_ju c_jd)
    // = N_up - <D> + sum_{i != j} <c+_id c_ju c+_ju...>?
    // Careful with sign!
    // S+ = sum_i c+_iu c_id, S- = sum_j c+_jd c_ju
    // S- S+ = sum_i c+_id c_ju=i... = sum_i n_id(1-n_iu) + sum_{i!=j} c+_jd c_ju c+_iu c_id
    // Check: c+_jd c_ju c+_iu c_id = - c+_jd c+_iu c_ju c_id = + (c+_iu c_ju)(c+_jd c_id)
    // So <psi|S-S+|psi> = sum_i <n_id(1-n_iu)> + sum_{i!=j} <(c+_iu c_ju)(c+_jd c_id)>
    // Wait check sign: for singlet (|ud> - |du>)/sqrt(2):
    // N_dn - D = 1. For i=0,j=1: c+_1d c_0u c+_0u c_1d? No: c+_0u c_1u acting on |du> gives -|uu>?
    // Apply c+_1d c_0u (Wait: c_0u -> c_1u!). Let's do directly: S+ = sum_i c+_iu c_id!
    // <psi|S-S+|psi> = || S+ |psi> ||^2 !! (Zero sign mistakes possible!)
    double diag = 0.0;
    double off = 0.0;
    #pragma omp parallel for reduction(+:diag, off) schedule(static)
    for (size_t iu = 0; iu < du; ++iu) {
        uint32_t su = bu.states[iu];
        for (size_t id = 0; id < dd; ++id) {
            uint32_t sd = bd.states[id];
            double p = psi[iu * dd + id];
            uint32_t flip = sd & (~su); // sites with dn only -> S+ moves dn->up
            diag += __builtin_popcount(flip) * p * p;
            // Off-diagonal: <iu', id' | (c+_ju c_jd)(c+_id c_iu) | iu, id>
            // Simpler: act directly with c+_iu c_id from |iu,id> and sum contributions to |iu',id'>?
            // Better: loop over sites j where su has 1 and sd has 0 (so S- flips j: up->dn),
            // and sites i where su has 0 and sd has 1 (so S+ flips i: dn->up).
            // S- S+ moves (i: dn->up, j: up->dn).
            // Track sign of c+_ju c_jd? S- = sum_j c+_jd c_ju.
            // (c+_jd c_ju)(c+_iu c_id) |su, sd>
            // With ordering |up_1 ... up_k dn_1 ... dn_l>:
            // c_id removes bit i from sd: sign p_d(i) = (-1)^{popcount(sd & ((1<<i)-1))}.
            // c+_iu inserts bit i into su (passes all bits < i in su): sign (-1)^{nup - popcount...}?
            // Specifically c+_iu sits LEFT of all remaining up and dn? Wait:
            // Basis state = (prod_{a in su} c+_au)(prod_{b in sd} c+_bd)|0>.
            // c_id passes ALL nup up-fermions: (-1)^nup * (-1)^{# sd bits < i}.
            // c+_iu passes (# su bits < i): (-1)^{# su bits < i}.
            // So S+_i |su,sd> = (-1)^{nup + pop_below(su,i) + pop_below(sd,i)} |su|i, sd^i>.
            // Then apply S-_j = c+_jd c_ju to |su1, sd1>:
            // c_ju passes (# su1 bits < j): (-1)^{pop_below(su1,j)}.
            // c+_jd passes (nup+1-1 = nup) remaining up-fermions + (# sd1 bits < j): (-1)^{nup + pop_below(sd1,j)}.
            // Total sign = (-1)^{pop_below(su,i)+pop_below(sd,i)+pop_below(su1,j)+pop_below(sd1,j)}!
            // Double check singlet (|u1 d2> - |d1 u2>)/sqrt(2):
            //   i=2, j=1 on |u1 d2>: su=01, sd=10 -> pop(su,2)=1, pop(sd,2)=0. su1=11, sd1=00 -> pop(su1,1)=0, pop(sd1,1)=0. Sign = -1!
            //   Term connects to |u2 d1> with coeff -1/sqrt(2), p'=-1/sqrt(2), prod = +1/2! Wait: should cancel diag=+1!
            //   Ah! If p = +1/sqrt(2) and p' = -1/sqrt(2), then p * p' * (-1) = +1/2? Wait:
            //   Check |u1 d2> = c+_1u c+_2d |0>.
            //   c+_2u c_2d c+_1u c+_2d |0> = - c+_2u c+_1u |0> = + c+_1u c+_2u |0>.
            //   c+_1d c_1u c+_1u c+_2u |0> = c+_1d c+_2u |0> = - c+_2u c+_1d |0> = -|u2 d1>.
            //   So sign IS -1, AND for triplet (|u1 d2> + |d1 u2>)/sqrt(2), S-S+ gives:
            //   diag = 1, off = 2 * (1/2) * (-1) = -1 -> S^2 = 0??
            //   WAIT! In basis |up> |dn>, |u2 d1> = c+_2u c+_1d |0> = - c+_1d c+_2u |0>, whereas singlet is:
            //   S- |u1 u2> = c+_1d c_1u c+_1u c+_2u|0> + c+_2d c_2u c+_1u c+_2u|0>
            //              = c+_1d c+_2u|0> - c+_2d c+_1u|0> = -|u2 d1> + |u1 d2> = |u1 d2> - |u2 d1>!
            //   So triplet has RELATIVE MINUS SIGN in |up>|dn> ordering: (|u1 d2> - |u2 d1>)/sqrt(2)!
            //   Singlet has RELATIVE PLUS SIGN: (|u1 d2> + |u2 d1>)/sqrt(2)!
            //   Let's check singlet: diag = 1, off = 2 * (1/2) * (-1) = -1 -> S-S+ = 0!
            //   Check triplet: diag = 1, off = 2 * (-1/2) * (-1) = +1 -> S-S+ = 2! CORRECT!
            uint32_t m_i = flip;
            while (m_i) {
                int i = __builtin_ctz(m_i);
                m_i &= m_i - 1;
                uint32_t su1 = su | (1u << i);
                uint32_t sd1 = sd ^ (1u << i);
                int s1 = __builtin_popcount(su & ((1u << i) - 1u))
                       + __builtin_popcount(sd & ((1u << i) - 1u));
                uint32_t m_j = su & (~sd); // j != i automatically since i in su1, not su
                while (m_j) {
                    int j = __builtin_ctz(m_j);
                    m_j &= m_j - 1;
                    uint32_t su2 = su1 ^ (1u << j);
                    uint32_t sd2 = sd1 | (1u << j);
                    int s2 = __builtin_popcount(su1 & ((1u << j) - 1u))
                           + __builtin_popcount(sd1 & ((1u << j) - 1u));
                    int iu2 = bu.lookup[su2];
                    int id2 = bd.lookup[sd2];
                    double sgn = ((s1 + s2) & 1) ? -1.0 : 1.0;
                    off += sgn * p * psi[(size_t)iu2 * dd + id2];
                }
            }
        }
    }
    return diag + off + sz * (sz + 1.0);
}

// Compute 1-RDM rho_ij = <c+_iu c_ju> (averaged over spin if symmetric, or separate up/dn)
void compute_rdm1(const Basis& bu, const Basis& bd, int ns, const double* psi,
                  std::vector<double>& rho_up, std::vector<double>& rho_dn) {
    size_t du = bu.dim(), dd = bd.dim();
    rho_up.assign(ns * ns, 0.0);
    rho_dn.assign(ns * ns, 0.0);
    std::vector<double> r_u_all(ns * ns, 0.0), r_d_all(ns * ns, 0.0);
    #pragma omp parallel
    {
        std::vector<double> ru(ns * ns, 0.0), rd(ns * ns, 0.0);
        #pragma omp for schedule(static)
        for (size_t iu = 0; iu < du; ++iu) {
            uint32_t su = bu.states[iu];
            const double* prow = psi + iu * dd;
            for (int i = 0; i < ns; ++i) {
                if ((su >> i) & 1) {
                    double s = 0.0;
                    for (size_t id = 0; id < dd; ++id) s += prow[id] * prow[id];
                    ru[i * ns + i] += s;
                }
            }
            for (int j = 0; j < ns; ++j) {
                if (!((su >> j) & 1)) continue;
                for (int i = 0; i < j; ++i) {
                    if ((su >> i) & 1) continue;
                    uint32_t su2 = su ^ (1u << i) ^ (1u << j);
                    int iu2 = bu.lookup[su2];
                    int sgn = parity_between(su, i, j);
                    const double* prow2 = psi + (size_t)iu2 * dd;
                    double s = 0.0;
                    for (size_t id = 0; id < dd; ++id) s += prow2[id] * prow[id];
                    ru[i * ns + j] += sgn * s;
                    ru[j * ns + i] += sgn * s;
                }
            }
            // dn diagonal
            for (size_t id = 0; id < dd; ++id) {
                uint32_t sd = bd.states[id];
                double p2 = prow[id] * prow[id];
                for (int i = 0; i < ns; ++i) if ((sd >> i) & 1) rd[i * ns + i] += p2;
            }
        }
        // dn off-diagonal
        #pragma omp for schedule(static)
        for (size_t id = 0; id < dd; ++id) {
            uint32_t sd = bd.states[id];
            for (int j = 0; j < ns; ++j) {
                if (!((sd >> j) & 1)) continue;
                for (int i = 0; i < j; ++i) {
                    if ((sd >> i) & 1) continue;
                    uint32_t sd2 = sd ^ (1u << i) ^ (1u << j);
                    int id2 = bd.lookup[sd2];
                    int sgn = parity_between(sd, i, j);
                    double s = 0.0;
                    for (size_t iu = 0; iu < du; ++iu)
                        s += psi[iu * dd + id2] * psi[iu * dd + id];
                    rd[i * ns + j] += sgn * s;
                    rd[j * ns + i] += sgn * s;
                }
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < ns * ns; ++k) {
                r_u_all[k] += ru[k];
                r_d_all[k] += rd[k];
            }
        }
    }
    rho_up.swap(r_u_all);
    rho_dn.swap(r_d_all);
}

// Compute pair-pair matrix C[p, q] = <s_{p}^+ s_{q}> where s_{a,b} = (c_au c_bd - c_ad c_bu)/sqrt(2)
// Exact method: build vector w_q = s_q |psi> in (N_up-1, N_dn-1) sector (dim ~ 16x smaller!)
// then C[p, q] = <w_p | w_q>! Ultra fast, exact, zero sign bugs!
void compute_pair_matrix(const Basis& bu, const Basis& bd,
                         const std::vector<std::pair<int, int>>& pairs,
                         const double* psi,
                         std::vector<double>& C) {
    int ns = bu.ns, nup = bu.ne, ndn = bd.ne;
    int np = (int)pairs.size();
    C.assign(np * np, 0.0);
    if (nup < 1 || ndn < 1) return;
    Basis bu1(ns, nup - 1);
    Basis bd1(ns, ndn - 1);
    size_t du = bu.dim(), dd = bd.dim();
    size_t du1 = bu1.dim(), dd1 = bd1.dim();
    size_t d1 = du1 * dd1;
    // Build all w_p sequentially or in small batches if large.
    // Wait: for 4x4 (nup=ndn=7), C(16,6)=8008, d1 = 64.1M doubles = 513 MB per vector!
    // We can do w_p on the fly or in chunks of 4-8 pairs, OR use memory-light direct pair map!
    // Better: allocate W only if np * d1 * 8 <= 20 GB; otherwise compute batched pairs.
    double invs2 = 1.0 / std::sqrt(2.0);
    int nbatch = (int)std::max<size_t>(1, std::min<size_t>(np, (16ULL << 30) / (d1 * 8ULL)));
    if (nbatch < 1) nbatch = 1;
    std::vector<std::vector<double>> W(nbatch, std::vector<double>(d1));
    std::vector<double> wp(d1);

    auto build_w = [&](int a, int b, double* out) {
        std::memset(out, 0, d1 * sizeof(double));
        // s_{a,b} = (c_au c_bd - c_ad c_bu) / sqrt(2)
        // c_bd passes ALL nup up-fermions: (-1)^nup * (-1)^{pop_below(sd, b)}.
        // c_au passes (# su bits < a): (-1)^{pop_below(su, a)}.
        // Wait: (c_au c_bd) |su, sd> = (-1)^{nup + pop_below(su,a) + pop_below(sd,b)} |su^a, sd^b>.
        // Check: c_au c_bd acting on c+_au c+_bd |0> = - c_au c+_au c_bd c+_bd |0> = -1.
        // Formula: nup=1, pop(su,a)=0, pop(sd,b)=0 -> (-1)^1 = -1! EXACT!
        // And -(c_ad c_bu) |su, sd> = -(-1)^{nup-1 + pop_below(su,b) + pop_below(sd,a)} |su^b, sd^a>
        //   = +(-1)^{nup + pop_below(su,b) + pop_below(sd,a)} |su^b, sd^a>!
        // Check: -c_ad c_bu acting on c+_bu c+_ad |0> = - c_ad (-c+_ad) c_bu c+_bu = +1?
        // WAIT: s_{ab}|0> no, s_{ab}^+ = (c+_bd c+_au - c+_bu c+_ad)/sqrt(2) = -(c+_au c+_bd - c+_ad c+_bu)/sqrt(2).
        // Let's check s_{ab} (c+_au c+_bd - c+_ad c+_bu) |0>:
        //   c_au c_bd (c+_au c+_bd)|0> = -1.
        //   (-c_ad c_bu)(-c+_ad c+_bu)|0> = c_ad c_bu c+_ad c+_bu |0> = -1.
        //   Total = -2! Wait: -c_ad c_bu (c+_bu c+_ad)|0> = - c_ad c+_ad |0> = -1!
        //   Wait: c+_au c+_bd = - c+_bd c+_au, and c+_ad c+_bu = - c+_bu c+_ad.
        //   In |su>|sd> ordering, c+_bu c+_ad |0> = |b, a>.
        //   Our formula for -(c_ad c_bu) on |b, a> gives (-1)^{1 + 0 + 0} = -1!
        //   WAIT: c_au c_bd on |a, b> gives -1, AND -c_ad c_bu on |b, a> gives -1, so s_{ab} on (|a,b> + |b,a>)/sqrt(2) = -sqrt(2) (singlet!).
        //   And s_{ab} on (|a,b> - |b,a>)/sqrt(2) = 0 (triplet!). EXACT!
        //   And note C[p,q] = <w_p | w_q> = <psi | s_p^+ s_q | psi> cancels any overall sign of s_p!
        // Precompute sign tables for (a,b) and (b,a)
        int sgn_up_a, sgn_dn_b;
        #pragma omp parallel for schedule(static)
        for (size_t iu = 0; iu < du; ++iu) {
            uint32_t su = bu.states[iu];
            bool has_a = (su >> a) & 1;
            bool has_b = (su >> b) & 1;
            if (!has_a && !has_b) continue;
            const double* prow = psi + iu * dd;
            if (has_a) {
                int iu1 = bu1.lookup[su ^ (1u << a)];
                int pa = __builtin_popcount(su & ((1u << a) - 1u));
                double* wrow = out + (size_t)iu1 * dd1;
                for (size_t id = 0; id < dd; ++id) {
                    uint32_t sd = bd.states[id];
                    if (!((sd >> b) & 1)) continue;
                    int id1 = bd1.lookup[sd ^ (1u << b)];
                    int pb = __builtin_popcount(sd & ((1u << b) - 1u));
                    double s = ((nup + pa + pb) & 1) ? -invs2 : invs2;
                    wrow[id1] += s * prow[id];
                }
            }
            if (has_b) {
                int iu1 = bu1.lookup[su ^ (1u << b)];
                int pb = __builtin_popcount(su & ((1u << b) - 1u));
                double* wrow = out + (size_t)iu1 * dd1;
                for (size_t id = 0; id < dd; ++id) {
                    uint32_t sd = bd.states[id];
                    if (!((sd >> a) & 1)) continue;
                    int id1 = bd1.lookup[sd ^ (1u << a)];
                    int pa = __builtin_popcount(sd & ((1u << a) - 1u));
                    // - c_ad c_bu: (-1) * (-1)^{nup-1 + pb + pa} = (-1)^{nup + pb + pa}
                    double s = ((nup + pa + pb) & 1) ? -invs2 : invs2;
                    wrow[id1] += s * prow[id];
                }
            }
        }
    };

    // Actually, for 4x4, np = 32 NN bonds (16 horiz + 16 vert).
    // Even better: 32 * 513 MB = 16.4 GB, fits easily in 500 GB RAM node!
    // We can build W in parallel batches of size <= 32 (capped by 40 GB).
    int max_mem_batch = (int)std::max<size_t>(1, (40ULL << 30) / (d1 * 8ULL));
    if (max_mem_batch > np) max_mem_batch = np;
    W.assign(max_mem_batch, std::vector<double>(d1));
    for (int b0 = 0; b0 < np; b0 += max_mem_batch) {
        int b1 = std::min(np, b0 + max_mem_batch);
        for (int p = b0; p < b1; ++p) build_w(pairs[p].first, pairs[p].second, W[p - b0].data());
        // Dots within batch
        for (int p = b0; p < b1; ++p) {
            for (int q = p; q < b1; ++q) {
                double val = dot_par(W[p - b0].data(), W[q - b0].data(), d1);
                C[p * np + q] = val;
                C[q * np + p] = val;
            }
        }
        // Dots with later pairs
        for (int q = b1; q < np; ++q) {
            build_w(pairs[q].first, pairs[q].second, wp.data());
            for (int p = b0; p < b1; ++p) {
                double val = dot_par(W[p - b0].data(), wp.data(), d1);
                C[p * np + q] = val;
                C[q * np + p] = val;
            }
        }
    }
}

// Compute site-centered d-wave operator Delta_x correlations directly from C and rdm1.
// Even better: build W_Delta_q = sum_x exp(i q x) Delta_x |psi> directly for q in {(0,0),(pi,0),(0,pi),(pi,pi)}
// so P_L^(q) = (1/L^4) ||W_Delta_q||^2 is exact!
// And check against C[p,q]!

int main(int argc, char** argv) {
    // Args: lx ly nup ndn t tp U bx by max_lanczos seed out_json [mode_pairs=1]
    if (argc < 13) {
        std::cerr << "Usage: ed_h15 lx ly nup ndn t tp U bx by max_it seed out_json [do_pairs=1]\n";
        return 1;
    }
    int lx = std::atoi(argv[1]);
    int ly = std::atoi(argv[2]);
    int nup = std::atoi(argv[3]);
    int ndn = std::atoi(argv[4]);
    double t = std::atof(argv[5]);
    double tp = std::atof(argv[6]);
    double U = std::atof(argv[7]);
    int bx = std::atoi(argv[8]);
    int by = std::atoi(argv[9]);
    int max_it = std::atoi(argv[10]);
    uint64_t seed = std::strtoull(argv[11], nullptr, 10);
    std::string out_json = argv[12];
    int do_pairs = (argc >= 14) ? std::atoi(argv[13]) : 1;

    int ns = lx * ly;
    Basis bu(ns, nup), bd(ns, ndn);
    size_t dim = bu.dim() * bd.dim();
    std::cerr << "Cluster " << lx << "x" << ly << " (" << nup << "," << ndn
              << ") t=" << t << " tp=" << tp << " U=" << U
              << " bx=" << bx << " by=" << by << " dim=" << dim
              << " threads=" << omp_get_max_threads() << std::endl;

    auto bonds = build_lattice_bonds(lx, ly, t, tp, bx, by);
    auto hu = build_one_spin_h(bu, bonds);
    auto hd = build_one_spin_h(bd, bonds);

    double t0 = omp_get_wtime();
    // Deterministic Lanczos with full reorthogonalization of Krylov basis (if dim*max_it small enough)
    // Wait: for 4x4 (dim=130.9M), 1 vector = 1.05 GB! Storing 100 vectors = 105 GB (fits in 500 GB RAM!).
    // Cap stored vectors by 160 GB, or run 2-pass Lanczos!
    // 2-pass Lanczos uses only 3 vectors (3.1 GB RAM) and is standard!
    std::vector<double> v0(dim), v1(dim), w(dim);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> ndist(0.0, 1.0);
    // Generate deterministically in chunks
    for (size_t i = 0; i < dim; ++i) v1[i] = ndist(rng);
    double nrm = std::sqrt(dot_par(v1.data(), v1.data(), dim));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dim; ++i) v1[i] /= nrm;
    std::vector<double> v_init = v1;

    // Also do optional spin-projection hint? No, start generic random -> captures lowest state in (nup,ndn)!
    std::vector<double> alpha, beta;
    int m = 0;
    double e_prev = 1e100;
    std::vector<double> ritz_vals;
    std::vector<std::vector<double>> ritz_vecs;

    // Store Krylov vectors if total RAM <= 96 GB for full reorth (prevents ghost eigenvalues & finds degeneracy!)
    bool full_reorth = (dim * (size_t)max_it * 8ULL <= (96ULL << 30));
    std::vector<std::vector<double>> Q;
    if (full_reorth) Q.reserve(max_it);

    for (int it = 0; it < max_it; ++it) {
        if (full_reorth) Q.push_back(v1);
        matvec(hu, hd, bu, bd, U, v1.data(), w.data());
        if (it > 0) {
            double bp = beta.back();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dim; ++i) w[i] -= bp * v0[i];
        }
        double a = dot_par(v1.data(), w.data(), dim);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dim; ++i) w[i] -= a * v1[i];
        if (full_reorth) {
            // Double Gram-Schmidt for machine-precision orthogonality
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j <= it; ++j) {
                    double h = dot_par(Q[j].data(), w.data(), dim);
                    const double* qj = Q[j].data();
                    #pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < dim; ++i) w[i] -= h * qj[i];
                }
            }
        }
        double b = std::sqrt(dot_par(w.data(), w.data(), dim));
        alpha.push_back(a);
        m = it + 1;
        if (m >= 20 && (m % 5 == 0 || b < 1e-13 || m == max_it)) {
            solve_tridiag(m, alpha, beta, ritz_vals, ritz_vecs);
            double res_est = std::abs(b * ritz_vecs[m - 1][0]);
            std::cerr << "  it=" << m << " E0=" << std::setprecision(14) << ritz_vals[0]
                      << " E1=" << (m > 1 ? ritz_vals[1] : 0.0)
                      << " res_est=" << std::setprecision(3) << res_est
                      << " dt=" << (omp_get_wtime() - t0) << "s" << std::endl;
            if (res_est < 1e-12 && m >= 40) {
                beta.push_back(b);
                break;
            }
        }
        if (b < 1e-13) break;
        beta.push_back(b);
        v0.swap(v1);
        double invb = 1.0 / b;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dim; ++i) v1[i] = w[i] * invb;
    }

    solve_tridiag(m, alpha, beta, ritz_vals, ritz_vecs);

    // Reconstruct ground state psi0
    std::vector<double> psi0(dim, 0.0);
    if (full_reorth) {
        for (int j = 0; j < m; ++j) {
            double c = ritz_vecs[j][0];
            const double* qj = Q[j].data();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dim; ++i) psi0[i] += c * qj[i];
        }
    } else {
        // 2-pass reconstruction
        v1 = v_init;
        std::fill(v0.begin(), v0.end(), 0.0);
        for (int j = 0; j < m; ++j) {
            double c = ritz_vecs[j][0];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dim; ++i) psi0[i] += c * v1[i];
            if (j + 1 == m) break;
            matvec(hu, hd, bu, bd, U, v1.data(), w.data());
            if (j > 0) {
                double bp = beta[j - 1];
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < dim; ++i) w[i] -= bp * v0[i];
            }
            double aj = alpha[j];
            double invbj = 1.0 / beta[j];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dim; ++i) w[i] = (w[i] - aj * v1[i]) * invbj;
            v0.swap(v1);
            v1.swap(w);
        }
    }
    // Normalize and compute exact Rayleigh quotient & residual ||H psi0 - E0 psi0||
    double pn = std::sqrt(dot_par(psi0.data(), psi0.data(), dim));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dim; ++i) psi0[i] /= pn;
    matvec(hu, hd, bu, bd, U, psi0.data(), w.data());
    double E0 = dot_par(psi0.data(), w.data(), dim);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < dim; ++i) w[i] -= E0 * psi0[i];
    double res0 = std::sqrt(dot_par(w.data(), w.data(), dim));

    // Estimate E1 & residual of psi1 if full_reorth
    double E1 = (m > 1 ? ritz_vals[1] : 0.0);
    double res1 = -1.0;
    double s2_1 = -1.0;
    if (full_reorth && m > 1) {
        std::vector<double> psi1(dim, 0.0);
        for (int j = 0; j < m; ++j) {
            double c = ritz_vecs[j][1];
            const double* qj = Q[j].data();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < dim; ++i) psi1[i] += c * qj[i];
        }
        double pn1 = std::sqrt(dot_par(psi1.data(), psi1.data(), dim));
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dim; ++i) psi1[i] /= pn1;
        matvec(hu, hd, bu, bd, U, psi1.data(), w.data());
        E1 = dot_par(psi1.data(), w.data(), dim);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dim; ++i) w[i] -= E1 * psi1[i];
        res1 = std::sqrt(dot_par(w.data(), w.data(), dim));
        s2_1 = compute_s2(bu, bd, psi1.data(), nup, ndn);
    }

    double s2_0 = compute_s2(bu, bd, psi0.data(), nup, ndn);
    double E_temple = (E1 > E0 + 1e-12) ? (E0 - res0 * res0 / (E1 - E0)) : E0;

    // Free Krylov vectors before pair matrix
    Q.clear();
    Q.shrink_to_fit();

    std::vector<double> rho_up, rho_dn;
    compute_rdm1(bu, bd, ns, psi0.data(), rho_up, rho_dn);

    // Build list of NN bonds (directed with periodic wrap sign = +1? No, check problem convention:
    // on antiperiodic ring, does Delta_x use the boundary sign by on vertical wrapping bonds?
    // Yes: hopping sign carries gauge transformation! Build bond list with boundary signs.)
    auto idx = [&](int x, int y) { return x + lx * y; };
    struct NNPair { int a, b, dir; double sgn; }; // dir: 0=horiz, 1=vert
    std::vector<NNPair> nnp;
    for (int y = 0; y < ly; ++y) {
        for (int x = 0; x < lx; ++x) {
            if (x + 1 < lx || bx != 0) {
                int x2 = (x + 1) % lx;
                double s = (x + 1 >= lx) ? (double)bx : 1.0;
                nnp.push_back({idx(x, y), idx(x2, y), 0, s});
            }
            if (y + 1 < ly || by != 0) {
                int y2 = (y + 1) % ly;
                double s = (y + 1 >= ly) ? (double)by : 1.0;
                nnp.push_back({idx(x, y), idx(x, y2), 1, s});
            }
        }
    }
    std::vector<std::pair<int, int>> pair_idx;
    for (auto& p : nnp) pair_idx.emplace_back(p.a, p.b);
    std::vector<double> C;
    if (do_pairs) compute_pair_matrix(bu, bd, pair_idx, psi0.data(), C);

    // Write JSON
    FILE* f = std::fopen(out_json.c_str(), "w");
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"lx\": %d, \"ly\": %d, \"nup\": %d, \"ndn\": %d,\n", lx, ly, nup, ndn);
    std::fprintf(f, "  \"t\": %.17g, \"tp\": %.17g, \"U\": %.17g,\n", t, tp, U);
    std::fprintf(f, "  \"bx\": %d, \"by\": %d, \"dim\": %zu, \"lanczos_it\": %d, \"seed\": %llu,\n",
                 bx, by, dim, m, (unsigned long long)seed);
    std::fprintf(f, "  \"E0\": %.17g, \"res0\": %.17g, \"S2_0\": %.17g,\n", E0, res0, s2_0);
    std::fprintf(f, "  \"E1\": %.17g, \"res1\": %.17g, \"S2_1\": %.17g,\n", E1, res1, s2_1);
    std::fprintf(f, "  \"E_temple_est\": %.17g, \"elapsed_s\": %.3f,\n", E_temple, omp_get_wtime() - t0);
    std::fprintf(f, "  \"ritz_low\": [");
    int nr = std::min(m, 8);
    for (int i = 0; i < nr; ++i) std::fprintf(f, "%s%.17g", i ? ", " : "", ritz_vals[i]);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"rho_up\": [");
    for (int i = 0; i < ns; ++i) {
        std::fprintf(f, "%s[", i ? ", " : "");
        for (int j = 0; j < ns; ++j) std::fprintf(f, "%s%.17g", j ? ", " : "", rho_up[i * ns + j]);
        std::fprintf(f, "]");
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"rho_dn\": [");
    for (int i = 0; i < ns; ++i) {
        std::fprintf(f, "%s[", i ? ", " : "");
        for (int j = 0; j < ns; ++j) std::fprintf(f, "%s%.17g", j ? ", " : "", rho_dn[i * ns + j]);
        std::fprintf(f, "]");
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"nn_pairs\": [");
    for (size_t i = 0; i < nnp.size(); ++i)
        std::fprintf(f, "%s[%d, %d, %d, %.17g]", i ? ", " : "", nnp[i].a, nnp[i].b, nnp[i].dir, nnp[i].sgn);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"C_pairs\": [");
    if (do_pairs) {
        int np = (int)nnp.size();
        for (int i = 0; i < np; ++i) {
            std::fprintf(f, "%s[", i ? ", " : "");
            for (int j = 0; j < np; ++j) std::fprintf(f, "%s%.17g", j ? ", " : "", C[i * np + j]);
            std::fprintf(f, "]");
        }
    }
    std::fprintf(f, "]\n}\n");
    std::fclose(f);
    std::cerr << "DONE " << out_json << " E0=" << std::setprecision(14) << E0
              << " res0=" << std::setprecision(3) << res0
              << " S2_0=" << std::setprecision(6) << s2_0
              << " dt=" << (omp_get_wtime() - t0) << "s" << std::endl;
    return 0;
}
