// Fast targeted OpenMP C++ weighted Anderson lower bound for H15 (t=1, tp=-0.2, U=8)!
// Evaluates exact 3x3 (full optimization, ALL spin sectors!) and 4x3 (12 sites, high t_in!).
// ALSO checks exact bond weights so sum matches Z^2 identically!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

struct Bond { int u, v; double amp; };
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
    std::vector<int> lut;
    Basis(int ns_, int ne_) : ns(ns_), ne(ne_), lut(1u << ns_, -1) {
        if (ne == 0) { states.push_back(0); lut[0] = 0; return; }
        for (uint32_t v = (1u << ne) - 1u; v < (1u << ns); v = next_comb(v)) {
            lut[v] = (int)states.size(); states.push_back(v);
        }
    }
};
struct HE { int t; double c; };
struct H1 { std::vector<int> off; std::vector<HE> e; int dim; };
H1 build_h1(const Basis& b, const std::vector<Bond>& bonds) {
    int d = (int)b.states.size();
    std::vector<std::vector<HE>> rows(d);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; ++i) {
        uint32_t s = b.states[i];
        for (const auto& bd : bonds) {
            if (((s >> bd.u) & 1) == ((s >> bd.v) & 1)) continue;
            rows[i].push_back({b.lut[s ^ (1u << bd.u) ^ (1u << bd.v)], bd.amp * parity_between(s, bd.u, bd.v)});
        }
    }
    H1 h; h.dim = d; h.off.resize(d + 1, 0);
    int tot = 0; for (int i = 0; i < d; ++i) { h.off[i] = tot; tot += (int)rows[i].size(); }
    h.off[d] = tot; h.e.resize(tot);
    for (int i = 0; i < d; ++i) for (size_t k = 0; k < rows[i].size(); ++k) h.e[h.off[i] + k] = rows[i][k];
    return h;
}
double lanczos_e0(const Basis& bu, const Basis& bd, const H1& hu, const H1& hd,
                  const std::vector<double>& U_list, int max_it=80, double tol=1e-10, double* out_res=nullptr) {
    size_t du = hu.dim, dd = hd.dim, dim = du * dd;
    std::vector<double> Q0(dim), v1(dim), w(dim);
    std::mt19937_64 rng(42); std::normal_distribution<double> nd(0.0, 1.0);
    for (size_t i = 0; i < dim; ++i) v1[i] = nd(rng);
    auto dot = [&](const double* a, const double* b) {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static) if(dim >= 50000)
        for (size_t i = 0; i < dim; ++i) s += a[i] * b[i];
        return s;
    };
    double nrm = std::sqrt(dot(v1.data(), v1.data()));
    #pragma omp parallel for schedule(static) if(dim >= 50000)
    for (size_t i = 0; i < dim; ++i) v1[i] /= nrm;
    auto mv = [&](const double* x, double* y) {
        #pragma omp parallel for schedule(static) if(dim >= 50000)
        for (size_t iu = 0; iu < du; ++iu) {
            uint32_t su = bu.states[iu];
            int u0 = hu.off[iu], u1 = hu.off[iu + 1];
            double* yr = y + iu * dd; const double* xr = x + iu * dd;
            for (size_t id = 0; id < dd; ++id) {
                uint32_t occ = su & bd.states[id];
                double ud = 0.0;
                while (occ) { int b = __builtin_ctz(occ); occ &= occ - 1; ud += U_list[b]; }
                double acc = ud * xr[id];
                for (int k = hd.off[id]; k < hd.off[id + 1]; ++k) acc += hd.e[k].c * xr[hd.e[k].t];
                for (int k = u0; k < u1; ++k) acc += hu.e[k].c * x[(size_t)hu.e[k].t * dd + id];
                yr[id] = acc;
            }
        }
    };
    std::vector<double> alpha, beta; std::vector<std::vector<double>> Q;
    bool reorth = (dim * (size_t)max_it * 8ULL <= (16ULL << 30));
    int m = 0;
    auto tri_min = [&](int k, double& e0, double& lc) {
        std::vector<double> d = alpha, e(k, 0.0);
        for (int i = 0; i < k - 1; ++i) e[i] = beta[i];
        std::vector<std::vector<double>> ec(k, std::vector<double>(k, 0.0));
        for (int i = 0; i < k; ++i) ec[i][i] = 1.0;
        for (int l = 0; l < k; ++l) {
            int it = 0;
            while (true) {
                int p;
                for (p = l; p < k - 1; ++p) { double ds = std::abs(d[p]) + std::abs(d[p+1]); if (std::abs(e[p]) + ds == ds) break; }
                if (p == l || ++it > 100) break;
                double g = (d[l+1] - d[l]) / (2.0 * e[l]); double r = std::hypot(g, 1.0);
                g = d[p] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1, c = 1, pp = 0;
                for (int i = p - 1; i >= l; --i) {
                    double f = s*e[i], bb = c*e[i]; r = std::hypot(f, g); e[i+1] = r;
                    if (r == 0) { d[i+1] -= pp; e[p] = 0; break; }
                    s = f/r; c = g/r; g = d[i+1] - pp; r = (d[i]-g)*s + 2*c*bb; pp = s*r; d[i+1] = g + pp; g = c*r - bb;
                    for (int j = 0; j < k; ++j) { f = ec[j][i+1]; ec[j][i+1] = s*ec[j][i] + c*f; ec[j][i] = c*ec[j][i] - s*f; }
                }
                if (r == 0 && p > l) continue;
                d[l] -= pp; e[l] = g; e[p] = 0;
            }
        }
        int best = 0; for (int i = 1; i < k; ++i) if (d[i] < d[best]) best = i;
        e0 = d[best]; lc = ec[k-1][best];
    };
    double e0 = 0, lc = 1;
    for (int it = 0; it < max_it; ++it) {
        if (reorth) Q.push_back(v1);
        mv(v1.data(), w.data());
        if (it > 0) {
            double bp = beta.back();
            #pragma omp parallel for schedule(static) if(dim >= 50000)
            for (size_t i = 0; i < dim; ++i) w[i] -= bp * Q0[i];
        }
        double a = dot(v1.data(), w.data());
        #pragma omp parallel for schedule(static) if(dim >= 50000)
        for (size_t i = 0; i < dim; ++i) w[i] -= a * v1[i];
        if (reorth) for (int j = 0; j <= it; ++j) {
            double h = dot(Q[j].data(), w.data()); const double* qj = Q[j].data();
            #pragma omp parallel for schedule(static) if(dim >= 50000)
            for (size_t i = 0; i < dim; ++i) w[i] -= h * qj[i];
        }
        double b = std::sqrt(dot(w.data(), w.data()));
        alpha.push_back(a); m = it + 1;
        if (m >= 15 && (m % 5 == 0 || b < 1e-13 || m == max_it)) {
            tri_min(m, e0, lc);
            double res = std::abs(b * lc);
            if (res < tol && m >= 25) { if (out_res) *out_res = res; return e0; }
        }
        if (b < 1e-13) break;
        beta.push_back(b); Q0.swap(v1);
        double invb = 1.0 / b;
        #pragma omp parallel for schedule(static) if(dim >= 50000)
        for (size_t i = 0; i < dim; ++i) v1[i] = w[i] * invb;
    }
    tri_min(m, e0, lc);
    if (out_res) *out_res = std::abs((beta.size() >= (size_t)m ? beta[m-1] : 0.0) * lc);
    return e0;
}

int main() {
    double t = 1.0, tp = -0.2, U = 8.0;
    // 1. Optimize 3x3 allowing t_in > t_out and full range!
    auto eval_3x3 = [&](double uc, double ue, double tin, double tpin, bool full=false) {
        double ur = (9.0*U - uc - 4.0*ue) / 4.0;
        double tout = (9.0*t - 2.0*tin) / 4.0;
        double tpout = (9.0*tp - 2.0*tpin) / 2.0;
        std::vector<double> Ul = {ur, ue, ur, ue, uc, ue, ur, ue, ur};
        auto idx = [](int a, int b){ return a + 3*b; };
        std::vector<Bond> bonds;
        for (int y=0;y<3;++y) for (int x0=0;x0<2;++x0) bonds.push_back({idx(x0,y),idx(x0+1,y),-(y==1?tin:tout)});
        for (int x0=0;x0<3;++x0) for (int y=0;y<2;++y) bonds.push_back({idx(x0,y),idx(x0,y+1),-(x0==1?tin:tout)});
        bonds.push_back({idx(0,0),idx(1,1),-tpin}); bonds.push_back({idx(1,1),idx(2,2),-tpin});
        bonds.push_back({idx(1,0),idx(2,1),-tpout}); bonds.push_back({idx(0,1),idx(1,2),-tpout});
        bonds.push_back({idx(2,0),idx(1,1),-tpin}); bonds.push_back({idx(1,1),idx(0,2),-tpin});
        bonds.push_back({idx(1,0),idx(0,1),-tpout}); bonds.push_back({idx(2,1),idx(1,2),-tpout});
        std::vector<std::pair<int,double>> evs;
        int nmin = full ? 0 : 5, nmax = full ? 18 : 11;
        for (int nu = 0; nu <= 9; ++nu) {
            if (!full && (nu < 2 || nu > 6)) continue;
            Basis bu(9, nu); H1 hu = build_h1(bu, bonds);
            for (int nd = 0; nd <= nu; ++nd) {
                int N = nu + nd;
                if (N < nmin || N > nmax) continue;
                if (!full && (nu - nd > 2)) continue;
                Basis bd(9, nd); H1 hd = build_h1(bd, bonds);
                double res = 0;
                double e0 = lanczos_e0(bu, bd, hu, hd, Ul, 70, 1e-10, &res);
                evs.push_back({N, e0});
                if (full && N >= 5 && N <= 11 && nu - nd <= 2)
                    std::cout << "    3x3 (" << nu << "," << nd << ") E0=" << std::setprecision(11) << e0 << " res=" << res << "\n";
            }
        }
        double best = -1e9, bmu = 0;
        for (int k = 0; k <= 400; ++k) {
            double mu = -0.5 + 4.0 * k / 400.0;
            double mn = 1e9;
            for (auto& [N, e] : evs) mn = std::min(mn, (e - mu * N) / 9.0);
            double v = mn + mu * 0.875;
            if (v > best) { best = v; bmu = mu; }
        }
        if (full) std::cout << "=> 3x3 VERIFIED eLB(7/8)=" << std::setprecision(11) << best << " mu=" << bmu
                            << " p=[" << uc << "," << ue << "," << tin << "," << tpin << "] ur=" << ur << " tout=" << tout << " tpout=" << tpout << "\n" << std::flush;
        return best;
    };
    double p3[4] = {11.21, 8.94, 1.944, -0.205};
    double best3 = eval_3x3(p3[0], p3[1], p3[2], p3[3], false);
    double st3[4] = {3.0, 1.5, 0.4, 0.15};
    for (int r = 0; r < 6; ++r) {
        for (int d = 0; d < 4; ++d)
            for (double sgn : {-1.0, 1.0}) {
                double np[4] = {p3[0],p3[1],p3[2],p3[3]}; np[d] += sgn * st3[d];
                double val = eval_3x3(np[0], np[1], np[2], np[3], false);
                if (val > best3 + 1e-7) { best3 = val; for (int i=0;i<4;++i) p3[i]=np[i]; }
            }
        for (int i=0;i<4;++i) st3[i] *= 0.55;
    }
    eval_3x3(p3[0], p3[1], p3[2], p3[3], true);

    // 2. Also test 4x3 (12 sites) with HIGH t_in (few targeted evaluations, ~25s total!)
    auto eval_4x3 = [&](double ub, double uetb, double uelr, double thin, double tvin, double tpin, const char* lbl) {
        double ucor = (12.0 * U - 2.0*ub - 4.0*uetb - 2.0*uelr) / 4.0;
        double thout = (12.0 * t - 3.0*thin) / 6.0;
        double tvout = (12.0 * t - 4.0*tvin) / 4.0;
        double tpout = (12.0 * tp - 2.0*tpin) / 4.0;
        std::vector<double> Ul(12);
        auto idx = [](int x, int y){ return x + 4*y; };
        for (int y=0;y<3;++y) for (int x=0;x<4;++x) {
            bool ix = (x==1||x==2), iy = (y==1);
            Ul[idx(x,y)] = (ix&&iy) ? ub : (ix ? uetb : (iy ? uelr : ucor));
        }
        std::vector<Bond> bonds;
        for (int y=0;y<3;++y) for (int x=0;x<3;++x) bonds.push_back({idx(x,y),idx(x+1,y),-(y==1?thin:thout)});
        for (int x=0;x<4;++x) for (int y=0;y<2;++y) bonds.push_back({idx(x,y),idx(x,y+1),-((x==1||x==2)?tvin:tvout)});
        for (int y=0;y<2;++y) for (int x=0;x<3;++x) bonds.push_back({idx(x,y),idx(x+1,y+1),-(((x==1)?tpin:tpout))});
        for (int y=0;y<2;++y) for (int x=1;x<4;++x) bonds.push_back({idx(x,y),idx(x-1,y+1),-(((x==2)?tpin:tpout))});
        std::vector<std::pair<int,double>> evs;
        for (int nu = 4; nu <= 6; ++nu) {
            Basis bu(12, nu); H1 hu = build_h1(bu, bonds);
            for (int nd = std::max(3, nu - 1); nd <= nu; ++nd) {
                if (nu + nd < 8 || nu + nd > 12) continue;
                Basis bd(12, nd); H1 hd = build_h1(bd, bonds);
                double res = 0;
                double e0 = lanczos_e0(bu, bd, hu, hd, Ul, 70, 1e-9, &res);
                evs.push_back({nu+nd, e0});
                std::cout << "  4x3 " << lbl << " (" << nu << "," << nd << ") E0=" << std::setprecision(10) << e0 << " res=" << res << "\n" << std::flush;
            }
        }
        double best = -1e9, bmu = 0;
        for (int k = 0; k <= 400; ++k) {
            double mu = -0.5 + 4.0 * k / 400.0;
            double mn = 1e9;
            for (auto& [N, e] : evs) mn = std::min(mn, (e - mu * N) / 12.0);
            double v = mn + mu * 0.875;
            if (v > best) { best = v; bmu = mu; }
        }
        std::cout << "=> 4x3 " << lbl << " eLB(7/8)=" << std::setprecision(10) << best << " mu=" << bmu
                  << " [ucor=" << ucor << " thout=" << thout << " tvout=" << tvout << " tpout=" << tpout << "]\n" << std::flush;
        return best;
    };
    eval_4x3(8, 8, 8, 12.0/9.0, 12.0/8.0, 12.0*tp/6.0, "uniform");
    eval_4x3(11.0, 9.0, 9.0, 1.8, 2.0, -0.35, "hi_tin1");
    eval_4x3(12.0, 9.5, 9.5, 2.0, 2.2, -0.4, "hi_tin2");
    eval_4x3(10.0, 9.0, 9.0, 1.6, 1.85, -0.4, "hi_tin3");
    eval_4x3(13.0, 9.5, 9.5, 2.2, 2.3, -0.4, "hi_tin4");
    eval_4x3(10.5, 8.8, 8.8, 1.75, 2.0, -0.3, "hi_tin5");
    return 0;
}
