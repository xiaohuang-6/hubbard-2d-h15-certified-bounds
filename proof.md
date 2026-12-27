# Rigorous Infinite-Lattice Energy and $d$-Wave Pairing Bounds and Exact Cluster Benchmarks for the 2D $t$-$t'$ Hubbard Model (`PC-4354`, Block `H15`)

## 1. Problem Setup and Exact Conventions

We study the two-dimensional single-band Hubbard model on $\mathbb{Z}^2$ at `PC-4354` collection block **H15** (*With diagonal hopping $-0.2$*):
$$H = -t \sum_{\langle i,j \rangle,\sigma} \bigl(c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.}\bigr) - t' \sum_{\langle\langle i,j \rangle\rangle,\sigma} \bigl(c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.}\bigr) + U \sum_i n_{i\uparrow} n_{i\downarrow},$$
with $t = 1$, $t' = -0.2$, $U = 8$, average filling $n = N/|\Lambda| = 7/8$ (hole doping $\delta = 1/8$), and temperature $T = 0$.

The bond-singlet and site-centered $d$-wave pairing operators are
$$s_{ij} = \frac{c_{i\uparrow} c_{j\downarrow} - c_{i\downarrow} c_{j\uparrow}}{\sqrt{2}}, \qquad \Delta_x = \frac{1}{4}\sum_{e \in \{\pm\hat{x},\pm\hat{y}\}} \eta_e s_{x, x+e}, \qquad \eta_{\pm\hat{x}} = +1,\; \eta_{\pm\hat{y}} = -1.$$
On a periodic $L \times L$ torus, define the pair structure factor and asymptotic amplitude
$$P_L(q) = \frac{1}{L^4}\sum_{x,y} e^{i q\cdot(x - y)} \langle \Delta_x^\dagger \Delta_y \rangle, \qquad P_L \equiv P_L(0), \qquad A_q = 2\limsup_{L\to\infty}\bigl(\sup P_L(q)\bigr)^{1/2},$$
where the supremum runs over sequences of states at filling $n = 7/8$ with energy per site converging to the thermodynamic ground-state energy density $e_{\mathrm{gs}}(7/8)$. The connected correlator subtracts the Wick (disconnected) contraction
$$F(x,y) = \frac{1}{16}\sum_{e_1,e_2}\eta_{e_1}\eta_{e_2} \cdot \frac{1}{2}\Bigl[\rho_\uparrow(k,i)\rho_\downarrow(l,j) + \rho_\downarrow(k,i)\rho_\uparrow(l,j) + \rho_\uparrow(l,i)\rho_\downarrow(k,j) + \rho_\downarrow(l,i)\rho_\uparrow(k,j)\Bigr],$$
where $(i,j) = (x, x+e_1)$, $(k,l) = (y, y+e_2)$, and $\rho_\sigma(a,b) = \langle c^\dagger_{b\sigma} c_{a\sigma}\rangle$, giving $C_{\mathrm{conn}}(x,y) = \langle \Delta_x^\dagger \Delta_y\rangle - F(x,y)$ and the long-range mean $Q_L(r_c)$ over separations with torus distance $\ge r_c = d_{\max}/2$ ($r_c = \sqrt{2}$ on $4\times 4$).

**Convention disambiguation vs. `#7185`:** For the $(0,\pi)$ pair-density-wave channel, the H15 site-centered operator $\Delta_x^{(0,\pi)} = (-1)^{x_y}\Delta_x$ retains *only horizontal* bonds after summing over $x$, whereas `#7185`'s `pi(d)` uses *vertical bonds alone* with factor $(-1)^{y+w}$ and no $1/4$ site-centered factor. Both observables are computed separately on the $4\times 4$ torus; our infinite-lattice SOS bound for $q = (0,\pi)$ strictly bounds the H15 site-centered amplitude $A_{0,\pi}^{\mathrm{site}}$. Likewise, in `#7185`'s `torus_4x4_exact.json`, `G` is the raw correlator and `G - F` is the connected correlator.

---

## 2. Theorem 1 — Certified Infinite-Lattice Energy Interval and Chemical-Potential Bracket

**Theorem 1.** *At $(t, t', U) = (1, -0.2, 8)$ and $T = 0$, the thermodynamic ground-state energy density $e_{\mathrm{gs}}(n)$ of the 2D Hubbard model on $\mathbb{Z}^2$ satisfies:*
1. *(Weyl-certified lower bound)* $e_{\mathrm{gs}}(7/8) \ge -0.978433239679$.
2. *(MPS + disjoint seam-gate upper bounds & certified $n=1$ $2\times 2$ Néel HF)* $e_{\mathrm{gs}}(n) \le e_{\mathrm{UB}}(n)$ with verified open-strip MPS + disjoint vertical seam-gate bounds at $n \in \{1/2, 3/4, 7/8, 1\}$ (strictly beating infinite-lattice Bloch UHF at $n = 1/2, 3/4, 7/8$; at $n = 1$, the saved $6\times 4$ MPS+seam state gives $-0.455876$, which is $+0.0100$ above Bloch UHF) plus a 60-dps `flint.arb`-certified infinite-lattice $2\times 2$ Néel Hartree–Fock bound $e_{\mathrm{gs}}(1) \le -0.4658469831$ (agreeing with Bloch UHF $-0.465878$).
3. *(Self-contained chemical-potential bracket)* Every subgradient $\mu_0 \in \partial e_{\mathrm{gs}}(7/8)$ lies unconditionally in $[\mu_{\min}, \mu_{\max}] \subseteq [-0.388162,\; +4.100690]$, where
   $$\mu_{\min} = \frac{e_{\mathrm{LB}}(7/8) - e_{\mathrm{UB}}(1/2)}{3/8}, \qquad \mu_{\max} = \frac{e_{\mathrm{UB}}(1) - e_{\mathrm{LB}}(7/8)}{1/8},$$
   using the MPS+seam bound at $n = 1/2$ and the `flint.arb`-certified $2\times 2$ Néel HF bound at $n = 1$.

### Proof of Part 1 (Weighted $3\times 3$ Anderson Decomposition + Complete $D_4 \times \mathbb{Z}_2$ Weyl Certification)

Tile $\mathbb{Z}^2$ with all $\mathbb{Z}^2$-translates of the $3\times 3$ open cluster $C = \{0,1,2\}^2$, assigning center weight $u_c$, edge-midpoint weight $u_e$, corner weight $u_r$, interior nearest-neighbor hopping weight $t_{\mathrm{in}}$, boundary nearest-neighbor weight $t_{\mathrm{out}}$, center-to-corner diagonal weight $t'_{\mathrm{in}}$, and edge-to-edge diagonal weight $t'_{\mathrm{out}}$. Counting translates per site and per bond yields the exact operator identity $\sum_{a\in\mathbb{Z}^2} \tau_a(H_C) = 9 H_{\mathbb{Z}^2}$ whenever
$$u_c + 4u_e + 4u_r = 9U = 72, \qquad 2t_{\mathrm{in}} + 4t_{\mathrm{out}} = 9t = 9, \qquad 2t'_{\mathrm{in}} + 2t'_{\mathrm{out}} = 9t' = -1.8.$$
For our optimized interior-heavy rational parameters
$$(u_c, u_e, u_r) = (14.6921,\; 8.8645,\; 5.462475), \quad (t_{\mathrm{in}}, t_{\mathrm{out}}) = (2.1841,\; 1.15795), \quad (t'_{\mathrm{in}}, t'_{\mathrm{out}}) = (-0.4966,\; -0.4034),$$
all three conservation equations hold identically and $u_c, u_e, u_r > 0$. By translation invariance and positivity of every sub-cluster remainder, for any $\mu \in \mathbb{R}$,
$$e_{\mathrm{gs}}(7/8) - \frac{7}{8}\mu \ge \frac{1}{9} \min_{0 \le n_\uparrow, n_\downarrow \le 9} \bigl(E_0(H_C; n_\uparrow, n_\downarrow) - \mu(n_\uparrow + n_\downarrow)\bigr).$$

By spin-flip symmetry, it suffices to certify all **55** sectors with $0 \le n_\downarrow \le n_\uparrow \le 9$. In each sector, `src/cert_anderson_3x3_weyl.py` decomposes the full Hilbert space of dimension $\binom{9}{n_\uparrow}\binom{9}{n_\downarrow}$ into orthogonal real irreducible subspaces of $D_4$ (projectors `A1`, `A2`, `B1`, `B2`, and the two $C_2 = -1$ partner sectors `Emx+`, `Emx-`), further split by $\mathbb{Z}_2$ spin-flip when $n_\uparrow = n_\downarrow$. Completeness is asserted identically via $\sum \dim(\text{irrep}) = \binom{9}{n_\uparrow}\binom{9}{n_\downarrow}$ in every sector. On each block (maximum reduced dimension `3960`), dense `np.linalg.eigh` produces $(d, V)$, and symmetric backward-error / Weyl perturbation gives the rigorous eigenvalue lower bound (zero missed eigenvalues)
$$E_0(\text{irrep}) \ge d_0 - \varepsilon_{\mathrm{Weyl}}, \qquad \varepsilon_{\mathrm{Weyl}} = \|HV - VD\|_F(1+\eta) + \bigl(\|H\|_F + (2+\eta)\|D\|_\infty\bigr)\eta + \delta_{\mathrm{sym}} \cdot d_{\mathrm{irrep}},$$
where $\eta = \|V^T V - I\|_F < 0.1$ and $\delta_{\mathrm{sym}} = \max|H - H^T|$. At $\mu = 0.9825$, across all 55 sectors, $\max \varepsilon_{\mathrm{Weyl}} = 3.12 \times 10^{-10}$, proving
$$c_{\mathrm{grand}} \ge -1.838120739679, \qquad e_{\mathrm{gs}}(7/8) \ge -0.9784332396792811.$$

| Anderson cluster | Params / Method | Certification | $e_{\mathrm{LB}}(7/8)$ |
| :--- | :--- | :--- | ---: |
| $2\times 2$ uniform | standard | exact | $-1.144204$ |
| $3\times 2$ uniform | standard | exact | $-1.092083$ |
| $4\times 2$ weighted | optimized | Lanczos (unw.) | $-1.077179$ |
| $3\times 3$ uniform | standard | exact | $-1.031709$ |
| **$3\times 3$ weighted** | $(14.6921, 8.8645, 2.1841, -0.4966)$, $\mu=0.9825$ | **All-55-sector $D_4\times\mathbb{Z}_2$ Weyl ($\le 3.12\times 10^{-10}$)** | **$-0.978433$** |
| $4\times 3$ weighted | $(11, 8.1, 8.7, 1.8, 1.775, -0.425)$, $\mu=1.205$ | Lanczos estimate only (`res <= 0.0282`) | $-0.938099$ |

*Only the Weyl-certified $3\times 3$ bound ($-0.978433$) enters Theorem 1 and all subsequent certified bounds; the $4\times 3$ Lanczos value is reported strictly as non-certified context.*

### Proof of Part 2 (Open $L_x \times 4$ Strip MPS + Strictly Disjoint 2-Site Vertical Seam Gates & Certified $n=1$ $2\times 2$ Néel HF)

Tile $\mathbb{Z}^2$ periodically with identical copies of a normalized open $L_x \times 4$ strip MPS $|\psi\rangle$ (with exact $U(1)_\uparrow \times U(1)_\downarrow$ conservation and zero pinning field `edge_h = 0`), optionally spin-flipped by the exact fermionic unitary $S$ ($c^\dagger_\uparrow \leftrightarrow c^\dagger_\downarrow$, $S|0\rangle=|0\rangle$, $S|\uparrow\rangle=|\downarrow\rangle$, $S|\downarrow\rangle=|\uparrow\rangle$, $S|\uparrow\downarrow\rangle = -|\uparrow\downarrow\rangle$) on alternating vertical strip rows (`spin_flip_alt`). Along every even vertical seam $(2k, 2k+1)$ connecting $y = L_y - 1$ of strip $2k$ (unflipped) to $y = 0$ of strip $2k+1$ (spin-flipped), apply the orthogonal 2-site gate $U_y = \exp(\sum_k \theta_k K_k) \in SO(16)$ (conserving $n_\uparrow, n_\downarrow$ and fermion parity) to every pair $((x, L_y-1)_{2k}, (x, 0)_{2k+1})$; along every odd seam $(2k+1, 2k+2)$, apply the spin-flipped gate $S^{\otimes 2} U_y S^{\otimes 2}$. By spin-flip invariance of $H$, every even and odd seam has identical energy (explicitly asserted to $< 10^{-12}$ in `src/verify_eub_mps.py`). Because all seam gates act on pairwise disjoint 2-site pairs, $|\Psi\rangle$ is exactly normalized, retains exact average filling $n = (n_\uparrow + n_\downarrow)/(L_x L_y)$, and has exact energy per site computable solely from the strip's bare MPO energy and 1-site/2-site boundary RDMs.

**Revision-1 bugfixes and exact 8-site ED regression test:** Two bugs identified in review of the initial seam-energy evaluator (`src/seam_gates_h15.py` and `src/verify_eub_mps.py`) were fixed: (i) `rdm_to_spin_flip` previously omitted the fermion sign $-1$ on the doubly occupied basis state $|\uparrow\downarrow\rangle = c^\dagger_\uparrow c^\dagger_\downarrow|0\rangle$ (fixed to $S_1 \rho S_1^T$ and $(S_1\otimes S_1)\rho(S_1\otimes S_1)^T$); and (ii) `rdm_v_bot` passed sites `(x, 0), (x, 1)` instead of interior site first `(x, 1), (x, 0)` as required by `ie_b`. Re-evaluating the saved revision-0 states at the *old* gate angles gives $-0.830296$, $-0.760780$, $-0.652562$, and $-0.050124$ (averaging the two seam orientations) at $n = 1/2, 3/4, 7/8, 1$, confirming the review finding. Re-optimizing `theta_y` on the same saved MPS tensors with the corrected evaluator yields the strictly verified bounds below (all symmetric superexchange-like angles with `gate_orth_err < 1e-12`). Both `eval_seam_from_mps` and `seam_gates_h15.build_seam_energy_evaluator` are now verified directly inside `verify.sh` by an **exact 8-site ($2\times 2 + 2\times 2 \to$ open $2\times 4$) ED regression test** across 6 cases covering `sf=0/1`, balanced `(2,2)` and imbalanced `(3,1),(3,2),(2,1)` sectors, both snake orderings (exercising both `sw=False/True`), and odd-seam equivalence `S2 @ Ug @ S2` (`max_err = 6.22e-15`).

| Filling $n$ | State / Strip ($L_x\times L_y$, $n_\uparrow, n_\downarrow$) | `sf` | Bare $E/(L_x L_y)$ | Seam $\delta_y$ | **Certified $e_{\mathrm{UB}}(n)$** | Bloch UHF $e_{\mathrm{UB}}$ | Diff vs. UHF |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| $1/2$ | $6\times 4$ $(6,6)$, $m=200$ | 1 | $-0.829966$ | $-0.002906$ | **$-0.832872$** | $-0.783033$ | $-0.0498$ |
| $3/4$ | $4\times 4$ $(6,6)$, $m=200$ | 1 | $-0.756657$ | $-0.010257$ | **$-0.766915$** | $-0.666807$ | $-0.1001$ |
| $7/8$ | $8\times 4$ $(14,14)$, $m=320$ | 1 | $-0.645677$ | $-0.013037$ | **$-0.658714$** | $-0.534022$ | $-0.1247$ |
| $1$ | $6\times 4$ $(12,12)$, $m=200$ | 1 | $-0.437178$ | $-0.018698$ | $-0.455876$ | $-0.465878$ | $+0.0100$ (above UHF) |
| $1$ | **Infinite-lattice $2\times 2$ Néel HF ($\Delta = 3.57117$)** | — | — | — | **$-0.465847$** | $-0.465878$ | $+0.00003$ (rigorous `arb` box) |

At $n = 1$, the saved open $6\times 4$ MPS+seam state does **not** beat infinite-lattice Bloch UHF (it lies $+0.0100$ above UHF because open $x$-boundaries and a shallow 2-site vertical gate leave boundary energy penalties in the Mott insulator). For the exact certified upper bound at $n = 1$, we therefore use the infinite-lattice ground state $|\Phi_\Delta\rangle$ of the 2-sublattice Néel mean-field Hamiltonian $H_{\mathrm{MF}} = H_{\mathrm{kin}} - \Delta \sum_i (-1)^{x_i+y_i}(n_{i\uparrow} - n_{i\downarrow})$ at $\Delta = 3.57117$. Because $\Delta > 4|t'| = 0.8$, the lower band $E_-(k) = -4t'\cos k_x\cos k_y - \sqrt{\epsilon_k^2 + \Delta^2}$ ($\epsilon_k = -2t(\cos k_x+\cos k_y)$) is separated from $E_+(k)$ by a strict band gap $\ge 2(\Delta - 0.8) = 5.5423 > 0$, so filling $E_-(k)$ produces a unique Slater determinant at exact filling $n = 1$ on $\mathbb{Z}^2$. By Wick's theorem and $\int_{[-\pi,\pi]^2}(-4t'\cos k_x\cos k_y)\,d^2k = 0$, its exact energy density is
$$e_{\mathrm{Neel}}(\Delta) = -\langle \sqrt{\epsilon_k^2 + \Delta^2}\rangle + \Delta m(\Delta) + \frac{U}{4}\bigl(1 - m(\Delta)^2\bigr), \qquad m(\Delta) = \left\langle \frac{\Delta}{\sqrt{\epsilon_k^2 + \Delta^2}}\right\rangle,$$
where $\langle\cdot\rangle = \pi^{-2}\int_{[0,\pi]^2}(\cdot)\,d^2k$. Evaluating both integrals via a symmetric $512\times 512$ midpoint sum in 60-dps `flint.arb` with rigorous global 2nd-order Taylor error enclosures (`verify.py:certify_neel_hf_arb`, validated against exact $6\times 6$ real-space Slater determinants to `5.55e-17` and `acb.integral` `-0.465877964782`) certifies **$e_{\mathrm{gs}}(1) \le -0.4658469831$**.

### Proof of Part 3 (Self-Contained Chemical-Potential Bracket)

Because $e_{\mathrm{gs}}(n)$ is convex on $[0, 2]$ (by block-averaging trial states on large boxes with negligible boundary energy), any subgradient $\mu_0 \in \partial e_{\mathrm{gs}}(7/8)$ satisfies $e_{\mathrm{gs}}(n') \ge e_{\mathrm{gs}}(7/8) + \mu_0(n' - 7/8)$ for all $n' \in [0, 2]$. Substituting $n' = 1/2$ and $n' = 1$ gives
$$\mu_0 \ge \frac{e_{\mathrm{gs}}(7/8) - e_{\mathrm{gs}}(1/2)}{3/8} \ge \frac{e_{\mathrm{LB}}(7/8) - e_{\mathrm{UB}}(1/2)}{3/8}, \qquad \mu_0 \le \frac{e_{\mathrm{gs}}(1) - e_{\mathrm{gs}}(7/8)}{1/8} \le \frac{e_{\mathrm{UB}}(1) - e_{\mathrm{LB}}(7/8)}{1/8}.$$
From $e_{\mathrm{LB}}(7/8) \ge -0.978433239679$, corrected $e_{\mathrm{UB}}(1/2) \le -0.8328723795$, and `flint.arb`-certified $2\times 2$ Néel HF $e_{\mathrm{UB}}(1) \le -0.4658469831$, this yields $[\mu_{\min}, \mu_{\max}] \subseteq [-0.38816229,\; +4.10069005]$ (note $\mu_{\min} > -0.39$, while $\mu_{\max}$ lies $0.2007$ above $+3.90$). $\square$

---

## 3. Theorem 2 — Exact $(\pi,\pi)$ Identity, Density-Only Ceilings, and 60-dps `flint.arb` Primal SOS Pairing Ceilings

**Theorem 2.**
1. *(Exact $(\pi,\pi)$ cancellation)* On any periodic $L \times L$ torus with even $L$ (and on $\mathbb{Z}^2$ in the thermodynamic limit),
   $$\sum_x (-1)^{x_x + x_y} \Delta_x \equiv 0,$$
   so $P_L(\pi,\pi) \equiv 0$ identically and $A_{\pi,\pi} = 0$.
2. *(Exact density-only ceilings)* For all states on $\mathbb{Z}^2$ (independent of $t, t', U, n$),
   $$A_{0,0} \le \frac{4\sqrt{2}}{\pi^2} \approx 0.5731591683, \qquad A_{0,\pi}^{\mathrm{site}} \le \frac{\sqrt{2}}{\pi} \approx 0.4501581581.$$
3. *(Unconditional, phase-separation-proof 60-dps `flint.arb` primal SOS ceilings)* For any $\mu_0 \in \partial e_{\mathrm{gs}}(7/8)$ and $h > 0$, define $c(\mu, h) = \inf_{\rho} \lim_{L\to\infty} |\Lambda_L|^{-1}\operatorname{Tr}[\rho(H - \mu N - h X_L^{(q)})]$ with $X_L^{(q)} = \bar\Delta_L^{(q)} + (\bar\Delta_L^{(q)})^\dagger$. Over certified vertices $\mu_0 < \dots < \mu_k$ directly enclosing $[\mu_{\min}, \mu_{\max}]$ ($\mu_0 \le \mu_{\min}$, $\mu_k \ge \mu_{\max}$) at fixed $h$, concavity of $c(\mu, h)$ in $\mu$ provides affine secant lower bounds on $[\mu_0, \mu_k]$, yielding
   $$A_q(7/8) \le \max_{0 \le i \le k} \frac{e_{\mathrm{UB}}(7/8) - \frac{7}{8}\mu_i - c_{\mathrm{cert}}(\mu_i, h)}{h},$$
   where every $c_{\mathrm{cert}}(\mu_i, h) \le c(\mu_i, h)$ is a 60-dps `flint.arb`-certified primal SOS lower bound using stationarity commutators with the **full** grand-canonical operator $K = H - \mu_i N - h X_L^{(q)}$.

### Proof of Parts 1 and 2

For Part 1, every horizontal bond $b = (x, x+\hat{x})$ receives contributions only from site $x$ (with $\eta_{+\hat{x}} = +1$, phase $(-1)^{x_x+x_y}$) and site $x+\hat{x}$ (with $\eta_{-\hat{x}} = +1$, phase $(-1)^{x_x+1+x_y}$), which cancel identically; every vertical bond cancels similarly since $\eta_{\pm\hat{y}} = -1$. `src/certify_sos_fast.py` verifies this symbolically in exact integer canonical-monomial arithmetic on the $4\times 4$ periodic torus.

For Part 2, Fourier transforming $c_{x\sigma} = |\Lambda|^{-1/2}\sum_k e^{ik\cdot x} c_{k\sigma}$ yields
$$\bar\Delta_L^{(0,0)} = \frac{1}{\sqrt{2}|\Lambda|}\sum_k (\cos k_x - \cos k_y)\,c_{-k\uparrow} c_{k\downarrow}, \qquad \bar\Delta_L^{(0,\pi)} = \frac{1}{\sqrt{2}|\Lambda|}\sum_k \cos k_x\,c_{(0,\pi)-k,\uparrow} c_{k\downarrow}.$$
Because $\|c_{k'\uparrow}c_{k\downarrow} + c_{k\downarrow}^\dagger c_{k'\uparrow}^\dagger\|_{\mathrm{op}} = 1$ for every pair $(k', k)$,
$$\|X_L^{(0,0)}\|_{\mathrm{op}} \le \frac{1}{\sqrt{2}}\int_{[-\pi,\pi]^2} |\cos k_x - \cos k_y|\frac{d^2 k}{(2\pi)^2} = \frac{4\sqrt{2}}{\pi^2}, \qquad \|X_L^{(0,\pi)}\|_{\mathrm{op}} \le \frac{1}{\sqrt{2}}\int_{-\pi}^{\pi} |\cos k_x|\frac{dk_x}{2\pi} = \frac{\sqrt{2}}{\pi}.$$

### Proof of Part 3 (Canonical-to-Grand-Canonical Step + Sound Continuous-BZ Quadtree SOS)

**Canonical-to-grand-canonical reduction (no gap or phase-separation assumption).** Let $\psi_L$ be any sequence of normalized states at filling $n = 7/8$ with $\langle \psi_L | H | \psi_L\rangle / |\Lambda_L| \to e_{\mathrm{gs}}(7/8)$ and $\langle \psi_L | (\bar\Delta_L^{(q)})^\dagger \bar\Delta_L^{(q)} | \psi_L \rangle \to P_\infty$. Write $X_L = \bar\Delta_L^{(q)} + (\bar\Delta_L^{(q)})^\dagger$ and $Y_L = -i(\bar\Delta_L^{(q)} - (\bar\Delta_L^{(q)})^\dagger)$ (working after the unitary gauge transformation $c_{x\downarrow} \mapsto (-1)^{x_y} c_{x\downarrow}$ when $q = (0,\pi)$, which restores translation invariance with `sy = -1` on vertical and diagonal $\downarrow$ hoppings). Let $\mu_0 \in \partial e_{\mathrm{gs}}(7/8)$ and $B_L = H - \mu_0 N - E_0^{\mathrm{gc}}(L) \ge 0$; then $\langle \psi_L | B_L | \psi_L\rangle = \delta_L |\Lambda_L|$ with $\delta_L \to 0$. Since $\|[X_L, Y_L]\|_{\mathrm{op}} = O(|\Lambda_L|^{-1})$, every subsequential weak limit of the joint spectral functionals of $(X_L, Y_L)$ defines a Borel probability measure $\nu$ on a compact disk with $\int (x^2 + y^2)\,d\nu = 4P_\infty$. Hence there exists $(x_0, y_0) \in \mathrm{supp}(\nu)$ with $r_0 = \sqrt{x_0^2 + y_0^2} \ge 2\sqrt{P_\infty}$. Rotating $\psi_L$ by the $U(1)$ gauge $e^{i(\theta/2)N}$ (which commutes with $H, N$) puts $(x_0, y_0) = (r_0, 0)$. For any $\varepsilon > 0$, choose a finite smooth partition of unity $\sum_{j=1}^m M_j^2 = I$ built from Hermitian bumps in $(X_L, Y_L)$ such that $M_1$ is supported near $(r_0, 0)$ with $\liminf_L \|M_1 \psi_L\|^2 > 0$. By the double-commutator identity $\sum_j \langle M_j B_L M_j \rangle = \langle B_L \rangle - \frac{1}{2}\sum_j \langle [M_j, [M_j, B_L]]\rangle$ and $\|[X_L, [X_L, H - \mu_0 N]]\|_{\mathrm{op}} = O(|\Lambda_L|^{-1})$ (similarly for $Y_L$), positivity $B_L \ge 0$ implies
$$\frac{\langle M_1\psi_L | B_L | M_1\psi_L\rangle}{|\Lambda_L|\,\|M_1\psi_L\|^2} \le \frac{\delta_L + O(m |\Lambda_L|^{-2})}{\|M_1\psi_L\|^2} \xrightarrow{L\to\infty} 0,$$
while $\langle M_1\psi_L | X_L | M_1\psi_L\rangle / \|M_1\psi_L\|^2 \ge r_0 - \varepsilon - o(1) \ge 2\sqrt{P_\infty} - \varepsilon - o(1)$. Testing $c(\mu_0, h)$ on the normalized states $M_1\psi_L / \|M_1\psi_L\|$ and letting $L \to \infty$, then $\varepsilon \to 0$, gives $h \cdot 2\sqrt{P_\infty} \le e_{\mathrm{gs}}(7/8) - \frac{7}{8}\mu_0 - c(\mu_0, h)$. Finally, $c(\mu, h)$ is an infimum of affine functions of $\mu$ and hence **concave** in $\mu$. Therefore, on each subinterval $[\mu_i, \mu_{i+1}]$, the affine secant lower bound $L(\mu) \le c(\mu, h)$ implies that $\mu \mapsto (e_{\mathrm{UB}} - \frac{7}{8}\mu - L(\mu))/h$ is affine and attains its maximum at the endpoints $\mu_i, \mu_{i+1}$.

**Primal SOS certification in 60-dps `flint.arb` (`src/certify_sos_v3.py`).** Each certificate decomposes the symmetrized shifted Hamiltonian density as
$$\mathcal{S}_G\Bigl[h_0(\mu, h) - \sum_b \sum_{i,j} M^{(b)}_{ij} O^{(b)\dagger}_i O^{(b)}_j - \sum_{a,b} \sum_{r} G^{(r)}_{ab} T_a^\dagger \tau_r(T_b) - \sum_\ell \alpha_\ell [H_{\mathrm{loc}} - \mu N_{\mathrm{loc}} - h X_{\mathrm{loc}}^{(q)}, B_\ell]\Bigr] = c_{\mathrm{raw}} \cdot I + R,$$
where $G$ is $D_4 \times SU(2) \times \mathbb{Z}_2^{\dagger}$ ($|G| = 32$) for $q = (0,0)$ and $D_2 \times \mathbb{Z}_2^{\dagger}$ ($|G| = 8$) for $q = (0,\pi)$ site-centered, and `h_0` includes exact coefficient $-h/(2\sqrt{2})$ on horizontal/vertical bonds (for $q=(0,0)$) or horizontal bonds only with `sy = -1` on vertical/diagonal $\downarrow$ hoppings (for $q=(0,\pi)$). Notice the stationarity terms use the **full** operator $K = H - \mu N - h X_L^{(q)}$ (including all NN bonds of $X_L^{(q)}$ touching $\mathrm{supp}(B_\ell)$, exact to `0.0` vs. the full non-wrapping lattice commutator in `flint.arb`, and fixed in revision 2 after review comment `8111262188` caught the omitted $-h X_{\mathrm{loc}}$ term in revision 1; the $h=0$ certificate `final_sos_00_eLB.json` is unaffected). On any periodic $L\times L$ torus with even $L > 2 r_{\max}$, every ground-state density matrix $\rho_L^{\mathrm{gs}}$ of $K$ (symmetrized over $G$ if degenerate, since $K$ commutes with $G$) satisfies $\operatorname{Tr}[\rho_L^{\mathrm{gs}} g([K, B_\ell])] = \operatorname{Tr}[\rho_L^{\mathrm{gs}} [K, B_\ell]] = 0$ identically — including for charge-changing $B_\ell$ — because $K \rho_L^{\mathrm{gs}} = \rho_L^{\mathrm{gs}} K = E_0 \rho_L^{\mathrm{gs}}$. The identity operator $I = \{(): 1.0\}$ is explicitly included at index $0$ of the local even blocks. Every local block $M^{(b)}$ is shifted by $\varepsilon_b I$ and certified positive definite by 60-dps `arb` Cholesky $LDL^T$; the residual polynomial norm $\|R\|_1 = \varepsilon_{\mathrm{id}}$ and operator-norm penalties are subtracted rigorously:
$$c_{\mathrm{cert}} = \operatorname{lower}(c_{\mathrm{raw}}) - \operatorname{upper}(\varepsilon_{\mathrm{id}}) - \sum_b \varepsilon_b \sum_i \|O_i^{(b)}\|_1^2 - \varepsilon_k \sum_a \|T_a\|_1^2.$$

For the continuous-BZ Toeplitz block $G(k) = G_0 + 2\sum_{r \in R_+} \cos(k\cdot r) G_r$ on $[0,\pi]\times[-\pi,\pi]$ (covering all of $[-\pi,\pi]^2$ by $G(-k) = G(k)$), `certify_sos_v3.py` certifies $G(k) + \varepsilon_k I \succ 0$ pointwise everywhere on $[0,\pi]\times[-\pi,\pi]$ via an adaptive 2nd-order 4-corner Taylor quadtree:
- For each $G_r$, a spectral-norm upper bound $\|G_r\|_2 \le \lambda_r$ is certified in 60-dps `arb` Cholesky via $\lambda_r I \pm G_r \succ 0$.
- On every square tile $Q = [k_{0x}-h, k_{0x}+h] \times [k_{0y}-h, k_{0y}+h]$, Taylor's theorem with Lagrange remainder gives
  $$G(k) \succeq G(k_0) + (k_x - k_{0x}) G_x(k_0) + (k_y - k_{0y}) G_y(k_0) - h^2 \Bigl[\sum_{r\in R_+} (|r_x|+|r_y|)^2 \lambda_r \sup_{v \in u_0 \pm \delta_r}|\cos v|\Bigr] I,$$
  where $\delta_r = h(|r_x| + |r_y|)$. Because the linear part is affine in $(k_x, k_y)$, 60-dps `arb` Cholesky positivity at the 4 corners of $Q$ proves $G(k) + \varepsilon_k I \succ 0$ for **all** $k \in Q$.
- Exact binary-tree disjointness checks and an exact integer area sum verify that the tiles partition $[0,\pi]\times[-\pi,\pi]$ with zero gaps and zero overlaps.

| Certificate (`data/`) | Channel | $\mu$ | $h$ | Comm. | $c_{\mathrm{raw}}$ | $\varepsilon_k$ | Penalty | Leaves | $c_{\mathrm{cert,lo}}$ | $A(e_{\mathrm{UB}}=-0.6587)$ | $A(e=-0.745)$ |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `final_sos_00_eLB.json` | $(0,0)$ | $1.50$ | $0.0$ | $16$ | $-2.501411$ | $0.008$ | $0.03209$ | $8192$ | $-2.533497$ | — ($e_{\mathrm{LB}}=-1.2210$) | — |
| `rev2_sos_00_mu-0.39_h6_cross.json` | $(0,0)$ | $-0.39$ | $6.0$ | $3$ | $-3.407048$ | $0.028$ | $0.11315$ | $8192$ | $-3.520196$ | **$0.53379$** | **$0.51941$** |
| `rev2_sos_00_mu2.5_h6_cross.json` | $(0,0)$ | $2.50$ | $6.0$ | $3$ | $-5.613622$ | $0.018$ | $0.07444$ | $8969$ | $-5.688060$ | $0.47364$ | $0.45926$ |
| `rev2_sos_00_mu4.11_h6_cross.json` | $(0,0)$ | $4.11$ | $6.0$ | $3$ | $-7.124182$ | $0.018$ | $0.07226$ | $8567$ | $-7.196442$ | $0.49025$ | $0.47587$ |
| `rev2_sos_0pi_mu-0.39_h4.5_cross.json` | $(0,\pi)$ site | $-0.39$ | $4.5$ | $7$ | $-2.294540$ | $0.005$ | $0.02264$ | $8726$ | $-2.317176$ | **$0.44438$** | **$0.42521$** |
| `rev2_sos_0pi_mu2.5_h4.5_cross.json` | $(0,\pi)$ site | $2.50$ | $4.5$ | $7$ | $-4.619566$ | $0.002$ | $0.00875$ | $9464$ | $-4.628318$ | $0.39602$ | $0.37685$ |
| `rev2_sos_0pi_mu4.11_h4.5_cross.json` | $(0,\pi)$ site | $4.11$ | $4.5$ | $7$ | $-6.199906$ | $0.003$ | $0.01333$ | $8402$ | $-6.213233$ | $0.43517$ | $0.41600$ |

All six $h > 0$ certificates use `2×2+cross` local blocks, `r=(6,2)`, `G=16`, full $[H - \mu N - h X_L^{(q)}, B_\ell]$ stationarity commutators (`eps_id <= 6.92e-7`, `status = solved`), and directly enclose $[\mu_{\min}, \mu_{\max}] \subseteq [-0.388162, +4.100690] \subset [-0.39, +4.11]$ with no extrapolation. By concavity of $c(\mu, h)$ in $\mu$ at fixed $h$ ($h = 6.0$ for $q=(0,0)$ and $h = 4.5$ for $q=(0,\pi)$ site-centered), this proves unconditionally (with **zero phase-separation assumption**):
- **Self-contained ($e_{\mathrm{UB}}(7/8) = -0.658714$, zero literature input):**
  - $A_{0,0}(7/8) \le \mathbf{0.533789}$ ($6.9\%$ below $4\sqrt{2}/\pi^2 = 0.573159$; equivalently $P_\infty^{(0,0)} \le 0.07123$ vs. $0.08213$, $13.3\%$ tighter).
  - $A_{0,\pi}^{\mathrm{site}}(7/8) \le \mathbf{0.444380}$ ($1.3\%$ below $\sqrt{2}/\pi = 0.450158$; equivalently $P_\infty^{(0,\pi),\mathrm{site}} \le 0.04937$ vs. $0.05066$, $2.6\%$ tighter).
- **Bracket-safe at uncertified literature reference $e = -0.745$:**
  - $A_{0,0}(7/8) \le \mathbf{0.519408}$ ($9.4\%$ below density-only) and $A_{0,\pi}^{\mathrm{site}}(7/8) \le \mathbf{0.425206}$ ($5.5\%$ below density-only). $\square$

---

## 4. Theorem 3 — High-Precision Exact Cluster Benchmarks vs. `#7185`

All periodic $4\times 4$ torus eigenvalues are computed in `src/ed_cert_4x4_sym.cpp` using full-reorthogonalized Lanczos over exact symmetry irreps (verified via random-vector symmetry check `|<a|Hb> - <Ha|b>| / |<a|Hb>| = 9.58e-16`), and the ground-state vector `data/vec_4x4_A1m.bin` (`rdim = 513,332`, `full_dim = 130,873,600`) is independently re-evaluated during `verify.sh`.

- **Periodic $4\times 4$ torus ground state (`A1m`, $(n_\uparrow, n_\downarrow)=(7,7)$):**
  $E_0 = -12.098486705370325$, full-space residual **`1.0617e-11`** ($\sim 29{,}600\times$ tighter than `#7185`'s `3.144e-7`).
- **Exact connected pair correlators $C_{\mathrm{conn}}(a,b)\times 10^5$ vs. `#7185` (`G - F`):**
  `(0,0)=1219.957631` (vs. `1219.958718`), `(1,0)=40.590477` (`40.590805`), `(2,0)=303.836014` (`303.836273`), `(1,1)=-334.048498` (`-334.048531`), `(2,1)=123.035926` (`123.035958`), `(2,2)=163.069943` (`163.069955`) — matching to $10^{-8}$ (differences attributable to `#7185`'s larger residual).
- **Channel structure factors and $Q_L$ on the $4\times 4$ periodic torus:**
  - $P_L^{\mathrm{raw}} = 0.013294827027480$ ($A_{4\times 4} = 0.230606392171$), $P_L^{\mathrm{conn}} = 0.000818132014317$.
  - $P_L^{(0,\pi),\mathrm{raw}} = 0.007084553965264$, $P_L^{(0,\pi),\mathrm{conn}} = 0.002079308462783$.
  - $P_L^{(\pi,\pi)} = 3.39 \times 10^{-21}$ (exact numerical confirmation of Theorem 2 Part 1).
  - $Q_L^{\mathrm{conn}}(r_c = \sqrt{2}) = -6.66439225\times 10^{-5}$, $Q_L^{\mathrm{raw}}(r_c = \sqrt{2}) = 0.003808606841$.
  - Line-averaged connected correlators ($\times 10^5$): $S_L(d) = L^{-1}\sum_{\Delta y} C_{\mathrm{conn}}(d,\Delta y) = \{0: 401.244, 1: -126.118, 2: 178.245\}$; site-centered $\pi_L^{\mathrm{site}}(d) = L^{-1}\sum_{\Delta y}(-1)^{\Delta y} C_{\mathrm{conn}}(d,\Delta y) = \{0: 360.653, 1: 207.931, 2: 55.209\}$; vertical-bond `#7185`-convention $\pi_L^{\mathrm{vert}}(d) = L^{-1}\sum_{\Delta y}(-1)^{\Delta y} C_{\mathrm{conn}}^{\mathrm{vert}}(d,\Delta y) = \{0: 880.181, 1: 105.258, 2: 105.305\}$.
- **Complete 16-momentum spectrum of the $4\times 4$ periodic torus (34 irreps):**
  - Global ground state: `A1m` $(0,0)$, $E_0 = -12.098486705374$ (`res0 = 9.996e-12`).
  - Global first excited state: `Tpxm` $(\pi,0)/(0,\pi)$, $E_0 = -11.985566378062$ (`res0 = 1.224e-7`), exact gap $\Delta = 0.112920327312$.
  - Second distinct excited momentum: `Tppm` $(\pi,\pi)$, $E_0 = -11.931773133148$ (`res0 = 3.786e-6`).
  - All 34 irreps across all 16 momenta converged with `res0 <= 6.10e-3` (`Thpmm`: `-11.582708463032`, `res0 = 8.98e-5`; `Th0pp`: `3.19e-6`; `Th0mp`: `9.50e-6`; `Th0pm`: `2.49e-5`; `Thppm`: `5.17e-6`).
  - Lowest odd-spin triplet candidate: `Thhmp`/`Thhpp` $(\pm\pi/2,\pm\pi/2)$, $E_0 = -11.905618629948$ (`res0 = 6.034e-5`, $667\times$ tighter than `#7185`'s `E_odd_spin = -11.901274`, `res = 0.04026`), cross-checked directly in the $(8,6)$ sector (`cert_4x4_PP_s1.json`: $E_0 = -11.904851949587$, `res0 = 0.0194`, $S^2 = 2.00018$).
- **Exact $2\times 4$, $3\times 4$, and $4\times 4$ cylinder/twisted-torus benchmarks (`src/ed_h15.cpp`):**
  All 6 overlapping rows in `#7185` `small_clusters.csv` match to $\le 2.3 \times 10^{-8}$ (`2x4 P s0: -6.409296194104`, `2x4 P s1: -6.191497684150`, `2x4 A s1: -6.154865633974`, `3x4 P s0: -8.997025381757`, `3x4 P s1: -8.733409751129`, `3x4 A s1: -8.484223116894`), plus $4\times 4$ `Pcyl` (`s0: -11.309941`, `s1: -11.152081`, $\Delta_{ST} = +0.15786$), `Acyl` (`s0: -10.767315`, `s1: -10.776813`, `res ~ 0.04-0.08`, consistent with `#7185`'s `-10.784563` / `-10.778433`), `PA` twisted torus (`-12.180695`, `S2 = 2.1e-5`), and `AA` twisted torus (`-11.461583`, `S2 = 2.0022`).

---

## 5. Literature Context (Non-Rigorous Reference Values)

Our infinite-lattice certified bounds provide rigorous, assumption-free envelopes around recent numerical estimates of $e_{\mathrm{gs}}(7/8) \approx -0.745$ and $Q_L$ on larger tori and cylinders (cited verbatim from arXiv API metadata; none of these numerical papers are used in proving Theorems 1–3):

- H. Xu, C.-M. Chung, M. Qin, U. Schollwöck, S. R. White, and S. Zhang, *Coexistence of superconductivity with partially filled stripes in the Hubbard model*, [arXiv:2303.08376v1](https://arxiv.org/abs/2303.08376v1) (2023).
- R. Rende, L. L. Viteritti, and A. Georges, *Superconductivity in the $t$-$t'$ Hubbard Model from Symmetry-Preserving Neural-Network Quantum States*, [arXiv:2608.12465v1](https://arxiv.org/abs/2608.12465v1) (2026).
- H.-C. Jiang and T. P. Devereaux, *Superconductivity in the Hubbard model and its interplay with charge stripes and next-nearest hopping $t'$*, [arXiv:1806.01465v2](https://arxiv.org/abs/1806.01465v2) (2018).
- H. Shang and J. Yang, *Multi-reference variational states resolve stripe selection and local $d$-wave pairing in the Hubbard model*, [arXiv:2611.16430v1](https://arxiv.org/abs/2611.16430v1) (2026).
- K. Loehr and B. K. Clark, *Toward the thermodynamic limit with twist-conditioned neural network backflow*, [arXiv:2612.27931v1](https://arxiv.org/abs/2612.27931v1) (2026).
- C.-M. Chung, M. Qin, S. Zhang, U. Schollwöck, and S. R. White, *Plaquette versus ordinary $d$-wave pairing in the $t'$-Hubbard model on a width 4 cylinder*, [arXiv:2004.03001v3](https://arxiv.org/abs/2004.03001v3) (2020).
- A. Chen, R. Chi, J. Gray, S.-J. Du, and G. K.-L. Chan, *Extreme competition between stripes and superconductivity in the hole-doped Hubbard model*, [arXiv:2610.30321v3](https://arxiv.org/abs/2610.30321v3) (2026).
