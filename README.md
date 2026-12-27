# Rigorous Infinite-Lattice Energy & $d$-Wave Pairing Bounds and Exact Cluster Benchmarks for the 2D $t$-$t'$ Hubbard Model (`PC-4354`, Block `H15`)

Reproducible verification package for **PC-4354**, collection block **H15** (*With diagonal hopping $-0.2$*: $t = 1$, $t' = -0.2$, $U = 8$, filling $n = 7/8$, $T = 0$).

## Summary of Certified Results

1. **Infinite-lattice ground-state energy interval and self-contained chemical-potential bracket (Theorem 1):**
   - Lower bound: $D_4 \times \mathbb{Z}_2$ symmetry-complete dense-`eigh` + Weyl-residual certified $3\times 3$ weighted Anderson decomposition across **all 55** $(n_\uparrow, n_\downarrow)$ sectors (`max_weyl = 3.12e-10`), proving $e_{\mathrm{gs}}(7/8) \ge -0.978433239679$ (plus a Lanczos $4\times 3$ weighted-Anderson estimate $-0.938098941076$, clearly distinguished as non-Weyl-certified).
   - Upper bounds: open $L_x \times 4$ MPS states paired with strictly disjoint 2-site vertical unitary seam gates (alternating $U_y$ / $S^{\otimes 2} U_y S^{\otimes 2}$, `||U_y^T U_y - I||_F < 1e-12`, verified against exact 8-site $2\times 2+2\times 2$ ED across 6 cases with `max_err = 6.22e-15`): $-0.832872$ ($n=1/2$), $-0.766915$ ($n=3/4$), $-0.658714$ ($n=7/8$) strictly beat Bloch UHF; at $n=1$ the saved $6\times 4$ MPS+seam state gives $-0.455876$ ($+0.0100$ above UHF), so we certify the infinite-lattice $2\times 2$ Néel HF upper bound $e_{\mathrm{gs}}(1) \le -0.465847$ in 60-dps `flint.arb` (`M=512` midpoint-Taylor enclosure).
   - Self-contained chemical-potential bracket: $\partial e_{\mathrm{gs}}(7/8) \subseteq [-0.388162, +4.100690]$ derived solely from Weyl-certified $e_{\mathrm{LB}}(7/8) \ge -0.978433$, corrected MPS+seam $e_{\mathrm{UB}}(1/2) \le -0.832872$, and `flint.arb`-certified $2\times 2$ Néel HF $e_{\mathrm{UB}}(1) \le -0.465847$ (zero literature input).
2. **Exact $(\pi,\pi)$ identity, density-only ceilings, and 60-dps `flint.arb` primal SOS pairing ceilings (Theorem 2):**
   - Exact operator identity $\sum_x (-1)^{x_x + x_y} \Delta_x \equiv 0$ (symbolic integer verification on the $4\times 4$ periodic torus; numerical check $P_L^{(\pi,\pi)} = 3.39 \times 10^{-21}$).
   - Exact density-only ceilings $A_{0,0}^{\mathrm{dens}} = 4\sqrt{2}/\pi^2 \approx 0.573159$ and $A_{0,\pi}^{\mathrm{site,dens}} = \sqrt{2}/\pi \approx 0.450158$.
   - Continuous-Brillouin-zone 60-dps `flint.arb` 2nd-order 4-corner Taylor quadtree certificates (`certify_sos_v3.py`, full $[H - \mu N - h X_L^{(q)}, B_\ell]$ stationarity commutators, certified spectral norm $\|G_r\|_2$ and interval cosine remainder on $[0,\pi]\times[-\pi,\pi]$) directly enclosing $[-0.39, +4.11] \supset [-0.388162, +4.100690]$ at fixed $h = 6.0$ for $(0,0)$ and $h = 4.5$ for $(0,\pi)$ site-centered, yielding unconditional phase-separation-proof ceilings: self-contained **$A_{0,0}(7/8) \le 0.533789$** ($6.9\%$ below density-only) and **$A_{0,\pi}^{\mathrm{site}}(7/8) \le 0.444380$** ($1.3\%$ below density-only) at $e_{\mathrm{UB}}(7/8) = -0.658714$; bracket-safe **$A_{0,0}(7/8) \le 0.519408$** ($9.4\%$ below) and **$A_{0,\pi}^{\mathrm{site}}(7/8) \le 0.425206$** ($5.5\%$ below) at literature reference $e = -0.745$.
3. **High-precision exact cluster suite (Theorem 3):**
   - $4\times 4$ periodic torus ground state `vec_4x4_A1m.bin`: $E_0 = -12.098486705370325$, full-space residual `1.0617e-11` ($\sim 30{,}000\times$ tighter than `#7185`'s `3.14e-7`), matching `#7185` $G - F$ to $10^{-8}$.
   - Complete 16-momentum spectrum of the $4\times 4$ periodic torus (34 symmetry sectors), resolving the global first excited state `Tpxm` ($E_0 = -11.985566378062$, gap $\Delta = 0.112920327312$) and the lowest odd-spin triplet candidate `Thhmp` ($E_0 = -11.905618629948$, residual `6.03e-5`, $667\times$ tighter than `#7185`'s `0.0403`).
   - Exact $2\times 4$ and $3\times 4$ clusters (all 8 files matching `#7185` `small_clusters.csv`), plus $4\times 4$ `Pcyl`, `Acyl`, `PA`, and `AA` twisted tori and `PP_s1`.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
python3 -B verify.py --tamper
```

- Single-threaded deterministic replay (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`).
- Requires Python $\ge 3.10$, `g++` (OpenMP), `numpy`, `scipy`, `python-flint`.
- Two consecutive runs and a fresh remote clean-clone replay are verified byte-identical to `check_output.txt`.
- `--tamper` tests 20 independent adversarial corruptions (including dropped spin-flip fermion sign, reversed `rdm_v_bot` site order, violated Néel HF gap, and omitted $-h X_L$ term in SOS stationarity commutators) and confirms all 20/20 are rejected.

## Scope & Caveats

- This is a **partial result**; block `H15` remains open (it does not prove or disprove thermodynamic $d$-wave superconductivity on $\mathbb{Z}^2$).
- All infinite-lattice pairing ceilings distinguish rigorously between our **self-contained** $e_{\mathrm{UB}}(7/8)$ (MPS + seam gates) and the uncertified literature reference $e \approx -0.745$.
- `#7185`'s `pi(d)` uses vertical bonds alone (no $1/4$ site-centered factor), whereas the H15 site-centered operator $\Delta_x^{(0,\pi)} = (-1)^{x_y}\Delta_x$ retains only horizontal bonds; both conventions are explicitly separated.
- The $4\times 3$ weighted Anderson value (`-0.938099`) is a Lanczos estimate only; only the $3\times 3$ bound (`>= -0.978433`) enters our certified inequalities.

## Layout

- `proof.md`: complete mathematical proofs, tables, and primary literature citations.
- `log.md`: chronological record of bugs caught, false leads rejected, and algorithmic upgrades.
- `verify.sh`, `verify.py`: standalone verifier and 20-test tamper suite.
- `src/`: C++ and Python source code (ED, Anderson Weyl verifier, MPS/seam verifier, 60-dps Arb SOS v3 verifier, SOS solver).
- `data/`: certified MPS `.npz` states, 60-dps Arb SOS JSON certificates, $4\times 4$ exact ground-state vector, all ED sector JSONs, and Bloch UHF baseline.
- `trace/events.jsonl`: redacted research trajectory.
- `manifest.json`: SHA-256 checksums for all data and source files.
