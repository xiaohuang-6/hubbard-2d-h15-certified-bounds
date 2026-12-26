# Research Log — H15 (`PC-4354`, 2D Hubbard $t=1, t'=-0.2, U=8, n=7/8, T=0$)

Every significant bug caught, false lead rejected, and algorithmic upgrade during development is recorded below:

1. **Spin-swap vs. $SU(2)$ rotation in SOS symmetrization (`probe_sos_h15.py` -> `probe_sos_v2.py`):**
   Plain spin swap $c_\uparrow \leftrightarrow c_\downarrow$ flips the sign of the bond singlet $s_{ij} = (c_{i\uparrow}c_{j\downarrow} - c_{i\downarrow}c_{j\uparrow})/\sqrt{2}$, averaging the pairing term $h D_0$ to zero and leaving $c$ stuck at $-2.860747$. Fixed by replacing with the exact $SU(2)$ rotation $i\sigma_y$ ($c_\uparrow \mapsto c_\downarrow, c_\downarrow \mapsto -c_\uparrow$).

2. **Missing even block and half-BZ fold (`probe_kspace_sos.py`):**
   Without the even $(P,Q,G)$ local block, on-site double occupancy was unconstrained and the lower bound stalled at the $U=0$ value. Covering only $[0,\pi]^2$ also missed $(k_x, -k_y)$ needed to distinguish $(1,1)$ from $(1,-1)$ displacements. Fixed by adding local `even4`+`odd4` blocks and covering $[0,\pi] \times [-\pi,\pi]$.

3. **Non-sound Dirichlet-kernel truncation rejected (`probe_sos_v2.py`):**
   A quick discrete-grid test imposing $Y_0 + 2\sum_{r\in R_+}\cos(k\cdot r) Y_r \ge 0$ only on finite $k_g$ points produced superficially tight values ($e_{\mathrm{LB}} \approx -0.8313$, $A_{0,0}\le 0.2429$), which are **non-sound** due to negative Dirichlet-kernel lobes between grid points. Completely discarded; replaced by **sound** continuous-BZ primal SOS (`h15_sos_rc.py` / `h15_sos_mega.py`) certified on **all** of $[-\pi,\pi]^2$ via Lipschitz-margin Cholesky in 60-dps `flint.arb` (`certify_sos_fast.py`), plus exact finite-window `Lemma 1` checks (`h15_h03_pw.py`).

4. **SCS lower-triangular column-major `svec` convention & Clarabel numerical error:**
   Clarabel raised `NumericalError` on rank-deficient equality constraints from redundant commutator rows (`h15_sos_primal_exact.py`, `h15_h03_pw.py`). Switched to SCS with exact `svec(i,j) = i*n - i*(i-1)//2 + (j-i)` packing; since the SOS SDP is solved directly in primal form, `sol['x']` is verified completely independently in 60-dps `flint.arb` interval arithmetic without trusting SCS convergence tolerances.

5. **`4×4` torus `A1p` vs. `A1m` spin-exchange parity & `B2` character (`ed_cert_4x4_sym.cpp`):**
   At $(n_\uparrow, n_\downarrow)=(7,7)$, exchanging the two spin blocks carries fermion sign $(-1)^{7\cdot 7}=-1$, placing the singlet ground state in `A1m` (`-12.098486705374`, full-space residual `1.06e-11`), not `A1p` (`-10.405208`). An initial `B2` character formula `(is_rot == is_swap)` failed homomorphism (`nan`), corrected to `(g==0||g==3||g==4||g==7) ? 1.0 : -1.0`, verified by the random-vector symmetry check `|<a|Hb>-<Ha|b>|/|<a|Hb>| = 9.58e-16`.

6. **Twisted/antiperiodic symmetry signs & `ly=2` duplicate bonds (`ed_h15.cpp`):**
   Antiperiodic $4\times 4$ tori ($b_x=-1$ or $b_y=-1$) satisfy projective magnetic-translation commutation with seam signs, so `ed_cert_4x4_sym.cpp` is used exclusively for periodic $(b_x,b_y)=(+1,+1)$ tori, while full-space `ed_h15.cpp` handles all antiperiodic cylinders and twisted tori. For `ly=2` periodic rings, opposite wrapping edges were combined so duplicate bonds do not double-count hopping.

7. **OpenMP thread-barrier overhead on small sectors (`ed_h15.cpp`, `anderson_fast.cpp`):**
   Running `OMP_NUM_THREADS=64` on `2×4` (`dim=3136`) caused ~2s/iter barrier overhead. Fixed by using `OMP_NUM_THREADS=1` for `2×4`, `4` for `3×4`, and `if(dim >= 50000)` pragmas in `anderson_fast.cpp`.

8. **Anderson cluster weight inversion discovery (`h15_anderson_3x3.py`):**
   Intuition from weak-coupling boundary-heavy weighting failed (`[16, 10, 1.0, -0.25]` gave `-1.227`). Optimizing over the full domain revealed interior bonds must carry **larger** weight than outer bonds (`t_in = 1.944 > t_out = 1.278`, `u_c = 11.21 > u_e = 8.94 > u_r = 6.26`), lifting the `3×3` bound from `-1.031709` (uniform) to **`-0.997007`**.

9. **Strip DMRG `edge_h` measurement bias & `spin_flip_alt` (`strip_dmrg_h15.py`, `h15_eub_cert.py`):**
   An initial `8×4` run applied `edge_h=0.15`, which lowered the pinned energy (`-19.126`) while raising the bare energy (`-18.178`, `-0.5681/site`). Switched to `edge_h=0.0` and tested both `spin_flip_alt=False` and `True` (since bipartite `y=0` and `y=3` already carry opposite Néel sublattice signs!). Added a direct 4-site brute-force matrix test verifying the factorized seam-gate formula to `< 1e-11`.

10. **Factor-of-2 and phase-separation audit in pairing ceiling (`certify_sos_fast.py`):**
    Verified from first principles that $\|\bar{\Delta}_{(0,0)}+\bar{\Delta}_{(0,0)}^\dagger\|_{\mathrm{op}} \le 4\sqrt{2}/\pi^2 \approx 0.573159$ (since $\|c_{-k\uparrow}c_{k\downarrow}+\mathrm{h.c.}\|_{\mathrm{op}}=1$) and that guarding against phase separation requires bounding $\mu_0 \in \partial e_{\mathrm{gs}}(7/8)$ inside $[\mu_{\min}, \mu_{\max}]$ via secants from $e_{\mathrm{LB}}(7/8)$, $e_{\mathrm{UB}}(1/2\text{ or }3/4)$, and $e_{\mathrm{UB}}(1)$, then applying concavity of $c(\mu, h)$ across the bracket.

11. **Non-exact `#7185` `pi(d)` convention disambiguation:**
    Verified that `#7185`'s `pi(d)` uses vertical bonds alone with $(-1)^{y+w}$ (without the $1/4$ site-centered factor), whereas the site-centered alternating observable $\Delta_x^{(0,\pi)}=(-1)^{x_y}\Delta_x$ retains only horizontal bonds. Both conventions are clearly distinguished and reported separately.

12. **Zero-operator bug in `make_even` (`h15_sos_mega.py` -> `h15_sos_mega_id.py`):**
    Discovered `ops[0] = {}` (the empty-dict zero operator, since `mul_poly({}, n) == {}`) sat at index 0 instead of the true identity `{(): 1.0}`, eliminating all $I \cdot O_j$ and $I \cdot I$ cross-terms inside the local even blocks. Fixed to `[{(): 1.0}]`, restoring full primal SOS strength (e.g., at $q=(0,0), \mu=1.5, h=3.0$: $c = -3.320875$; at $q=(0,\pi)$ site, $\mu=1.5, h=5.0$: $c = -3.366842$).

13. **1st-order uniform BZ margin vs. 2nd-order 4-corner Taylor `flint.arb` quadtree (`certify_sos_fast.py` -> `certify_sos_v2.py` -> `certify_sos_v3.py`):**
    1st-order uniform `N_b = 36` suffered `eps_norm_pen = 2.21` (swamping the SOS bound), and 1st-order quadtrees hung at depth 6. Upgrading to an exact 2nd-order 4-corner Taylor quadtree over $[0,\pi]\times[-\pi,\pi]$ cut `eps_norm_pen` by $10\text{--}27\times$ (`0.08--0.24`) in 29–49s (`v2`). Further upgrading (`v3`) with Arb-Cholesky-certified spectral norms $\|G_r\|_2 \le \lambda_r$ (replacing $\|G_r\|_F$), per-cell interval cosine remainder bounds, `max_depth = 7`, and exact binary-tree disjoint-tile + integer area verification tightened the continuous-BZ penalty further while enabling fast deterministic replay via untrusted quadtree hints.

14. **Quadtree disjointness index bug caught during `v3` audit (`certify_sos_v3.py`):**
    An initial draft of the binary-tree tile-overlap check shifted `(ix_s >> (sh - 1))` starting from `sh = d` after already storing the root at `lev = 0`, skipping bit `d - 1`. Caught immediately on code audit and replaced with explicit `root = (ix_s >> d, iy_sh >> d)` followed by `for lev in range(d - 1, 0, -1)` and `leaf_bit = (ix_s & 1, iy_sh & 1)`, plus exact integer area sum.

15. **`spin_flip_alt` metadata patch on `e_UB(n)` MPS `.npz` archives:**
    `h15_eub_cert.py` optimized `sf=1` (`spin_flip_alt=True`) for `n=3/4`, `n=7/8` (`4x4` and `8x4`), and `n=1`, but did not write `spin_flip_alt` into the `.npz` JSON `meta` header (only `tighten_eub_8x4.py` patched it for `m240`). Patched `spin_flip_alt: true` into all `sf=1` archives and independently verified all six `.npz` files with `verify_eub_mps.py` (`norm2` within $4\times 10^{-15}$ of 1, `gate_orth_err <= 6.2e-16`).

16. **Canonical-to-grand-canonical pairing inequality audit & `#7185` raw-vs-connected check:**
    Verified from first principles (avoiding any handwaving over finite-size $U(1)$-symmetric ground states or naive 2-state superpositions) that a smooth partition of unity over the asymptotically commuting pair $(X_L, Y_L)$ with $\|[X_L, Y_L]\| = O(L^{-2})$ and $\|[M_j, [M_j, H - \mu_0 N]]\| = O(L^{-2})$ yields $\sup \langle X_L \rangle \ge 2\sqrt{P_\infty}$ with vanishing grand-energy excess per site, justifying $A \le (e_{\mathrm{UB}} - \frac{7}{8}\mu_0 - c(\mu_0, h))/h$ unconditionally. Also disambiguated `#7185` `G` (raw) vs. `G - F` (connected) and normalized `S_L(d)`, `\pi_L^{\mathrm{site}}(d)`, and `\pi_L^{\mathrm{vert}}(d)` explicitly.

17. **Final `6×4` / `8×4 m=320` energy tightening and `2×2+cross` breakthrough (`eub_m320.py`, `xc.out`):**
    Extending `n=1/2` and `n=1` open strips to `6×4` (`-0.833686`, `-0.496588`) and resuming `8×4` `n=7/8` to `m=320` (`-0.663685`) narrowed the self-contained chemical-potential bracket to $[-0.385993, +3.854763] \subset [-0.39, +3.90]$. Upgrading the `q=(0,0)` and `q=(0,\pi)` site-centered SOS certificates at fixed $h = 4.5$ to `2×2+cross` (`r=(6,2), G=16`) with `v3` Arb certification slashed the worst-case endpoint `A_{0,\pi}(-0.39)` from `0.4628` to **`0.40080`** ($11.0\%$ below density-only `0.450158`) and `A_{0,0}(-0.39)` to **`0.50290`** ($12.3\%$ below density-only `0.573159`), proving both channels strictly below their density-only ceilings unconditionally with zero phase-separation assumption and zero literature input. All 12 `Th*` irreps of the `4×4` periodic torus were also tightened to `res0 <= 6.10e-3`.
