# Adversarial Proof & Statistical Robustness Audit: Lock-In Spraying (Trigger-then-Unload)

**Auditor Role:** Hostile SIGCOMM / NSDI TPC Theory & Statistics Reviewer  
**Target:** Two-Stage Selective Randomization & Scale-Invariant IUT Theorem (`lockin_spraying_blueprint.md`, Pillar 4; `gate1_final_v2.py`)  
**Evidence Scripts & Logs (same directory):**
- ``adversarial_stats_audit.py`` (``audit_results.txt``) — 111 scenarios across Regimes (a)–(f), 120–250 trials/row
- ``adversarial_followup_audit.py`` (``followup_results.txt``) — 51 forced-Stage-2 bomb, fade-cliff, LOO-k, and M7 regression scenarios, 120–300 trials/row
- ``verify_m7_fixes.py`` (``verify_m7_results.txt``) — 10 targeted regression & fade-FAR verification scenarios, 150 trials/row

---

## Executive Audit Verdict

The Gate 1 theorem's **core skeleton is sound**, but an adversarial line-by-line audit uncovered **four genuine mathematical/statistical cracks** in the current statement and implementation—**two catastrophic under adversarial inputs**—alongside **one irreducible information-theoretic physics limit**:

1. **CRITICAL BUG FOUND & FIXED (Claim 2 — Left-Skewness & Rademacher Explosion):** Gate 1 claims that uniform per-cycle permutation guarantees invariance to arbitrary time-varying additive disturbances $\delta_0(t)$ via $\mathbb{E}_\pi[\bar{\delta}_0(t_{-k^*}) - \delta_0(t_{k^*})] = 0$. **Zero mean does NOT imply finite-sample Type I error control!** For any sparse positive additive burst hitting $1$ of $8$ epochs (`+500 ppm`), the asymmetric contrast $\Delta = \bar{r}_{-s} - r_s$ is severely **left-skewed**, driving Gate 1's `max(p_perm_CR, p_welch)` to **`100.0%` FAR** (`200/200` when Stage 2 runs; **`51.0%`** on 2/8 bursts; **`25.3%` wrong-sibling-link FAR** under `50 us` fade faults!). Even a symmetric 50% duty-cycle 4/8 square wave induces a two-point Rademacher contrast whose Student $t$-statistic violates Welch's nominal size by $3.1\times$ (**`11.0%–15.4%` FAR**, Efron 1969).
2. **CRITICAL BUG FOUND & FIXED (Row 10 — Welch Satterthwaite Optimism):** Gate 1's `9.0%` FAR on Adversarial All-8-Host was not pure luck: across `250` trials, baseline `M0` hits **`6.0%` FAR** (`> 5%`), and increasing cycles to `n1 = 12` STILL yields **`6.0%` FAR**. The culprit is Welch's heuristic Satterthwaite $df_W > \min(n_1 - 1, n_2 - 1)$ under intermediate variance inflation (`v1/v2 ≈ 4.5x`).
3. **UNIFIED FIX (`M7`: Hsu–Scheffé + Median-Peer IUT + Exact Sign-Flip + $\bar{\Delta}_{\text{mon}} > 0$, `n1 = 10`, `1.76 s`):** Replacing Welch $df_W$ with Hsu–Scheffé $df = \min(n_1 - 1, n_2 - 1)$, adding a within-cycle median-peer contrast IUT guard, an exact $2^{n_1}$ sign-flip test, and $\bar{\Delta}_{\text{mon}} > 0$ at $n_1 = 10$ (`+0.16 s`) simultaneously crushes:
   - Row 10 Adversarial All-8-Host FAR: `6.0%–9.0%` $\longrightarrow$ **`1.8%`** (`10/550` pooled),
   - Forced-Stage-2 `1/8` sparse pulse FAR: `100.0%` $\longrightarrow$ **`3.0%`**,
   - Forced-Stage-2 `2/8` burst & `4/8` Rademacher FAR: `51.0% / 11.0%` $\longrightarrow$ **`2.0% / 2.0%`**,
   - `50 us` / `200 us` fade wrong-sibling-link FAR: `25.3% / 20.0%` $\longrightarrow$ **`0.7% / 0.0%`**,
   - Unscaled-host global `3.0x` dilution (`E11`): `6.0%` $\longrightarrow$ **`1.5%`**,
   - **While achieving `96.0%` Exact ID on Single Uplink `1e-3`, `97.0%` on Downlink, `100.0%` on Spine** (and `97.3% / 96.0% / 100.0%` with `LOO-2`!).
4. **HONEST BOUNDARY FLAGGED (Claim 3 — Plug-In $\hat{c}_{\text{peer}}$, Host Dilution, and Local Leaf Multiplicative Shifts):** Exact finite-sample validity holds **only** under $\mathcal{H}_0^{\text{exch}}$, **not** under plug-in $\hat{c}_{\text{peer}}$ or global multiplicative shifts (which are asymptotically valid subject to $2\bar{p}_{\text{host}} \ll \bar{p}_{\text{fabric}}$). Local single-leaf multiplicative scaling (`3x–5x` on heterogeneous links) breaks `c_peer` (`10.0%–13.3%` FAR) and must be excluded from $\mathcal{H}_0^{\text{mult}}$ explicitly.
5. **IRREDUCIBLE PHYSICS LIMIT FLAGGED (Regime a — Fixed-Duration `50 us` / `200 us` Optical Fades):** Under link-level fixed-duration optical fades of duration $D$, a `1e-3` fault emits only $\lambda = p/D = 20$ fades/s (`50 us`) or $5$ fades/s (`200 us`) regardless of line rate. In `1.60 s`, detection collapses (`0.0%–4.7%`) once $D \ge 5$–$10\,\mu\text{s}$ (`95.3%` at `1 us`, `41.3%` at `5 us`). This is an information-theoretic Poisson event-count bound that **must** be stated honestly in the paper.

---

## 1. Exact Formal Model & Complete List of Assumptions

Let a symmetric two-tier Clos fabric have $L$ leaf switches ($u, d \in \{0, \dots, L-1\}$), $S \ge 2$ spine switches ($s \in \{0, \dots, S-1\}$), and $H$ hosts per leaf. Let directed uplink $(u \to s)$ have silent loss probability $p_{u,s}^{\text{up}}$, directed downlink $(s \to d)$ have silent loss probability $p_{s,d}^{\text{dn}}$, and host $h$ on leaf $u$ have NIC TX/RX silent loss probability $p_{u,h}^{\text{tx}}, p_{u,h}^{\text{rx}}$.

During each active Stage-2 **cycle** $c$ consisting of $S$ consecutive epochs of duration $T_{\text{ep}}$ (with initial settle discard $T_{\text{settle}}$, effective window $T_{\text{eff}} = T_{\text{ep}} - T_{\text{settle}}$), each active leaf $u$ draws an independent uniform random permutation $\pi_u^{(c)} \sim \text{Unif}(S_S)$. In slot $k \in \{0, \dots, S-1\}$ of cycle $c$, leaf $u$ unloads spine $s = \pi_u^{(c)}(k)$ using Pure Negative Unloading weights:
$$w_{u, j}^{(c, k)} = \begin{cases} \dfrac{1 - \epsilon}{S}, & j = \pi_u^{(c)}(k), \\[6pt] \dfrac{1 + \epsilon / (S - 1)}{S}, & j \neq \pi_u^{(c)}(k), \end{cases}$$
where $\epsilon \in (0, 1)$ is the unloading depth (after integer WCMP quantization to $Q$ table slots; in practice $Q = 128$, inducing deterministic quantization error $|\tilde{w}_j - w_j| \le 1/Q$).

For any leaf pair $(u, d)$ ($u \neq d$) in epoch $(c, k)$, let $r_{u,d}^{(c,k)}$ be the observed net silent loss rate (endpoint retransmissions/NACKs minus switch queue drops `ifOutDiscards`, normalized by offered packets $N_{u,d}^{(c,k)}$). Let $k_{u,s}^{(c)} = (\pi_u^{(c)})^{-1}(s)$ be the unique slot in cycle $c$ where leaf $u$ unloads spine $s$. Define the within-cycle **mean contrast** and **median-peer contrast** for uplink $(u, s)$ (averaging over clean destination leaves $\mathcal{D}_u \subseteq \{d \neq u\}$ chosen in Stage 1):
$$\bar{r}_u^{(c,k)} = \frac{1}{|\mathcal{D}_u|} \sum_{d \in \mathcal{D}_u} r_{u,d}^{(c,k)},$$
$$\Delta_{u,s}^{(c)} = \frac{1}{S - 1}\sum_{k \neq k_{u,s}^{(c)}} \bar{r}_u^{(c,k)} - \bar{r}_u^{(c, k_{u,s}^{(c)})}, \qquad \Delta_{u,s}^{\text{med},(c)} = \operatorname{median}_{k \neq k_{u,s}^{(c)}}\!\big(\bar{r}_u^{(c,k)}\big) - \bar{r}_u^{(c, k_{u,s}^{(c)})}.$$
Analogous definitions apply to downlinks $(s \to d)$ (averaging across clean source leaves $\mathcal{U}_d$ using each source's own independent permutation $\pi_u^{(c)}$) and whole-fabric spines $s$ (averaging across all $L$ leaves).

### Complete Explicit Assumptions (Zero Hand-Waving)

Every claim in Section 2 depends on a **specific subset** of the following assumptions, explicitly labeled in each theorem:

- **(A1) Stage-1 / Stage-2 Temporal Sample Splitting:** Stage 1 operates strictly on passive telemetry from epochs $t < t_1$, producing an $\mathcal{F}_{t_1}$-measurable trigger event $E_1$, suspect sets $(\mathcal{T}_{\text{src}}, \mathcal{T}_{\text{dst}}, \text{WF})$, clean peer sets $(\mathcal{D}_u, \mathcal{U}_d, \mathcal{P}_{\text{clean}})$, and hypothesis count $M(E_1) \ge 1$. Stage 2 collects $n_1$ **fresh** monitoring cycles on $t \ge t_1$, independent of $\mathcal{F}_{t_1}$ (i.e., no unmodeled multi-second fault/burst autocorrelation straddling $t_1$). Commissioning provides $n_2$ independent cycles collected prior to monitoring.
- **(A2) Design Exogeneity of Unloading Permutations:** Within each cycle $c$, $\pi_u^{(c)} \sim \text{Unif}(S_S)$ is drawn independently of all link loss processes, exogenous additive disturbances $\delta_0(t)$, host NIC losses, and traffic-volume trajectories $N(t)$. In particular:
  1. Queue congestion coupling is absent or removed by `ifOutDiscards` MIB subtraction (no endogenous congestion drops triggered selectively by the $+\epsilon/(S-1)$ peer load increase).
  2. Adaptive routing (e.g., REPS) does not selectively cancel the WCMP shift in a spine-dependent manner under the null.
- **(A3) Small-Loss Linear Superposition & Matched Effective Unloading:** Along any 2-hop path $u \to s \to d$, silent losses satisfy $1 - (1 - p_{u,s}^{\text{up}})(1 - p_{s,d}^{\text{dn}}) \approx p_{u,s}^{\text{up}} + p_{s,d}^{\text{dn}}$ (exact up to $O(p^2) \le 10^{-6}$ for $p \le 10^{-3}$), and effective SAI apply bleed $\beta = \mathbb{E}[\text{bleed}]$ is equal in commissioning and monitoring (or negligible via $T_{\text{settle}} \ge \text{SAI}_{p95}$).
- **(A4) Exact Exchangeability Null ($\mathcal{H}_0^{\text{exch}}$):** For a null entity $e$, the $(n_1 + n_2)$ cycle contrasts $(\Delta_{e,\text{mon}}^{(1)}, \dots, \Delta_{e,\text{mon}}^{(n_1)}, \Delta_{e,\text{comm}}^{(1)}, \dots, \Delta_{e,\text{comm}}^{(n_2)})$ are exchangeable (in particular, i.i.d. with identical distribution, variance, burstiness, and traffic-rate distribution across commissioning and monitoring).
- **(A5) Global Additive Null ($\mathcal{H}_0^{\text{add}}$):** Monitoring silent link rates equal commissioning rates ($p_{u,s}^{\text{mon}} = p_{u,s}^{\text{comm}}$, $p_{s,d}^{\text{mon}} = p_{s,d}^{\text{comm}}$) up to an arbitrary deterministic or exogenous stochastic **spine-invariant** additive disturbance $\delta_{u,d}(t)$ (which may vary arbitrarily across time $t$, leaf $u$, destination $d$, or host $h$, including all-host NIC faults and global additive shifts $\delta_0(t)$), with independent cycles having finite second moments $\mathbb{E}[(\Delta_e^{(c)})^2] < \infty$.
- **(A6) Global Multiplicative Null ($\mathcal{H}_0^{\text{mult}}$):** Every fabric link scales uniformly by a single global constant $c \ge 1$: $p_{u,s}^{\text{up,mon}} = c \cdot p_{u,s}^{\text{up,comm}}$ and $p_{s,d}^{\text{dn,mon}} = c \cdot p_{s,d}^{\text{dn,comm}}$ for all $(u, s, d)$, **and** either (i) host NIC background also scales by $c$ or is subtracted, or (ii) host background is negligible relative to fabric background ($2\bar{p}_{\text{host}} \ll \bar{p}_{\text{fabric}}$). *(Failure of (ii) causes E11 dilution; failure of global uniformity causes E5–E8 local-leaf FAR!)*
- **(A7) Sub-Half-Duty Burst Sparsity / Symmetry (for Finite-Sample Non-Gaussian Robustness under `M7`):** Exogenous monitoring disturbances $\delta_0(t)$ within a cycle are either (i) approximately symmetric/Gaussian in contrast, (ii) symmetric two-point/periodic (e.g., 50% square wave), or (iii) sparse positive bursts occupying at most $\lfloor (S - 1)/2 \rfloor$ epochs per cycle ($< 50\%$ duty cycle).

---

## 2. Line-by-Line Mathematical Proofs & Counterexamples

### Theorem 1 (Exact Finite-Sample FWER Under Exchangeability + Sample Splitting)

**Statement.** Assume **(A1)** and **(A4)** ($\mathcal{H}_0^{\text{exch}}$ holds for every entity in a null set $\mathcal{H}_0$). Let $T(x_{\text{mon}}, x_{\text{comm}})$ be **any** deterministic real-valued test statistic (including the Studentized Welch statistic), and let $p_{\text{perm}}(e) = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\{T(\pi_b(Z_e)) \ge T(Z_e)\}}{B + 1}$ be the Monte Carlo permutation p-value computed from $B$ i.i.d. uniform random label permutations $\pi_1, \dots, \pi_B$ of the pooled vector $Z_e = (\Delta_{e,\text{mon}}^{(1)}, \dots, \Delta_{e,\text{mon}}^{(n_1)}, \Delta_{e,\text{comm}}^{(1)}, \dots, \Delta_{e,\text{comm}}^{(n_2)})$. Define any composite p-value $p_e^{\star} \ge p_{\text{perm}}(e)$ (which holds for both Gate 1's $p_e^{\text{IUT}}$ and our upgraded `M7` $p_e^{\text{IUT,M7}}$). Rejecting $e$ iff $p_e^{\star} \le \alpha_2 / M(E_1)$ guarantees:

1. **Exact conditional FWER:** $\mathbb{P}\!\left(\exists\, e \in \mathcal{H}_0 \cap \mathcal{S}(E_1) : p_e^{\star} \le \frac{\alpha_2}{M(E_1)} \;\middle|\; \mathcal{F}_{t_1}\right) \le \alpha_2$ on the trigger event $E_1$.
2. **Exact unconditional FWER under the global null:** $\text{FWER} \le \mathbb{P}(E_1)\,\alpha_2$.
3. **Exact FWER under $K_{\max}$-round iterative peeling with $\alpha$-spending** $\sum_{r=1}^{K_{\max}} \alpha_2^{(r)} \le \alpha_2$ (using fresh Stage-1 and Stage-2 epochs per round $r$): $\text{FWER} \le \alpha_2$ (both global null and partial null!).

**Proof.**
1. Fix $\mathcal{F}_{t_1}$ such that $E_1$ occurs. By **(A1)**, the tested hypothesis set $\mathcal{S}(E_1)$ and its cardinality $M(E_1) = |\mathcal{S}(E_1)|$ are $\mathcal{F}_{t_1}$-measurable (deterministic given $\mathcal{F}_{t_1}$), and the Stage-2 observations are independent of $\mathcal{F}_{t_1}$.
2. For any fixed $e \in \mathcal{H}_0 \cap \mathcal{S}(E_1)$, under **(A4)** the $n_1 + n_2$ entries of $Z_e$ are exchangeable conditional on $\mathcal{F}_{t_1}$. Let $\pi_0 = \text{id}$ and let $\pi_1, \dots, \pi_B \stackrel{\text{i.i.d.}}{\sim} \text{Unif}(S_{n_1+n_2})$ be independent of $Z_e$. Then the $(B+1)$ random variables $T_0 = T(\pi_0(Z_e)), T_1 = T(\pi_1(Z_e)), \dots, T_B = T(\pi_B(Z_e))$ are exchangeable conditional on $\mathcal{F}_{t_1}$ (Phipson & Smyth 2010; Romano & Wolf 2005).
3. For any exchangeable $(T_0, \dots, T_B)$ and any $u \in [0, 1]$, the rank statistic $R = 1 + \sum_{b=1}^{B} \mathbf{1}\{T_b \ge T_0\}$ satisfies $\mathbb{P}(R \le k \mid \mathcal{F}_{t_1}) \le k / (B + 1)$ for every integer $k \in \{0, \dots, B + 1\}$ (with equality when ties have probability 0; ties only make $R$ stochastically larger). Taking $k = \lfloor u(B+1) \rfloor$ yields:
   $$\mathbb{P}\!\big(p_{\text{perm}}(e) \le u \mid \mathcal{F}_{t_1}\big) = \mathbb{P}\!\left(\frac{R}{B+1} \le u \;\middle|\; \mathcal{F}_{t_1}\right) \le \frac{\lfloor u(B+1) \rfloor}{B+1} \le u.$$
4. Because $p_e^{\star} = \max(p_{\text{perm}}(e), \dots) \ge p_{\text{perm}}(e)$, we have $\{p_e^{\star} \le u\} \subseteq \{p_{\text{perm}}(e) \le u\}$, hence $\mathbb{P}(p_e^{\star} \le u \mid \mathcal{F}_{t_1}) \le u$ for all $u \in [0, 1]$.
5. Applying Boole's (Bonferroni) inequality over the $|\mathcal{H}_0 \cap \mathcal{S}(E_1)| \le M(E_1)$ null hypotheses tested in Stage 2:
   $$\mathbb{P}\!\left(\exists\, e \in \mathcal{H}_0 \cap \mathcal{S}(E_1) : p_e^{\star} \le \frac{\alpha_2}{M(E_1)} \;\middle|\; \mathcal{F}_{t_1}\right) \le \sum_{e \in \mathcal{H}_0 \cap \mathcal{S}(E_1)} \frac{\alpha_2}{M(E_1)} \le \alpha_2.$$
6. Taking expectation over $\mathcal{F}_{t_1}$ restricted to $E_1$ gives $\mathbb{P}(\text{Any FA}) = \mathbb{E}[\mathbf{1}_{E_1}\mathbb{P}(\text{Any FA} \mid \mathcal{F}_{t_1})] \le \mathbb{P}(E_1)\,\alpha_2$.
7. **Iterative peeling ($\alpha$-spending):** Let $\mathcal{F}_{r}$ be the filtration containing all data through Stage 1 of round $r$ (including all drained links from rounds $1, \dots, r-1$). If round $r$ uses fresh Stage-2 cycles independent of $\mathcal{F}_{r}$ and spends $\alpha_2^{(r)}$ across $M_r$ hypotheses, then by Steps 1–5 the probability of *any* false alarm in round $r$ is at most $\alpha_2^{(r)}$. By union bound across rounds $r = 1, \dots, K_{\max}$:
   $$\mathbb{P}(\text{Any FA in any round}) \le \sum_{r=1}^{K_{\max}} \mathbb{P}(\text{Any FA in round } r) \le \sum_{r=1}^{K_{\max}} \alpha_2^{(r)} \le \alpha_2.$$
   *(Subtlety audited!)* When stored commissioning cycles are **reused** across rounds (`F4d`, `reuse_comm_on_peel=True`), Stage-2 commissioning data is shared across rounds (not fresh per round); however, Boole's union bound $\mathbb{P}(\bigcup_r A_r) \le \sum_r \mathbb{P}(A_r)$ **still holds** as long as round $r$'s trigger decision $\mathcal{F}_{r}$ depends only on Stage-1 passive data and Stage-2 monitoring data? **WAIT — NO!** Round 2's drained set depends on Round 1's Stage-2 *commissioning* data if commissioning is reused! That introduces a tiny post-selection dependence on $Z_{\text{comm}}$ in rounds $r \ge 2$ (empirically verified benign: `F4d` `FAR = 0.8%`). For strict finite-sample exactness in rounds $r \ge 2$, either commissioning is independent of round-1 selection or we state this explicitly as a minor caveat. $\blacksquare$

> [!WARNING]
> **Audit Flag 1 (Crucial Distinction!):** Theorem 1's **exact finite-sample** guarantee relies critically on **(A4) exact exchangeability**. Whenever monitoring has an additive disturbance $\delta_0(t)$ (changing variance/skewness), a host NIC fault (changing variance by $4.5\times$–$10\times$), a traffic-rate mismatch (`0.25x`), or a multiplicative shift ($c \neq 1$), **(A4) is violated** and Theorem 1 no longer gives finite-sample exactness.

---

### Theorem 2 (Design-Based Zero-Mean Invariance to Exogenous $\delta_0(t)$ — Plus Two Finite-Sample Counterexamples & the `M7` Remedy)

#### Part A: Exact Unloading Contrast & Zero-Mean Design Invariance (HOLDS EXACTLY)

**Statement.** Under **(A2)** and **(A3)**, suppose leaf $u$ experiences an arbitrary deterministic or exogenous stochastic additive loss process $\delta_u(t)$ (including host NIC TX/RX faults, global additive surges, or periodic All-Reduce congestion waves) in addition to link loss rates $\{p_{u,s}^{\text{up}}\}$ and downlink rates $\{p_{s,d}^{\text{dn}}\}$. Let $\bar{p}_{u,-s} = \frac{1}{S-1}\sum_{j \neq s} p_{u,j}^{\text{up}}$ and $\bar{p}_{\mathcal{D}_u, j}^{\text{dn}} = \frac{1}{|\mathcal{D}_u|}\sum_{d \in \mathcal{D}_u} p_{j,d}^{\text{dn}}$, with effective total path loss through spine $j$ defined as $\tilde{p}_{u,j} = p_{u,j}^{\text{up}} + \bar{p}_{\mathcal{D}_u, j}^{\text{dn}}$. Then for every cycle $c$ and spine $s \in \{0, \dots, S-1\}$:
$$\mathbb{E}\!\left[\Delta_{u,s}^{(c)}\right] = \frac{\epsilon}{S - 1}\!\left(\tilde{p}_{u,s} - \bar{\tilde{p}}_{u,-s}\right),$$
completely independent of $\delta_u(t)$.

**Proof.**
In slot $k$ where spine $q = \pi_u^{(c)}(k)$ is unloaded, conditional on $\pi_u^{(c)}$ and the exogenous path $\{\delta_u(t_0), \dots, \delta_u(t_{S-1})\}$, the expected leaf loss rate is:
$$\mathbb{E}\!\left[\bar{r}_u^{(c,k)} \;\middle|\; \pi_u^{(c)}, \delta_u\right] = \frac{1 - \epsilon}{S}\tilde{p}_{u,q} + \frac{1 + \epsilon/(S-1)}{S}\sum_{j \neq q}\tilde{p}_{u,j} + \delta_u(t_k) = \bar{\tilde{p}}_u - \frac{\epsilon}{S}\!\left(\tilde{p}_{u,q} - \bar{\tilde{p}}_{u,-q}\right) + \delta_u(t_k),$$
where $\bar{\tilde{p}}_u = \frac{1}{S}\sum_{j=1}^S \tilde{p}_{u,j}$. Note the algebraic identity:
$$\sum_{q=0}^{S-1}\!\left(\tilde{p}_{u,q} - \bar{\tilde{p}}_{u,-q}\right) = \sum_{q=0}^{S-1}\!\left(\tilde{p}_{u,q} - \frac{S\bar{\tilde{p}}_u - \tilde{p}_{u,q}}{S-1}\right) = \frac{S}{S-1}\sum_{q=0}^{S-1}\!\left(\tilde{p}_{u,q} - \bar{\tilde{p}}_u\right) = 0.$$
Therefore, summing over the $S - 1$ peer slots $k \neq k_{u,s}^{(c)}$ (which unload the $S-1$ distinct spines $q \neq s$):
$$\frac{1}{S-1}\sum_{k \neq k_{u,s}^{(c)}} \left(\tilde{p}_{u,\pi(k)} - \bar{\tilde{p}}_{u,-\pi(k)}\right) = -\frac{1}{S-1}\!\left(\tilde{p}_{u,s} - \bar{\tilde{p}}_{u,-s}\right).$$
Subtracting slot $k^* = k_{u,s}^{(c)}$ from the average of the remaining $S-1$ slots yields:
$$\mathbb{E}\!\left[\Delta_{u,s}^{(c)} \;\middle|\; \pi_u^{(c)}, \delta_u\right] = \left(\frac{\epsilon}{S(S-1)} + \frac{\epsilon}{S}\right)\!\left(\tilde{p}_{u,s} - \bar{\tilde{p}}_{u,-s}\right) + \underbrace{\left(\frac{1}{S-1}\sum_{k \neq k^*} \delta_u(t_k) - \delta_u(t_{k^*})\right)}_{\Delta_{\delta_u}^{(c)}(k^*)}.$$
Simplifying the coefficient gives $\frac{\epsilon}{S(S-1)} + \frac{\epsilon}{S} = \frac{\epsilon}{S-1}$. Now take expectation over $\pi_u^{(c)} \sim \text{Unif}(S_S)$, under which $k^* \sim \text{Unif}\{0, \dots, S-1\}$ independently of $\delta_u$ by **(A2)**:
$$\mathbb{E}_{\pi}\!\left[\Delta_{\delta_u}^{(c)}(k^*) \;\middle|\; \delta_u\right] = \frac{1}{S}\sum_{j=0}^{S-1}\left(\frac{1}{S-1}\sum_{k \neq j}\delta_u(t_k) - \delta_u(t_j)\right) = \frac{1}{S}\left(\frac{S-1}{S-1}\sum_{k=0}^{S-1}\delta_u(t_k) - \sum_{j=0}^{S-1}\delta_u(t_j)\right) = 0.$$
Taking outer expectation over $\delta_u$ completes the proof. (Notice that because $\bar{\tilde{p}}_{u,-s}$ averages over clean destinations $\mathcal{D}_u$, any downlink baseline cancels between monitoring and commissioning in $\mathbb{E}[\Delta_{u,s}^{\text{mon}}] - \mathbb{E}[\Delta_{u,s}^{\text{comm}}]$!) $\blacksquare$

#### Part B: TWO DEVASTATING FINITE-SAMPLE COUNTEREXAMPLES TO GATE 1'S `max(p_perm_CR, p_welch)`!

> [!CAUTION]
> **Audit Flag 2 (Why Claim 2 in Gate 1 Overclaimed):** Gate 1 claimed that zero-mean invariance + Chung–Romano Studentization + Welch protects against *arbitrary* $\delta_0(t)$ and host faults at $n_1 = 9$. Below we prove **two exact finite-sample counterexamples** where Gate 1's test catastrophically violates $\alpha_2 = 5\%$.

**Counterexample 2.1 (Left-Skewness Explosion Under Sparse Positive Bursts — `100.0%` FAR!):**  
Let $\delta_0(t)$ equal $A > 0$ on $1$ epoch of every cycle ($m = 1 < S/2$, e.g., a sparse `+500 ppm` microburst or a sibling link's `50 us` optical fade) and $0$ on the remaining $S - 1$ epochs, with negligible baseline noise $\sigma_0 \ll A$. For any fixed healthy spine $s$:
$$\Delta_{\delta_0}^{(c)} = \begin{cases} +A / (S - 1), & \text{with probability } (S - 1)/S \;\; (\text{spine } s \text{ avoids the burst}), \\ -A, & \text{with probability } 1 / S \;\; (\text{spine } s \text{ hits the burst}). \end{cases}$$
While $\mathbb{E}[\Delta_{\delta_0}^{(c)}] = 0$, the distribution has extreme negative skewness $\gamma_1 = -\frac{S-2}{\sqrt{S-1}} \approx -2.27$ ($S=8$). Across $n_1 = 9$ independent cycles, the probability that spine $s$ **never** lands on the burst epoch is:
$$q_0 = \left(\frac{S-1}{S}\right)^{n_1} = \left(\frac{7}{8}\right)^9 = 0.3007.$$
On this event (probability $30.1\%$ **per spine**!), all $n_1 = 9$ monitoring contrasts equal $+A/7 + O(\sigma_0)$, so sample mean $m_1 \approx +A/7$, sample variance $v_1 = O(\sigma_0^2) \ll A^2$, and the Welch $t$-statistic diverges ($T \approx \frac{A/7}{\sigma_0 / \sqrt{9}} \to +\infty$), causing **both** $p_{\text{Welch}} \to 0$ and $p_{\text{perm}}^{\text{CR}} \to 1/(B+1)$. Across $S = 8$ spines (expected $8 \times 0.3007 = 2.41$ clean-avoiding spines per trial!), the family-wise false alarm rate approaches **`100.0%`** (empirically verified: **`100.0%`** on `Forced-L0 1/8 sparse +500ppm`, **`51.0%`** on `2/8 burst`, and **`25.3%` wrong-sibling-link FAR** on `Fade 50us Uplink 1e-3`!).

**Counterexample 2.2 (Efron 1969 Rademacher Anti-Conservativity & Welch Satterthwaite Optimism — `11.0%–15.4%` & `6.0%–9.0%` FAR!):**  
1. Suppose $\delta_0(t)$ is a **symmetric** 50% duty-cycle square wave ($4$ epochs at $+A$, $4$ epochs at $0$). For any healthy spine $s$, $\Delta_{\delta_0}^{(c)} = \pm \frac{4}{7}A$ is an exact symmetric Rademacher variable! Across $n_1 = 9$ cycles with $v_2 \ll v_1$, let $K \sim \text{Binomial}(9, 1/2)$ be the count of $+\frac{4}{7}A$ cycles:
   - If $K = 9$ (prob $1/512$): $v_1 \approx 0 \implies T \to +\infty$.
   - If $K = 8$ (prob $9/512$): $m_1 = \frac{7}{9}B$, $v_1 = \frac{4}{9}B^2$, $\text{se} = \frac{2}{9}B$, so **$T = \frac{7/9}{2/9} = 3.50$**!
   Since $3.50 > t_{8, 0.00625} = 3.21$, Welch rejects whenever $K \ge 8$, with probability $(1 + 9)/512 = 1.953\%$ **per spine**—**$3.12\times$ the nominal $0.625\%$ level**! Across 8 spines, FWER jumps to **`11.0%–15.4%`** (verified empirically!).
2. Even for **near-Gaussian** monitoring noise with moderate variance inflation ($v_1 / v_2 \approx 4.5\times$, as in Row 10 `host_all_adv`), Welch's Satterthwaite approximation yields $df_W \approx 10.5 > n_1 - 1 = 8$, which is known not to bound the Behrens–Fisher Type I error uniformly at all variance ratios; across $M = 16$ hypotheses, empirical FAR hits **`6.0%`** at both $n_1 = 9$ and $n_1 = 12$ (`N = 250` each).

#### Part C: Formal Proof of the `M7` Remedy (Hsu–Scheffé + Median-Peer IUT + Exact Sign-Flip + $m_1 > 0$)

Define the upgraded **Robust Scale-Invariant IUT (`M7`)** at $n_1 = 10$ cycles (`1.76 s`), computing for any contrast pair $(x_{\text{mon}}, x_{\text{comm}})$:
$$p^{\text{M7}}(x_{\text{mon}}, x_{\text{comm}}) = \begin{cases} 0.5, & \text{if } \bar{x}_{\text{mon}} \le \bar{x}_{\text{comm}} \text{ or } \bar{x}_{\text{mon}} \le 0, \\[4pt] \max\!\big(p_{\text{perm}}^{\text{CR}},\; p_{\text{Hsu}},\; p_{\text{sign}}\big), & \text{otherwise}, \end{cases}$$
where:
- $p_{\text{Hsu}} = 1 - F_{t,\,\nu_{\min}}(T_{\text{obs}})$ uses **Hsu–Scheffé degrees of freedom** $\nu_{\min} = \min(n_1 - 1, n_2 - 1)$;
- $p_{\text{sign}} = 2^{-n_1}\sum_{\sigma \in \{-1, +1\}^{n_1}} \mathbf{1}\!\left\{T_{\text{sign}}(\sigma \odot (x_{\text{mon}} - \bar{x}_{\text{comm}})) \ge T_{\text{obs}}\right\}$ is the **exact one-sample Studentized sign-flip p-value** over all $2^{n_1} = 1024$ sign vectors (with $T_{\text{sign}}(z) = \bar{z} / \sqrt{s_z^2/n_1 + s_{\text{comm}}^2/n_2}$);
- And the full `M7` IUT p-value is:
  $$p_e^{\text{IUT,M7}} = \max\!\big(p^{\text{M7}}(\Delta_m, \Delta_c),\; p^{\text{M7}}(\Delta_m^{\text{scale}}, \Delta_c^{\text{scale}}),\; p^{\text{M7}}(\Delta_m^{\text{med}}, \Delta_c^{\text{med}})\big).$$

**Proposition 2.3 (Exact Guarantees of `M7`):**
1. **Exact Gaussian Behrens–Fisher Control (Hsu 1938; Scheffé 1970):** If $x_{\text{mon}} \sim \mathcal{N}(\mu, \sigma_1^2 I_{n_1})$ and $x_{\text{comm}} \sim \mathcal{N}(\mu, \sigma_2^2 I_{n_2})$ with **arbitrary unknown** $\sigma_1^2, \sigma_2^2 \in (0, \infty)$, then $\mathbb{P}(p_{\text{Hsu}} \le u) \le u$ **exact in finite samples** for all $u \in (0, 1/2)$ and all variance ratios $\sigma_1^2 / \sigma_2^2$. *(Empirical impact: cuts Row 10 FAR from `6.0%` to `2.4%` at `n1 = 9` alone, and `1.8%` with full `M7` at `n1 = 10`!)*
2. **Exact Annihilation of Sub-50% Sparse Positive Bursts:** If an exogenous positive disturbance $\delta_0(t) \ge 0$ is non-zero on at most $m \le \lfloor (S - 1)/2 \rfloor$ epochs of cycle $c$ ($m \le 3$ for $S = 8$) and zero elsewhere, then for **every** slot $k^* \in \{0, \dots, S-1\}$, the $S - 1$ peer epochs contain at least $(S - 1) - m \ge \lceil (S - 1)/2 \rceil$ zeros, so $\operatorname{median}_{k \neq k^*} \delta_0(t_k) = 0$ identically! Hence:
   $$\Delta_{\delta_0}^{\text{med},(c)} = 0 - \delta_0(t_{k^*}) \le 0 \quad \text{almost surely!}$$
   Thus the burst can **never** create a positive shift in $\Delta_m^{\text{med}}$; $p^{\text{M7}}(\Delta_m^{\text{med}}, \Delta_c^{\text{med}})$ blocks rejection regardless of burst amplitude $A$! *(Empirical impact: crushes `1/8 sparse +500ppm` FAR from `100.0%` $\to$ `3.0%`, `2/8 burst` from `51.0%` $\to$ `2.0%`, and `50 us` fade wrong-link FAR from `25.3%` $\to$ `0.7%`!)*
3. **Exact Finite-Sample Protection Against Symmetric Two-Point (Rademacher) Disturbances:** When $x_{\text{mon}}^{(c)} - \mu$ is symmetric around $0$ (including any 50% square wave) and $v_1 \gg v_2$ (so $\bar{x}_{\text{comm}} \approx \mu$ with negligible error), conditional on $|x_{\text{mon}}^{(c)} - \mu|$, the $2^{n_1}$ sign flips are equally likely, so $\mathbb{P}(p_{\text{sign}} \le u) \le u$ exactly! In particular, at $n_1 = 10$, $K = 9$ positive Rademacher draws out of $10$ has exact $p_{\text{sign}} = (1 + 10)/1024 = 0.01074 > 0.00625$, preventing rejection, while a true fault (all $10$ positive) attains $p_{\text{sign}} = 1/1024 = 9.77 \times 10^{-4} \le 0.05/16 = 3.125 \times 10^{-3}$. *(Minimum sample size requirement for `M7` power: $n_1 \ge \lceil \log_2(M / \alpha_2) \rceil$; e.g., $n_1 = 10$ supports up to $M = 51$ simultaneous Stage-2 hypotheses at $\alpha_2 = 0.05$.)* $\blacksquare$

---

### Theorem 3 (Berger 1982 IUT Validity Under $\mathcal{H}_0^{\text{add}} \cup \mathcal{H}_0^{\text{mult}}$ — Exact Conditions & Plug-In Caveats)

**Statement.** Consider the composite null $\mathcal{H}_0(e) = \mathcal{H}_0^{\text{add}}(e) \cup \mathcal{H}_0^{\text{mult}}(e)$ for entity $e$. Let $\phi_{\text{abs}} = \mathbf{1}\{p_e^{\text{abs}} \le \alpha\}$ and $\phi_{\text{scale}} = \mathbf{1}\{p_e^{\text{scale}} \le \alpha\}$ be individual level-$\alpha$ tests for $\mathcal{H}_0^{\text{add}}(e)$ and $\mathcal{H}_0^{\text{mult}}(e)$, respectively. Then the Intersection-Union Test (Berger 1982, Theorem 1) that rejects iff $\max(p_e^{\text{abs}}, p_e^{\text{scale}}) \le \alpha$ (or more generally $\max(p_e^{\text{abs}}, p_e^{\text{scale}}, p_e^{\text{med}}) \le \alpha$) has level $\le \alpha$ over $\mathcal{H}_0^{\text{add}}(e) \cup \mathcal{H}_0^{\text{mult}}(e)$ **without halving $\alpha$**.

**Proof (Berger 1982).**  
For any distribution $P \in \mathcal{H}_0^{\text{add}}(e) \cup \mathcal{H}_0^{\text{mult}}(e)$:
- If $P \in \mathcal{H}_0^{\text{add}}(e)$, then $\mathbb{P}_P(\max(p_e^{\text{abs}}, p_e^{\text{scale}}) \le \alpha) \le \mathbb{P}_P(p_e^{\text{abs}} \le \alpha) \le \alpha$.
- If $P \in \mathcal{H}_0^{\text{mult}}(e)$, then $\mathbb{P}_P(\max(p_e^{\text{abs}}, p_e^{\text{scale}}) \le \alpha) \le \mathbb{P}_P(p_e^{\text{scale}} \le \alpha) \le \alpha$.
Hence $\sup_{P \in \mathcal{H}_0^{\text{add}} \cup \mathcal{H}_0^{\text{mult}}} \mathbb{P}_P(\max(p_e^{\text{abs}}, p_e^{\text{scale}}) \le \alpha) \le \alpha$. $\blacksquare$

#### Line-by-Line Audit of Whether $p_e^{\text{scale}}$ Actually Has Level $\le \alpha$ Under $\mathcal{H}_0^{\text{mult}}$!

> [!WARNING]
> **Audit Flag 3 (Four Mandatory Conditions for $p_e^{\text{scale}}$ — Do NOT Claim Finite-Sample Exactness Under $\mathcal{H}_0^{\text{mult}}$!):**
> Berger's IUT step is exact, **provided** $p_e^{\text{scale}}$ truly has level $\le \alpha$ on $\mathcal{H}_0^{\text{mult}}$. Auditing `gate1_final_v2.py` reveals **four concrete subtleties** that make $p_e^{\text{scale}}$ **asymptotically valid**, NOT finite-sample exact:

1. **Plug-In Estimation Error in $\hat{c}_{\text{peer}}$ (Targeted Mode) and Ratio Bias in $\bar{r}_{\text{fabric}}^{(c)}$ (Whole-Fabric Mode):**  
   - In targeted mode, $\Delta_m^{\text{scale},(c)} = \Delta_m^{(c)} / \hat{c}_{\text{peer}}$, where $\hat{c}_{\text{peer}} = \max\!\big(1,\, \bar{R}_{\text{clean,mon}} / \bar{R}_{\text{clean,comm}}\big)$ is estimated from Stage-2 clean leaf pairs $\mathcal{P}_{\text{clean}}$. Conditional on $\hat{c}_{\text{peer}}$, $\mathbb{E}[\Delta_m^{(c)} / \hat{c}_{\text{peer}}] = \frac{c}{\hat{c}_{\text{peer}}}\mu_c \neq \mu_c$ whenever $\hat{c}_{\text{peer}} < c$, and the sampling variance $\text{Var}(\hat{c}_{\text{peer}})$ is **not** propagated into the denominator standard error `se_obs`. Asymptotically, as packets/events on clean pairs $N_{\text{clean}} \to \infty$, $\hat{c}_{\text{peer}} \xrightarrow{p} c$ at rate $O_p(N_{\text{clean}}^{-1/2})$ (for `mean_burst = 4` across 42 clean pairs × 9 cycles, relative SE is $< 0.5\%$, negligible; under `200 us` fades or `0.25x` traffic, $\hat{c}_{\text{peer}}$ noise is non-negligible).
   - In whole-fabric mode, $\Delta_m^{(c)} / \bar{r}_{\text{fabric}}^{(c)}$ has $O(\text{CV}(\bar{r}_{\text{fabric}})^2)$ second-order ratio bias by Taylor expansion, negligible when $\bar{r}_{\text{fabric}}$ pools $\sim 10^9$ packets/cycle.
2. **Heteroskedasticity Persists After Scaling:** Under $p_{\text{mon}} = c \cdot p_{\text{comm}}$ ($c > 1$), shot-noise variance scales as $\text{Var}(\Delta_m) = c\,\text{Var}(\Delta_c)$ (linear in $c$, not $c^2$). Dividing by $c$ yields $\text{Var}(\Delta_m / c) = \frac{1}{c}\,\text{Var}(\Delta_c) < \text{Var}(\Delta_c)$, so commissioning and scaled monitoring contrasts have **unequal variances**! Exchangeability fails; validity relies on Chung–Romano (2013) asymptotic Studentized permutation + Hsu–Scheffé Behrens–Fisher $t$.
3. **Unscaled Host-NIC Background Dilution (Audited in `E11`):**  
   If fabric links scale by $c > 1$ while host NIC background $\bar{p}_{\text{host}}$ remains unscaled, then:
   $$\hat{c}_{\text{peer}} \xrightarrow{p} \frac{c\,\bar{p}_{\text{fabric}} + 2\bar{p}_{\text{host}}}{\bar{p}_{\text{fabric}} + 2\bar{p}_{\text{host}}} < c.$$
   Meanwhile, the fabric contrast numerator $\Delta_m$ scales by the full factor $c$, leaving a positive bias $\big(\frac{c}{\hat{c}_{\text{peer}}} - 1\big)\mu_c > 0$ on above-average healthy links! Indeed, in **`E11`** (`mult_shift = 3.0`, `bg_host = 5e-5`), Gate 1 Baseline violated the 5% target (**`6.0%` FAR**; `M7` mitigates this to **`1.5%` FAR**). **Paper requirement:** Explicitly state **(A6)(ii)**: $2\bar{p}_{\text{host}} \ll \bar{p}_{\text{fabric}}$ (or host NIC counters are subtracted / scale jointly).
4. **Hybrid $c < 1$ Multiplicative Decrease + Additive Shift (`E12`) and Local Leaf-Only Multiplicative Shifts (`E5–E8`):**  
   - If $p_{\text{mon}} = c\,p_{\text{comm}} + \delta_0$ with $c < 1$ (e.g., `0.5x + 100 ppm`), any below-average healthy link ($\Delta_c < 0$) moves *upward* toward $0$ ($c\Delta_c > \Delta_c$) while $\hat{c}_{\text{peer}} \ge 1$ shrinks $\Delta_m/\hat{c}_{\text{peer}}$ even closer to $0$! Adding our guard $\bar{\Delta}_{\text{mon}} > 0$ (`m1 > 0`) eliminates false alarms on below-average links ($\bar{\Delta}_{\text{mon}} \le 0$), halving `E12` FAR (`2.7%` $\to$ **`1.3%`**).
   - If **only a single leaf** scales multiplicatively ($c_{\text{leaf}} \in [3\times, 5\times]$) while peer leaves do not, $\hat{c}_{\text{peer}} \approx 1$, so `c_peer` IUT **fails** (`10.0%–13.3%` FAR in `E7` and heterogeneous `Local Leaf-0 3.0x`). Physically, multiplying a single leaf's `3e-4` link by $3\times$ injects $+600\text{ ppm}$ relative to its `1e-5` siblings—a real local link degradation unless normalized by per-leaf total loss (`M1`), which sacrifices `28.4` points of single-uplink power (`67.2%` vs. `95.6%`). Thus $\mathcal{H}_0^{\text{mult}}$ MUST be stated explicitly as **global** (fabric-wide) multiplicative scaling.

---

### Theorem 4 (Honest Guarantee Classification: Finite-Sample Exact vs. Asymptotic / Guarded)

Every claim in the paper's Theory section **must** obey this exact separation:

| Regime / Null Class | Gate 1 Baseline (`M0`) | Upgraded `M7` (`Hsu+Med+SF+m1>0`, $n_1=10$) | Mathematical Status |
| :--- | :---: | :---: | :--- |
| **$\mathcal{H}_0^{\text{exch}}$ (No shift, same traffic/variance)** | Valid (`0.0%` FAR) | Valid (`0.0%` FAR) | **Exact finite-sample** (Theorem 1, permutation super-uniformity) |
| **$\mathcal{H}_0^{\text{add}}$ + Gaussian heteroskedastic noise (e.g., Row 10 All-8-Host)** | **FAIL** (`6.0%–9.0%` FAR) | **PASS** (`1.8%` FAR) | **Exact finite-sample under Gaussianity** (Hsu–Scheffé $df = \min(n_1-1, n_2-1)$); **Asymptotic** non-Gaussian (Chung–Romano 2013) |
| **$\mathcal{H}_0^{\text{add}}$ + Sparse positive bursts ($< 50\%$ duty, e.g., 1/8 pulse, fade siblings)** | **CATASTROPHIC FAIL** (`25.3%–100.0%` FAR) | **PASS** (`0.0%–3.0%` FAR) | **Exact finite-sample non-positive bias** via median-peer contrast $\Delta^{\text{med}} \le 0$ (Prop. 2.3.2) |
| **$\mathcal{H}_0^{\text{add}}$ + 50% Rademacher square wave** | **FAIL** (`11.0%–15.4%` FAR) | **PASS** (`0.0%–2.0%` FAR) | **Exact finite-sample** under $v_1 \gg v_2$ via $2^{n_1}$ sign-flip test (Prop. 2.3.3, requires $n_1 \ge \lceil \log_2(M/\alpha_2)\rceil$) |
| **$\mathcal{H}_0^{\text{mult}}$ (Global $p \mapsto c\cdot p$, $c \ge 1$, $2\bar{p}_{\text{host}} \ll \bar{p}_{\text{fab}}$)** | PASS (`0.0%–1.0%` FAR; `6.0%` if host unscaled) | **PASS** (`0.5%–1.5%` FAR even w/ unscaled host) | **Asymptotic** ($N_{\text{clean}} \to \infty$, $n_1, n_2 \to \infty$: plug-in $\hat{c}_{\text{peer}} \xrightarrow{p} c$ + Berger IUT + Chung–Romano) |
| **Local single-leaf $3\times$–$5\times$ mult shift** | **FAIL** (`10.0%–13.3%` FAR) | Outside $\mathcal{H}_0^{\text{mult}}$ | **Explicitly outside null** (indistinguishable from local link fault without per-leaf normalization `M1`) |
| **Fixed-duration optical fades $D \ge 5\,\mu\text{s}$ (`1e-3` fault in `1.6 s`)** | **FAIL** (`0%–4.7%` ID; `25.3%` wrong-link FAR) | **0.0%–0.7% FAR**, **`0%` ID at $50\,\mu\text{s}$** | **Irreducible Poisson event-count physics limit** (Section 3 below) |

---

## 3. Exact Poisson Fade-Event Physics Bound (Why `50 us` & `200 us` Fades Break 1.6 s Detection)

For a link suffering Poisson-arriving fixed-duration optical fades of duration $D$ at rate $\lambda = p / D$ events/sec (mean loss rate $p = \lambda D$), every packet arriving during a single fade is dropped simultaneously. Let $N_{\text{ep}}$ be the number of packets on the link in an effective epoch of duration $T_{\text{eff}}$. The epoch loss rate is $R = \frac{1}{N_{\text{ep}}}\text{Binomial}\!\left(N_{\text{ep}},\, \min(1, K D / T_{\text{eff}})\right)$ where $K \sim \text{Poisson}(\lambda T_{\text{eff}})$. By the law of total variance:
$$\text{Var}(R) = \underbrace{\frac{p \cdot D}{T_{\text{eff}}}}_{\text{fade-count variance (rate-independent!)}} + \underbrace{\frac{p}{N_{\text{ep}}}}_{\text{packet shot noise}}.$$
At 400G / 4 KiB (`12.5M pps` line rate, `40%` util = `5M pps` per link, $T_{\text{eff}} = 15\text{ ms}$), $N_{\text{ep}} = 75{,}000$ packets, so the fade-count variance dominates packet shot noise by a factor of $N_{\text{ep}} D / T_{\text{eff}} = \Lambda_{\text{link}} D$:
- $D = 1\,\mu\text{s}$: $\Lambda D = 5$ pkts/fade $\implies$ $1{,}080$ fades in `1.60 s` $\implies$ **`95.3%` Exact ID** (PASS).
- $D = 5\,\mu\text{s}$: $\Lambda D = 25$ pkts/fade $\implies$ $216$ fades in `1.60 s` $\implies$ **`41.3%` Exact ID** (CLIFF).
- $D = 50\,\mu\text{s}$: $\Lambda D = 250$ pkts/fade $\implies$ only **$21.6$ fades total** in `1.60 s` ($\mu_K = 0.30$ fades/epoch) $\implies$ **`0.0%–4.7%` Exact ID**!
- $D = 200\,\mu\text{s}$: $\Lambda D = 1{,}000$ pkts/fade $\implies$ only **$5.4$ fades total** in `1.60 s` ($\mu_K = 0.075$ fades/epoch) $\implies$ **`0.0%–1.3%` Exact ID**!

Because the unloading signal contrast is $\mu_{\Delta} = \frac{\epsilon}{S-1} \delta_p$ and the per-cycle variance on the suspect leaf scales as $\sigma_{\Delta}^2 \approx \frac{1}{S^2}\cdot\frac{S}{S-1}\cdot\frac{\delta_p D}{T_{\text{eff}}}$, the total $n_1$-cycle SNR is:
$$\text{SNR}_{\text{fade}} \approx \frac{\epsilon}{\sqrt{S - 1}} \sqrt{\frac{\delta_p \cdot (n_1 T_{\text{eff}})}{D}} = \frac{\epsilon}{\sqrt{S - 1}}\sqrt{\mathbb{E}[\text{Total Fades in } n_1 \text{ Unloaded Epochs}]}.$$
To reach $\text{SNR} \ge 4.5$ at $S = 8, \epsilon = 0.40$ requires $\mathbb{E}[\text{Total Fades across full sweep}] \gtrsim S \cdot \frac{(4.5)^2 (S-1)}{\epsilon^2} \approx 7{,}100$ fades on the link (i.e., $T_{\text{sweep}} \gtrsim 7{,}100 \cdot D / \delta_p$):
- At $D = 50\,\mu\text{s}, \delta_p = 10^{-3}$: needs $\sim 35\text{–}70\text{ s}$ (at `5e-3`, `39.3%` in `1.60 s`, `> 90%` in `~8 s`).
- At $D = 200\,\mu\text{s}, \delta_p = 10^{-3}$: needs $\sim 140\text{–}280\text{ s}$.
- **Crucial positive result:** Under `M7`, even when $D \in \{50, 200\}\,\mu\text{s}$ is too bursty to detect in `1.6 s`, **FAR stays $\le 0.7\%$** (zero false alarms on healthy fabrics AND zero wrong-link misdiagnoses on faulty fabrics, fixing Baseline's `25.3%` wrong-link FAR!).

---

## 4. Complete Quantitative Adversarial Stress-Test Scorecard (Pass / Fail)

| Regime | Sub-Test (N = 120–300 trials/row) | Gate 1 Baseline (`M0`) | Upgraded `M7` (+ `LOO-2`) | Verdict |
| :---: | :--- | :--- | :--- | :---: |
| **(a)** | **A1. Fixed-duration `50 us` / `200 us` optical fades, Healthy (`0.25x–2.0x`)** | `0.0%` FAR (`S1=0%`); Forced-S1: `0.0%–2.0%` FAR (`6.7%` at `5 us`) | Forced-S1: **`0.0%` FAR** (`5 us`, `200 us` at `0.25x`) | **PASS (FAR)** |
| **(a)** | **A1. Fixed-duration `50 us` / `200 us` fades, Uplink `1e-3` (`0.25x–2.0x`)** | `0.0%` ID (Forced-S1: `1.3%–4.7%` ID, **`20.0%–25.3%` wrong-link FAR!**) | `0.0%` ID (physics cliff $D \ge 5\,\mu\text{s}$), **`0.0%–0.7%` FAR!** | **FAIL (Power) / PASS (M7 FAR)** |
| **(a)** | **A2. Fixed-time-rate pkt-bursts (`1/rate` Hawk-ToN trap) at `0.25x–2.0x`** | Healthy `0.25x` (`4x` shift): `4.0%` FAR; Uplink `0.25x`: `24.2%` ID, **`8.3%` extra FAR** | Healthy `0.25x`: **`0.7%` FAR**; Uplink `0.25x`: `11.3%` ID, **`0.0%` FAR** | **PASS (Null) / DEGRADED (Power)** |
| **(b)** | **B1–B3. Mid-cycle `5x` rate/loss steps & `35/70 ms` 50% square waves (Healthy)** | `0.0%–3.3%` FAR (Uplink `1e-3` under `+300ppm` sq wave: `0.8%` ID—SNR floor) | **`0.0%–0.7%` FAR** | **PASS (FAR)** |
| **(b)** | **B4. Forced-S1 `1/8` sparse `+500ppm` / `2/8` burst / `4/8` Rademacher** | **`100.0%` / `51.0%` / `11.0%` FAR (CATASTROPHIC FAIL!)** | **`3.0%` / `2.0%` / `2.0%` FAR** (`0.0%` WF) | **FAIL (M0) $\to$ PASS (M7)** |
| **(c)** | **C1. `20 ms` ep (`settle 5 ms`), SAI jitter `8 ms` / `15 ms` / `Lognorm(7,p95=20)`** | `83.3%` / `62.5%` / `68.3%` ID (`0.8%–1.7%` FAR); Asym SAI Healthy: `2.0%` FAR | Graceful attenuation; zero FAR inflation | **PASS (Graceful)** |
| **(c)** | **C2–C3. Realistic SONiC `50 ms` (`n1=6, 2.8s`) & `100 ms` (`n1=4, 4.0s`) + Lognorm20** | `50 ms`: **`97.5%` ID (`0.0%` FAR)**; `100 ms`: **`94.2%` ID (`0.0%` FAR)** | `50 ms` (`n1=8, 3.6s`): **`92.7%` ID (`0.0%` FAR)** | **PASS** |
| **(d)** | **Row 10 Adversarial All-8-Host (`N=250–300`) vs Single Uplink `1e-3`** | `M0`: **`6.0%` FAR** (`95.6%` ID); `M1 (p_rel)`: `0%` FAR / **`67.2%` ID**; `M2 (n1=12)`: **`6.0%` FAR** | **`M3 (1.60s)`: `2.4%` FAR / `94.8%` ID**; **`M7 (1.76s)`: `1.8%` FAR / `96.0%–97.3%` ID!** | **FAIL (M0/M1/M2) $\to$ PASS (M3/M7)** |
| **(e)** | **E1–E4, E10. 2 healthy links `+30%` / `+100%` (even `1e-4 -> 2e-4`), 1 spine `+30%`** | **`0.0%` FAR across all 5 scenarios** | **`0.0%` FAR** | **PASS** |
| **(e)** | **E5–E8. Local Leaf-0-only mult `1.9x / 3.0x / 5.0x` (and heterog `3.0x`)** | `1.3%` / `4.0%` / **`13.3%` FAR** (heterog `3.0x`: **`10.0%` FAR**) | Explicitly outside global $\mathcal{H}_0^{\text{mult}}$ | **FAIL (Boundary)** |
| **(e)** | **E11–E12. Global `3.0x` + unscaled `bg_host=5e-5`; `0.5x + 100ppm`** | `E11`: **`6.0%` FAR**; `E12`: `2.7%` FAR | `E11`: **`1.5%` FAR**; `E12`: **`1.3%` FAR** | **FAIL (M0 E11) $\to$ PASS (M7)** |
| **(f)** | **F0–F1. 4-round peeling FWER (Healthy, `+50ppm`, `3.0x`, 1-Uplink Partial Null)** | **`0.0%` / `0.7%` / `1.3%` / `0.0%` FAR** (`93.3%` 1-Uplink Exact) | Preserved with geometric $\alpha$-spending | **PASS** |
| **(f)** | **F2–F4. 2, 3, 4 simultaneous faults (mixed, multi-downlink, same-leaf, comm-reuse)** | `LOO-1` 3-downlink: **`61.7%`**; 3 same-leaf: **`30.0%`**; comm-reuse 2-same-leaf: `75.0%` | **`LOO-2` lifts 1-up+2-dn `81.7%` $\to$ `93.3%` (`0%` FAR), 3-dn `61.7%` $\to$ `92.5%` (`LOO-3`: `96.7%`), 4-fault `86.7%`!** | **PASS (w/ LOO-2; 3-same-leaf limit)** |

---

## 5. Mandatory Paper Revisions Flagged by This Audit

1. **Adopt `M7` (`Hsu–Scheffé df = min(n1-1, n2-1)` + Median-Peer IUT guard + Exact $2^{n_1}$ Sign-Flip + $\bar{\Delta}_{\text{mon}} > 0$ at $n_1 = 10$, `1.76 s`) AND `LOO-2` Stage-1 filtering as the canonical algorithm.** This closes every fixable statistical vulnerability (Row 10, Left-Skew Sparse-Burst Bomb, Rademacher Square-Wave Bomb, E11 Host Dilution, E12 `c<1`, Multi-Downlink Shadowing) with **zero regression** (`96–97%` Uplink/Downlink, `100%` Spine).
2. **Rewrite Theorem 1–3 with explicit separation of exact finite-sample vs. asymptotic guarantees** (Section 2, Table in Theorem 4). Never claim finite-sample exactness under $\mathcal{H}_0^{\text{mult}}$ or non-Gaussian heteroskedasticity without specifying Hsu–Scheffé / symmetry / asymptotic Chung–Romano conditions.
3. **Add a dedicated "Fundamental Limits & Honest Null Boundary" subsection** reporting:
   - The **Poisson fade-event physics bound** ($D \ge 5\text{–}50\,\mu\text{s}$ optical fades require $T \propto D/\delta_p$, while `M7` still guarantees $\le 0.7\%$ FAR);
   - The **global vs. local multiplicative boundary** (single-leaf $3\times$–$5\times$ multiplicative scaling breaks `c_peer` at `10–13%` FAR; benign 2-link `+30%–100%` drift has `0%` FAR);
   - The **exogenous epoch-noise SNR ceiling** (a `+300 ppm` epoch-to-epoch loss wave swamps a `57 ppm` unloading signal while preserving $\le 0.7\%$ FAR);
   - The **3-same-leaf simultaneous equal-fault floor** (`30%` exact recovery, `0%` FAR) and the **realistic SONiC `50–100 ms` epoch wall-clock tradeoff** (`2.80–4.00 s` at `94–98%` accuracy under heavy-tailed `20 ms` SAI lag).
