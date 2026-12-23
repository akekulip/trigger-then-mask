"""Gate 2D-CANONICAL: Faithful, Anti-Strawman Head-to-Head Literature Benchmark
Comparing Trigger-then-Mask (G_{-s} + LOO-2 + M7) against faithful implementations of
published localization paradigms on an identical 8x8 400G Clos (128 inter-switch links,
4 KiB MTU, mean-4 silent bursts, 1-100 ppm heterogeneous background silent loss):

  1. Trigger-then-Mask (20 ms Fast Path: UEC Host RTX-NACK or direct SAI, 1.76 s)
  2. Trigger-then-Mask (100 ms Unmodified Stock SONiC flex-counter floor, 8.80 s)
  3. SpraySense (Krebs et al., NSDI '27 / arXiv:2605.03702):
       Destination-leaf per-spine arrival counters on 2-hop paths (u -> s -> d),
       realistic JSQ(2) switch adaptive routing variance (Table 3: ~12x tighter than
       random spraying), analytical uniform expectation N/S, centralized path
       intersection (Sec. 3.6), evaluated over the same 1.76 s aggregation window
       (requires programmable P4 switch + 133 LoC host CCL flow announcements).
  4. 007 (Arzani et al., NSDI '18):
       Exact Algorithm 1 (Sec. 5.1): binary per-flow voting (1/h per link on flows
       with >=1 retransmission), scale-invariant relative threshold v(l) >= theta * sum(v),
       and iterative topology-based vote adjustment. Sanity-checked on static ECMP first.
  5. NetBouncer (Tan et al., NSDI '19):
       Bidirectional IP-in-IP packet bouncing (u -> s -> u; Sec. 3.2),
       DETECTBADDEVICES (Sec. 4.4, Fig. 3), and regularized non-convex Coordinate Descent
       (Sec. 5.3, Fig. 5) under size-independent (flat) silent drops at two probe budgets:
       - Low-overhead (1,000 probes/link per 1.76 s, ~0.01% bandwidth)
       - High-rate (100,000 probes/link per 1.76 s, ~0.8% continuous bandwidth at 4 KiB)
       Credited for undirected link localization (bidirectional bouncing cannot separate
       uplink vs. downlink direction per Sec. 3.2) and for internal spine device detection.

Every rival threshold is calibrated on healthy commissioning runs to <= 4% FAR.
Unknown/dynamic 5% DLB weight skew (Row 8) is applied identically to ALL systems
(including Trigger-then-Mask!).
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_canonical_m7_mask_verify as canon


def eval_spraysense_faithful(
    L=8, S=8, duration_s=1.76, fault_mode="none", delta_p=1e-3,
    mean_burst=4.0, mult_shift=1.0, unknown_weight_skew=0.0,
    n_trials=200, seed=7101
):
    """Faithful SpraySense (NSDI '27, Sec. 3.5-3.6 & 5.3):
    - Destination leaf d counts packets arriving from source leaf u via spine s (2-hop path).
    - JSQ(2) switch adaptive routing variance modeled from SpraySense Table 3 (~1/12 of
      multinomial random-spraying variance, generous to SpraySense).
    - No retransmission inflation (generous to SpraySense; App. A notes retransmissions
      degrade accuracy).
    - Analytical uniform expectation lambda = N_pair / S (from CCL flow announcements).
    - Centralized path intersection (Sec. 3.6) across (u, d, s) flagged paths.
    """
    rng = np.random.default_rng(seed)
    link_pps = 12_500_000 * 0.80  # 400G link at 80% load = 10M pps
    n_pair_total = int((S * link_pps * duration_s) / (L - 1))  # packets per (u, d) pair
    exp_per_spine = n_pair_total / float(S)
    # JSQ(2) spraying std: ~sqrt((N/S)*(1-1/S)/12) per SpraySense Table 3 (18k vs 221k)
    jsq2_std = np.sqrt(exp_per_spine * (1.0 - 1.0 / S) / 12.0)

    def simulate_deficits(r_local, fmode, dp, msh, skew):
        bg_up = 10.0 ** r_local.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** r_local.uniform(-6, -4, size=(S, L))
        p_up = bg_up * msh
        p_dn = bg_dn * msh
        if fmode == "uplink":
            p_up[0, 0] += dp
        elif fmode == "downlink":
            p_dn[0, 1] += dp
        elif fmode == "spine":
            p_up[:, 0] += dp
            p_dn[0, :] += dp

        # True spine weights (uniform 1/S unless unknown dynamic DLB/REPS skew is present)
        w_sp = np.full(S, 1.0 / S)
        if skew > 0.0:
            w_sp[2] *= (1.0 - skew)
            w_sp /= w_sp.sum()

        # Draw actual packets sent on each 2-hop path (u, d, s) with zero-sum JSQ(2) jitter
        mean_sent = n_pair_total * w_sp[None, None, :]
        jitter = r_local.normal(0.0, jsq2_std, size=(L, L, S))
        jitter -= jitter.mean(axis=2, keepdims=True)
        n_sent = np.maximum(1, np.round(mean_sent + jitter)).astype(np.int64)
        for u in range(L):
            n_sent[u, u, :] = 0

        # Independent silent drops on uplink (u,s) and downlink (s,d)
        p_path = p_up[:, None, :] + p_dn.T[None, :, :]
        drops = canon.draw_burst_losses_vec(r_local, n_sent, p_path, mean_burst)
        arrivals = n_sent - drops

        # SpraySense arrival deficit relative to announced uniform expectation N_pair / S
        deficit = (exp_per_spine - arrivals) / exp_per_spine
        for u in range(L):
            deficit[u, u, :] = -1.0
        return deficit

    def intersect_paths(deficit, tau):
        flagged = deficit > tau  # shape (L, L, S)
        f_sp, f_up, f_dn = [], [], []
        # 1. Whole spine switch: >= 75% of all L*(L-1) paths through s are flagged
        for s in range(S):
            if flagged[:, :, s].sum() >= int(np.ceil(0.75 * L * (L - 1))):
                f_sp.append(s)
        # 2. Uplink (u, s) or Downlink (s, d) for non-spine-flagged spines
        maj = int(np.ceil(0.75 * (L - 1)))  # 6 of 7 peers
        for s in range(S):
            if s in f_sp:
                continue
            for u in range(L):
                if flagged[u, :, s].sum() >= maj:
                    f_up.append((u, s))
            for d in range(L):
                if flagged[:, d, s].sum() >= maj:
                    f_dn.append((s, d))
        return f_up, f_dn, f_sp

    # Calibrate per-path deficit threshold tau on 250 healthy commissioning runs (<= 4% FAR)
    cal_rng = np.random.default_rng(seed + 999)
    cal_defs = [simulate_deficits(cal_rng, "none", 0.0, 1.0, 0.0) for _ in range(250)]
    # Pick tightest tau such that path-intersection healthy FAR <= 4%
    # Each link requires maj=6 of 7 paths exceeding tau; order-statistic score per link is the 2nd-smallest of 7
    link_scores = []
    for dmat in cal_defs:
        sc = []
        for s in range(S):
            for u in range(L):
                vals = np.sort(dmat[u, np.arange(L) != u, s])
                sc.append(vals[L - 1 - int(np.ceil(0.75 * (L - 1)))])
            for d in range(L):
                vals = np.sort(dmat[np.arange(L) != d, d, s])
                sc.append(vals[L - 1 - int(np.ceil(0.75 * (L - 1)))])
        link_scores.append(max(sc))
    tau = float(np.quantile(link_scores, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        dmat = simulate_deficits(rng, fault_mode, delta_p, mult_shift, unknown_weight_skew)
        f_up, f_dn, f_sp = intersect_paths(dmat, tau)
        if fault_mode == "none":
            if f_up or f_dn or f_sp:
                fa += 1
            else:
                exact += 1
        elif fault_mode == "uplink":
            if f_up == [(0, 0)] and not f_dn and not f_sp:
                exact += 1
            if (0, 0) in f_up:
                hit += 1
            if any(x != (0, 0) for x in f_up) or f_dn or f_sp:
                fa += 1
        elif fault_mode == "downlink":
            if f_dn == [(0, 1)] and not f_up and not f_sp:
                exact += 1
            if (0, 1) in f_dn:
                hit += 1
            if any(x != (0, 1) for x in f_dn) or f_up or f_sp:
                fa += 1
        elif fault_mode == "spine":
            if f_sp == [0] and not f_up and not f_dn:
                exact += 1
            if 0 in f_sp:
                hit += 1
            if any(x != 0 for x in f_sp) or f_up or f_dn:
                fa += 1
    return exact / n_trials, hit / n_trials, fa / n_trials, tau


def eval_007_algorithm1(
    L=8, S=8, flows_per_leaf=224, pkts_per_flow=2500,
    fault_mode="uplink", delta_p=1e-3, sprayed=True,
    mult_shift=1.0, weight_skew=0.0, n_trials=200, seed=7201
):
    """Exact 007 Algorithm 1 (Arzani et al., NSDI '18, Sec. 5.1):
    - Binary per-flow voting: each flow with >=1 retransmission casts 1/h = 0.5 vote per link.
    - Scale-invariant relative threshold: while v(l_max) >= theta_rel * sum_l v(l),
      flag l_max and subtract expected co-traversed votes from peer links sharing paths
      with l_max (Algorithm 1 lines 6-14).
    - theta_rel is calibrated on 200 healthy commissioning runs to <= 4% FAR (avoiding the
      4160-link constant 0.01 which exceeds 1/128 = 0.0078 by barely 28% on a 128-link Clos).
    """
    rng = np.random.default_rng(seed)

    def cast_votes(r_local, fmode, dp, msh, skew):
        bg_up = 10.0 ** r_local.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** r_local.uniform(-6, -4, size=(S, L))
        p_up = bg_up * msh
        p_dn = bg_dn * msh
        if fmode == "uplink":
            p_up[0, 0] += dp
        elif fmode == "downlink":
            p_dn[0, 1] += dp
        elif fmode == "spine":
            p_up[:, 0] += dp
            p_dn[0, :] += dp

        w_sp = np.full(S, 1.0 / S)
        if skew > 0.0:
            w_sp[2] *= (1.0 - skew)
            w_sp /= w_sp.sum()

        votes_up = np.zeros((L, S))
        votes_dn = np.zeros((S, L))
        for u in range(L):
            dsts = (u + 1 + (np.arange(flows_per_leaf) % (L - 1))) % L
            if not sprayed:
                spines = r_local.choice(S, size=flows_per_leaf, p=w_sp)
                p_f = np.clip(p_up[u, spines] + p_dn[spines, dsts], 0.0, 1.0)
                rtx = r_local.binomial(pkts_per_flow, p_f)
                bad = rtx > 0
                for s_i, d_i in zip(spines[bad], dsts[bad]):
                    votes_up[u, s_i] += 0.5
                    votes_dn[s_i, d_i] += 0.5
            else:
                # Per-packet spraying: each flow spreads pkts across all S spines according to w_sp
                p_f = np.clip(((p_up[u, :][None, :] + p_dn[:, dsts].T) * w_sp[None, :]).sum(axis=1), 0.0, 1.0)
                rtx = r_local.binomial(pkts_per_flow, p_f)
                bad = rtx > 0
                n_bad = float(bad.sum())
                if n_bad > 0:
                    # Traceroute / path-set spans all S spines equally
                    votes_up[u, :] += n_bad / (2.0 * S)
                    for d_i in dsts[bad]:
                        votes_dn[:, d_i] += 1.0 / (2.0 * S)
        return votes_up, votes_dn

    def run_alg1(vu, vd, theta_rel):
        vu = vu.copy()
        vd = vd.copy()
        total_v = float(vu.sum() + vd.sum())
        if total_v <= 0.0:
            return [], []
        thr = theta_rel * total_v
        f_up, f_dn = [], []
        for _ in range(16):
            max_u = vu.max() if vu.size else -1.0
            max_d = vd.max() if vd.size else -1.0
            best = max(max_u, max_d)
            if best < thr or best <= 0.0:
                break
            if max_u >= max_d:
                u, s = np.unravel_index(np.argmax(vu), vu.shape)
                u, s = int(u), int(s)
                v_best = float(vu[u, s])
                f_up.append((u, s))
                vu[u, s] = -1.0
                # Algorithm 1 lines 9-13: adjust peer downlinks sharing paths with uplink (u, s)
                for d in range(L):
                    if d != u and vd[s, d] > 0:
                        vd[s, d] = max(0.0, vd[s, d] - v_best / (L - 1))
            else:
                s, d = np.unravel_index(np.argmax(vd), vd.shape)
                s, d = int(s), int(d)
                v_best = float(vd[s, d])
                f_dn.append((s, d))
                vd[s, d] = -1.0
                for u in range(L):
                    if u != d and vu[u, s] > 0:
                        vu[u, s] = max(0.0, vu[u, s] - v_best / (L - 1))
        return f_up, f_dn

    # Calibrate scale-invariant theta_rel on 200 healthy runs to <= 4% FAR
    cal_rng = np.random.default_rng(seed + 777)
    null_ratios = []
    for _ in range(200):
        vu, vd = cast_votes(cal_rng, "none", 0.0, 1.0, 0.0)
        tot = float(vu.sum() + vd.sum())
        null_ratios.append((max(vu.max(), vd.max()) / tot) if tot > 0 else 0.0)
    theta_rel = float(np.quantile(null_ratios, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        vu, vd = cast_votes(rng, fault_mode, delta_p, mult_shift, weight_skew)
        f_up, f_dn = run_alg1(vu, vd, theta_rel)
        if fault_mode == "none":
            if f_up or f_dn:
                fa += 1
            else:
                exact += 1
        elif fault_mode == "uplink":
            if f_up == [(0, 0)] and not f_dn:
                exact += 1
            if (0, 0) in f_up:
                hit += 1
            if any(x != (0, 0) for x in f_up) or f_dn:
                fa += 1
        elif fault_mode == "downlink":
            if f_dn == [(0, 1)] and not f_up:
                exact += 1
            if (0, 1) in f_dn:
                hit += 1
            if any(x != (0, 1) for x in f_dn) or f_up:
                fa += 1
        elif fault_mode == "spine":
            sp_hits = sum(1 for u in range(L) if (u, 0) in f_up) + sum(1 for d in range(L) if (0, d) in f_dn)
            other_fa = any(s != 0 for (_, s) in f_up) or any(s != 0 for (s, _) in f_dn)
            if sp_hits >= L and not other_fa:
                exact += 1
            if sp_hits >= L:
                hit += 1
            if other_fa:
                fa += 1
    return exact / n_trials, hit / n_trials, fa / n_trials, theta_rel


def eval_netbouncer_faithful(
    L=8, S=8, H_probe=4, probes_per_link=100_000,
    fault_mode="uplink", delta_p=1e-3, mean_burst=4.0,
    mult_shift=1.0, weight_skew=0.0, n_trials=200, seed=7301
):
    """Faithful NetBouncer (Tan et al., NSDI '19, Sec. 3.2, 4.4, 5.2-5.3):
    - Bidirectional IP-in-IP packet bouncing from H_probe hosts per leaf u to each spine s
      and back to the same host (path: h -> u -> s -> u -> h).
    - Size-independent (flat) silent loss rate (NO 65x optical BER strawman!).
    - Step 1 (DETECTBADDEVICES, Fig. 3): flag spine s if ALL L leaves see path loss on s
      exceeding the healthy-path threshold (adapted to noisy background).
    - Step 2 (DETECTBADLINKS, Fig. 5): regularized non-convex Coordinate Descent
      min sum_j (y_j - prod_{i in path_j} x_i)^2 + lam * sum_i x_i(1 - x_i)
      separating host-ToR links x_h[u, h] from undirected ToR-spine links x_ls[u, s].
    - Because IP-in-IP bouncing evaluates links bidirectionally (Sec. 3.2(2)), NetBouncer
      identifies the undirected link {u, s} rather than distinguishing uplink vs. downlink;
      we credit undirected-link accuracy generously!
    """
    rng = np.random.default_rng(seed)
    probes_per_path = max(1, probes_per_link // H_probe)
    lam = 0.002  # mild regularization matching sub-percent scale

    def draw_bounce_paths(r_local, fmode, dp, msh):
        bg_up = 10.0 ** r_local.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** r_local.uniform(-6, -4, size=(S, L))
        bg_host = 10.0 ** r_local.uniform(-6, -5, size=(L, H_probe))
        p_up = bg_up * msh
        p_dn = bg_dn * msh
        p_host = bg_host.copy()
        if fmode == "uplink":
            p_up[0, 0] += dp
        elif fmode == "downlink":
            p_dn[0, 1] += dp
        elif fmode == "spine":
            p_up[:, 0] += dp
            p_dn[0, :] += dp

        # Bidirectional path drop rate: host TX+RX + uplink (u->s) + downlink (s->u)
        p_bidir = np.clip(2.0 * p_host[:, :, None] + (p_up + p_dn.T)[:, None, :], 0.0, 1.0)
        drops = canon.draw_burst_losses_vec(r_local, np.full((L, H_probe, S), probes_per_path), p_bidir, mean_burst)
        y = 1.0 - drops / float(probes_per_path)  # shape (L, H_probe, S)
        return y

    def solve_cd(y):
        # Model: y[u, h, s] ≈ x_h[u, h] * x_ls[u, s]
        # Closed-form Coordinate Descent step for quadratic objective:
        #   min_x sum_k (y_k - a_k * x)^2 + lam * x * (1 - x)
        #   d/dx = 2 * sum_k (a_k^2 * x - a_k * y_k) + lam * (1 - 2x) = 0
        #   x = (2 * sum a_k y_k - lam) / (2 * sum a_k^2 - 2 * lam)  (projected to [0, 1])
        x_h = np.clip(y.mean(axis=2), 0.0, 1.0)       # (L, H_probe)
        x_ls = np.clip(y.mean(axis=1), 0.0, 1.0)      # (L, S)
        for _ in range(15):
            # Update x_ls[u, s] given x_h[u, :]
            num_ls = 2.0 * np.einsum("uh,uhs->us", x_h, y) - lam
            den_ls = 2.0 * np.sum(x_h ** 2, axis=1, keepdims=True) - 2.0 * lam
            x_ls_new = np.clip(np.where(den_ls > 1e-12, num_ls / np.where(den_ls > 1e-12, den_ls, 1.0), 1.0), 0.0, 1.0)
            # Update x_h[u, h] given x_ls[u, :]
            num_h = 2.0 * np.einsum("us,uhs->uh", x_ls_new, y) - lam
            den_h = 2.0 * np.sum(x_ls_new ** 2, axis=1, keepdims=True) - 2.0 * lam
            x_h_new = np.clip(np.where(den_h > 1e-12, num_h / np.where(den_h > 1e-12, den_h, 1.0), 1.0), 0.0, 1.0)
            if max(np.max(np.abs(x_ls_new - x_ls)), np.max(np.abs(x_h_new - x_h))) < 1e-7:
                x_ls, x_h = x_ls_new, x_h_new
                break
            x_ls, x_h = x_ls_new, x_h_new
        return x_ls, x_h

    # Calibrate static bad-link loss threshold tau_link = (1 - x_good) on 250 healthy runs (<= 4% FAR)
    cal_rng = np.random.default_rng(seed + 888)
    null_max_loss = []
    for _ in range(250):
        y = draw_bounce_paths(cal_rng, "none", 0.0, 1.0)
        x_ls, _ = solve_cd(y)
        null_max_loss.append(float((1.0 - x_ls).max()))
    tau_loss = float(np.quantile(null_max_loss, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        y = draw_bounce_paths(rng, fault_mode, delta_p, mult_shift)
        # Step 1: DETECTBADDEVICES (Sec. 4.4, Fig. 3): spine s faulty if ALL L leaves' avg path loss > tau_loss
        leaf_spine_loss = 1.0 - y.mean(axis=1)  # (L, S)
        f_sp = [s for s in range(S) if np.all(leaf_spine_loss[:, s] > tau_loss)]
        # Step 2: Eliminate bad devices & run CD link inference on remaining spines
        x_ls, _ = solve_cd(y)
        f_links = [(int(u), int(s)) for u in range(L) for s in range(S)
                   if (s not in f_sp) and ((1.0 - x_ls[u, s]) > tau_loss)]

        if fault_mode == "none":
            if f_sp or f_links:
                fa += 1
            else:
                exact += 1
        elif fault_mode == "uplink":
            # Target undirected link {leaf 0, spine 0}
            if f_links == [(0, 0)] and not f_sp:
                exact += 1
            if (0, 0) in f_links:
                hit += 1
            if any(x != (0, 0) for x in f_links) or f_sp:
                fa += 1
        elif fault_mode == "downlink":
            # Target undirected link {leaf 1, spine 0} (bidirectional bounce cannot separate direction)
            if f_links == [(1, 0)] and not f_sp:
                exact += 1
            if (1, 0) in f_links:
                hit += 1
            if any(x != (1, 0) for x in f_links) or f_sp:
                fa += 1
        elif fault_mode == "spine":
            if f_sp == [0] and not f_links:
                exact += 1
            if 0 in f_sp:
                hit += 1
            if any(x != 0 for x in f_sp) or f_links:
                fa += 1
    return exact / n_trials, hit / n_trials, fa / n_trials, tau_loss


if __name__ == "__main__":
    print("=== GATE 2D-CANONICAL (FAITHFUL ANTI-STRAWMAN): TRIGGER-THEN-MASK vs. PUBLISHED PARADIGMS ===", flush=True)

    print("\n--- Sanity Verification: Exact 007 Algorithm 1 (NSDI '18) under Static ECMP vs. Packet Spraying (Uplink 0.1%) ---", flush=True)
    e_ex, e_hit, e_fa, th_ecmp = eval_007_algorithm1(fault_mode="uplink", delta_p=1e-3, sprayed=False)
    s_ex, s_hit, s_fa, th_spr = eval_007_algorithm1(fault_mode="uplink", delta_p=1e-3, sprayed=True)
    print(f"  007 Alg 1 (binary vote + rel thr {th_ecmp:.4f}) | Static ECMP: Exact={100*e_ex:5.1f}% Hit={100*e_hit:5.1f}% | Packet Spray: Exact={100*s_ex:5.1f}% Hit={100*s_hit:5.1f}%", flush=True)

    print("\n--- Head-to-Head Matrix (8x8 400G Clos, 128 Links, Mean-4 Silent Bursts, 1-100 ppm Bg) ---", flush=True)
    rows = [
        ("1. Uplink 0.5% (directed)",           "uplink",   5e-3, 1.0, 0.00),
        ("2. Uplink 0.1% (directed)",           "uplink",   1e-3, 1.0, 0.00),
        ("3. Uplink 0.03% (ultra-weak)",        "uplink",   3e-4, 1.0, 0.00),
        ("4. Downlink 0.1% (directed)",         "downlink", 1e-3, 1.0, 0.00),
        ("5. Internal Spine 0 (ifOut=ifIn)",    "spine",    1e-3, 1.0, 0.00),
        ("6. Healthy control (FAR)",            "none",     0.0,  1.0, 0.00),
        ("7. Global 1.9x MULT shift (FAR)",     "none",     0.0,  1.9, 0.00),
        ("8. Unknown 5% DLB/REPS skew (FAR)",   "none",     0.0,  1.0, 0.05),
    ]
    hdr = (
        f"{'Scenario':<34} | {'Ours(20ms)':>10} | {'Ours(100ms)':>11} | "
        f"{'SpraySense':>10} | {'007(Alg1)':>9} | {'NetBnc(1k)':>10} | {'NetBnc(100k)':>12}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for label, fmode, dp, msh, skew in rows:
        is_null = (fmode == "none")
        kw = dict(fault_mode=fmode, delta_p=dp, mult_shift=msh, weight_skew=skew, n_trials=100)
        _, ex20, _, fa20 = canon.simulate_canonical(
            epoch_ms=20.0, settle_ms=5.0, n_cycles_mon=10, n_cycles_comm=24, seed=8101, **kw
        )
        _, ex100, _, fa100 = canon.simulate_canonical(
            epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=5.0, n_cycles_mon=10, n_cycles_comm=20, seed=8102, **kw
        )
        ss_ex, _, ss_fa, ss_tau = eval_spraysense_faithful(
            fault_mode=fmode, delta_p=dp, mult_shift=msh, unknown_weight_skew=skew
        )
        z_ex, _, z_fa, _ = eval_007_algorithm1(
            fault_mode=fmode, delta_p=dp, mult_shift=msh, weight_skew=skew, sprayed=True
        )
        nb1_ex, _, nb1_fa, _ = eval_netbouncer_faithful(
            probes_per_link=1_000, fault_mode=fmode, delta_p=dp, mult_shift=msh, weight_skew=skew
        )
        nb100_ex, _, nb100_fa, _ = eval_netbouncer_faithful(
            probes_per_link=100_000, fault_mode=fmode, delta_p=dp, mult_shift=msh, weight_skew=skew
        )
        if is_null:
            vals = [
                f"{100*fa20:5.1f}% FAR", f"{100*fa100:5.1f}% FAR", f"{100*ss_fa:5.1f}% FAR",
                f"{100*z_fa:5.1f}% FAR", f"{100*nb1_fa:5.1f}% FAR", f"{100*nb100_fa:5.1f}% FAR"
            ]
        else:
            vals = [
                f"{100*ex20:5.1f}%", f"{100*ex100:5.1f}%", f"{100*ss_ex:5.1f}%",
                f"{100*z_ex:5.1f}%", f"{100*nb1_ex:5.1f}%", f"{100*nb100_ex:5.1f}%"
            ]
        print(
            f"{label:<34} | {vals[0]:>10} | {vals[1]:>11} | {vals[2]:>10} | "
            f"{vals[3]:>9} | {vals[4]:>10} | {vals[5]:>12}",
            flush=True
        )
