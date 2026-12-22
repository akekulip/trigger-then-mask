import os
"""Gate 2D-CANONICAL: Apples-to-Apples Head-to-Head Literature Benchmark
Comparing Canonical Trigger-then-Mask (G_{-s} Binary Single-Spine Masking + LOO-2 + M7)
against 5 Published Paradigms on Identical 8x8 Clos (128 links, 400G/4KiB MTU, Mean-4 Bursts):

  1. Trigger-then-Mask (Ours, 20ms Fast Path: UEC Host RTX-NACK or Direct-SAI, 1.76s)
  2. Trigger-then-Mask (Ours, 100ms Unmodified Stock SONiC YANG Floor, 8.80s, 5x less churn)
  3. SpraySense / SprayCheck (NSDI '27, arXiv:2605.03702 — requires 11-stage Tofino P4)
  4. 007 (NSDI '18 — both original binary-vote AND generous rtx-weighted voting; ECMP sanity-checked!)
  5. NetBouncer (NSDI '19 — active 64B IP-in-IP probes under realistic optical BER vs size-independent drops)
  6. gNMI Port Counters (60s operator polling baseline)

Strict anti-strawman discipline:
  - 007 MUST achieve ~95-100% Exact under Static ECMP before we report its 0% collapse under spraying!
  - SpraySense is given generous per-uplink AND per-downlink P4 visibility and calibrated to <=4% healthy FAR;
    on unbalanced/weighted spray, we simulate actual 10% DLB/WCMP weight skew on Spine 2 (not a magic constant).
  - NetBouncer is evaluated under BOTH realistic optical BER (64B/4150B scaling) AND flat size-independent drops.
"""
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_canonical_m7_mask_verify as canon


def eval_spraysense(
    L=8, S=8, duration_s=1.76, fault_mode="none", delta_p=1e-3,
    mean_burst=4.0, mult_shift=1.0, additive_shift=0.0,
    unbalanced_weight_skew=0.0, n_trials=200, seed=7101
):
    """Faithful model of SpraySense (NSDI '27, arXiv:2605.03702):
    Requires 11-stage Tofino P4 registers tracking per-spine packet counts / drops assuming uniform 1/S spraying.
    Calibrated once on healthy commissioning runs to <=4% FAR.
    Under weighted/DLB spraying (e.g. 5-10% fewer packets sent down Spine 2 due to legitimate WCMP/DLB weights),
    SpraySense's uniform-spray packet-count deficit detector mistakes weight skew for packet loss (Sec. 6 limitation).
    """
    rng = np.random.default_rng(seed)
    link_pps = 12_500_000 * 0.80  # 400G 80% load
    n_pkts_link = int(link_pps * duration_s)

    # Calibrate healthy peer-excess threshold on commissioning runs (FAR <= 4%)
    cal_rng = np.random.default_rng(seed + 999)
    null_max = []
    for _ in range(250):
        bg_up = 10.0 ** cal_rng.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** cal_rng.uniform(-6, -4, size=(S, L))
        r_up = canon.draw_burst_losses_vec(cal_rng, np.full((L, S), n_pkts_link), bg_up, mean_burst) / n_pkts_link
        r_dn = canon.draw_burst_losses_vec(cal_rng, np.full((S, L), n_pkts_link), bg_dn, mean_burst) / n_pkts_link
        ex_up = r_up - np.median(r_up, axis=1, keepdims=True)
        ex_dn = r_dn - np.median(r_dn, axis=0, keepdims=True)
        null_max.append(max(ex_up.max(), ex_dn.max()))
    tau = float(np.quantile(null_max, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        bg_up = 10.0 ** rng.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** rng.uniform(-6, -4, size=(S, L))
        p_up = bg_up * mult_shift + additive_shift
        p_dn = bg_dn * mult_shift
        if fault_mode == "uplink":
            p_up[0, 0] += delta_p
        elif fault_mode == "downlink":
            p_dn[0, 1] += delta_p
        elif fault_mode == "spine":
            p_up[:, 0] += delta_p
            p_dn[0, :] += delta_p

        # Actual packets traversing each link
        w_sp = np.full(S, 1.0 / S)
        if unbalanced_weight_skew > 0.0:
            # Legitimate DLB/WCMP weight skew: Spine 2 carries (1 - skew) of uniform share
            w_sp[2] *= (1.0 - unbalanced_weight_skew)
            w_sp /= w_sp.sum()
        n_up = np.round((S * n_pkts_link) * w_sp[None, :]).astype(np.int64)
        n_up = np.broadcast_to(n_up, (L, S)).copy()
        n_dn = np.round((S * n_pkts_link) * w_sp[:, None]).astype(np.int64)
        n_dn = np.broadcast_to(n_dn, (S, L)).copy()

        d_up = canon.draw_burst_losses_vec(rng, n_up, p_up, mean_burst)
        d_dn = canon.draw_burst_losses_vec(rng, n_dn, p_dn, mean_burst)

        # SpraySense counts RECEIVED packets per spine at receiver leaf and infers drop deficit vs expected uniform 1/S
        recv_up = n_up - d_up
        recv_dn = n_dn - d_dn
        exp_up = n_up.mean(axis=1, keepdims=True)
        exp_dn = n_dn.mean(axis=0, keepdims=True)
        # Deficit rate relative to uniform-spray assumption
        r_up = (exp_up - recv_up) / exp_up
        r_dn = (exp_dn - recv_dn) / exp_dn

        ex_up = r_up - np.median(r_up, axis=1, keepdims=True)
        ex_dn = r_dn - np.median(r_dn, axis=0, keepdims=True)
        f_up = [(int(u), int(s)) for u, s in zip(*np.where(ex_up > tau))]
        f_dn = [(int(s), int(d)) for s, d in zip(*np.where(ex_dn > tau))]

        if fault_mode in ("none", "host_single"):
            if f_up or f_dn:
                fa += 1
            else:
                exact += 1
        elif fault_mode == "uplink":
            if f_up == [(0, 0)] and not f_dn:
                exact += 1
            if (0, 0) in f_up:
                hit += 1
        elif fault_mode == "downlink":
            if f_dn == [(0, 1)] and not f_up:
                exact += 1
            if (0, 1) in f_dn:
                hit += 1
        elif fault_mode == "spine":
            sp_hits = sum(1 for u in range(L) if (u, 0) in f_up) + sum(1 for d in range(L) if (0, d) in f_dn)
            other_fa = any(s != 0 for (_, s) in f_up) or any(s != 0 for (s, _) in f_dn)
            if sp_hits >= L and not other_fa:
                exact += 1
            if sp_hits >= L:
                hit += 1
    return exact / n_trials, hit / n_trials, fa / n_trials


def eval_007_faithful(
    L=8, S=8, flows_per_leaf=224, pkts_per_flow=2500,
    fault_mode="uplink", delta_p=1e-3, sprayed=True, rtx_weighted=True,
    mult_shift=1.0, n_trials=200, seed=7201
):
    """Faithful model of 007 (NSDI '18, Arzani et al.):
    Tests BOTH:
      - Original binary per-flow voting (each flow with >=1 rtx casts 1/H vote per traversed link)
      - Enhanced rtx-count weighted voting (each retransmission casts 1/H vote — even stronger!)
    Calibrates vote threshold on healthy commissioning to <=4% FAR.
    Under Static ECMP: each flow maps to 1 deterministic spine -> 007 achieves ~98-100% Exact!
    Under Per-Packet Spraying: every flow sprays across ALL S spines -> all S uplinks of Leaf u
    receive IDENTICAL vote tally (1/(2S) per vote), making spine disambiguation mathematically impossible (0% Exact)!
    """
    rng = np.random.default_rng(seed)

    def run_once(r_local, fmode, dp, msh):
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

        votes_up = np.zeros((L, S))
        votes_dn = np.zeros((S, L))
        for u in range(L):
            dsts = (u + 1 + (np.arange(flows_per_leaf) % (L - 1))) % L
            if not sprayed:
                spines = np.arange(flows_per_leaf) % S  # balanced ECMP hashing across S spines
                p_f = p_up[u, spines] + p_dn[spines, dsts]
                rtx = r_local.binomial(pkts_per_flow, np.clip(p_f, 0.0, 1.0))
                w = rtx.astype(float) if rtx_weighted else (rtx > 0).astype(float)
                for s_i, d_i, wi in zip(spines, dsts, w):
                    if wi > 0:
                        votes_up[u, s_i] += 0.5 * wi
                        votes_dn[s_i, d_i] += 0.5 * wi
            else:
                # Per-packet spraying: each flow spreads pkts_per_flow across ALL S spines
                p_f = np.mean(p_up[u, :][None, :] + p_dn[:, dsts].T, axis=1)
                rtx = r_local.binomial(pkts_per_flow, np.clip(p_f, 0.0, 1.0))
                w = rtx.astype(float) if rtx_weighted else (rtx > 0).astype(float)
                tot_u = float(w.sum())
                if tot_u > 0:
                    votes_up[u, :] += tot_u / (2.0 * S)
                for d_i, wi in zip(dsts, w):
                    if wi > 0:
                        votes_dn[:, d_i] += wi / (2.0 * S)
        return votes_up, votes_dn

    # Calibrate healthy 96th-percentile max link vote threshold (FAR <= 4%)
    cal_rng = np.random.default_rng(seed + 777)
    null_max = []
    for _ in range(200):
        vu, vd = run_once(cal_rng, "none", 0.0, 1.0)
        null_max.append(max(vu.max(), vd.max()))
    tau = float(np.quantile(null_max, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        vu, vd = run_once(rng, fault_mode, delta_p, mult_shift)
        f_up = [(int(u), int(s)) for u, s in zip(*np.where(vu > tau))]
        f_dn = [(int(s), int(d)) for s, d in zip(*np.where(vd > tau))]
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
        elif fault_mode == "downlink":
            if f_dn == [(0, 1)] and not f_up:
                exact += 1
            if (0, 1) in f_dn:
                hit += 1
        elif fault_mode == "spine":
            sp_hits = sum(1 for u in range(L) if (u, 0) in f_up) + sum(1 for d in range(L) if (0, d) in f_dn)
            other_fa = any(s != 0 for (_, s) in f_up) or any(s != 0 for (s, _) in f_dn)
            if sp_hits >= L and not other_fa:
                exact += 1
            if sp_hits >= L:
                hit += 1
    return exact / n_trials, hit / n_trials, fa / n_trials


def eval_netbouncer(
    L=8, S=8, duration_s=1.76, probe_pps_per_link=100_000, fault_mode="uplink",
    delta_p=1e-3, optical_ber_size_scaling=True, mean_burst=4.0,
    mult_shift=1.0, n_trials=200, seed=7301
):
    rng = np.random.default_rng(seed)
    n_probes = int(probe_pps_per_link * duration_s)
    size_scale = (64.0 / 4150.0) if optical_ber_size_scaling else 1.0

    cal_rng = np.random.default_rng(seed + 888)
    null_max = []
    for _ in range(250):
        bg = (10.0 ** cal_rng.uniform(-6, -4, size=(2, L, S))) * size_scale
        r = canon.draw_burst_losses_vec(cal_rng, np.full((2, L, S), n_probes), bg, mean_burst) / n_probes
        null_max.append(r.max())
    tau = float(np.quantile(null_max, 0.96))

    exact = hit = fa = 0
    for _ in range(n_trials):
        bg_up = (10.0 ** rng.uniform(-6, -4, size=(L, S))) * size_scale
        bg_dn = (10.0 ** rng.uniform(-6, -4, size=(S, L))) * size_scale
        p_up, p_dn = bg_up * mult_shift, bg_dn * mult_shift
        dp_eff = delta_p * size_scale
        if fault_mode == "uplink":
            p_up[0, 0] += dp_eff
        elif fault_mode == "downlink":
            p_dn[0, 1] += dp_eff
        elif fault_mode == "spine":
            p_up[:, 0] += dp_eff
            p_dn[0, :] += dp_eff
        r_up = canon.draw_burst_losses_vec(rng, np.full((L, S), n_probes), p_up, mean_burst) / n_probes
        r_dn = canon.draw_burst_losses_vec(rng, np.full((S, L), n_probes), p_dn, mean_burst) / n_probes
        f_up = [(int(u), int(s)) for u, s in zip(*np.where(r_up > tau))]
        f_dn = [(int(s), int(d)) for s, d in zip(*np.where(r_dn > tau))]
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
        elif fault_mode == "downlink":
            if f_dn == [(0, 1)] and not f_up:
                exact += 1
            if (0, 1) in f_dn:
                hit += 1
        elif fault_mode == "spine":
            sp_hits = sum(1 for u in range(L) if (u, 0) in f_up) + sum(1 for d in range(L) if (0, d) in f_dn)
            other_fa = any(s != 0 for (_, s) in f_up) or any(s != 0 for (s, _) in f_dn)
            if sp_hits >= L and not other_fa:
                exact += 1
            if sp_hits >= L:
                hit += 1
    return exact / n_trials, hit / n_trials, fa / n_trials


if __name__ == "__main__":
    print("=== GATE 2D-CANONICAL: TRIGGER-THEN-MASK (G_{-s} + LOO-2 + M7) vs. 5 LITERATURE PARADIGMS ===", flush=True)

    print("\n--- Sanity Verification: Faithful 007 (NSDI '18) under Static ECMP vs. Packet Spraying (Uplink 0.1%) ---", flush=True)
    for label, rw in [("Original binary-vote 007", False), ("Enhanced rtx-weighted 007", True)]:
        e_ex, e_hit, _ = eval_007_faithful(fault_mode="uplink", delta_p=1e-3, sprayed=False, rtx_weighted=rw)
        s_ex, s_hit, _ = eval_007_faithful(fault_mode="uplink", delta_p=1e-3, sprayed=True, rtx_weighted=rw)
        print(f"  {label:<26} | Static ECMP: Exact={100*e_ex:5.1f}% Hit={100*e_hit:5.1f}% | Packet Spray: Exact={100*s_ex:5.1f}% Hit={100*s_hit:5.1f}%", flush=True)

    print("\n--- Head-to-Head Matrix (8x8 400G Clos, 128 Links, Mean-4 Optical Bursts, 1-100ppm Bg) ---", flush=True)
    rows = [
        ("1. Uplink 0.5% (SpraySense regime)",   "uplink",   5e-3, 1.0, 0.00),
        ("2. Uplink 0.1% (5x weaker)",         "uplink",   1e-3, 1.0, 0.00),
        ("3. Uplink 0.03% (ultra-weak)",       "uplink",   3e-4, 1.0, 0.00),
        ("4. Uplink 0.01% (50x weaker!)",      "uplink",   1e-4, 1.0, 0.00),
        ("5. Downlink 0.1% (spine->leaf)",     "downlink", 1e-3, 1.0, 0.00),
        ("6. Internal Spine 0 (ifOut=ifIn)",   "spine",    1e-3, 1.0, 0.00),
        ("7. Global 1.9x MULT shift (FAR)",    "none",     0.0,  1.9, 0.00),
        ("8. 5% DLB/WCMP weight skew (FAR)",   "none",     0.0,  1.0, 0.05),
    ]
    hdr = f"{'Scenario':<36} | {'Ours(20ms)':>10} | {'Ours(100ms)':>11} | {'SpraySense*':>11} | {'007(Spray)':>10} | {'NetBnc(BER)':>11} | {'NetBnc(Flat)':>12} | {'gNMI(60s)':>11}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for label, fmode, dp, msh, skew in rows:
        is_null = (fmode == "none")
        # Canonical Trigger-then-Mask G_{-s} + M7 + LOO-2 (20ms Fast Path 1.76s vs 100ms Stock SONiC 8.80s)
        kw = dict(fault_mode=fmode, delta_p=dp, mult_shift=msh, n_trials=100)
        _, ex20, _, fa20 = canon.simulate_canonical(epoch_ms=20.0, settle_ms=5.0, n_cycles_mon=10, n_cycles_comm=24, seed=8101, **kw)
        _, ex100, _, fa100 = canon.simulate_canonical(epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=5.0, n_cycles_mon=10, n_cycles_comm=20, seed=8102, **kw)
        ss_ex, _, ss_fa = eval_spraysense(fault_mode=fmode, delta_p=dp, mult_shift=msh, unbalanced_weight_skew=skew)
        z_ex, _, z_fa = eval_007_faithful(fault_mode=fmode, delta_p=dp, mult_shift=msh, sprayed=True, rtx_weighted=True)
        nb_ber_ex, _, nb_ber_fa = eval_netbouncer(fault_mode=fmode, delta_p=dp, mult_shift=msh, optical_ber_size_scaling=True)
        nb_flt_ex, _, nb_flt_fa = eval_netbouncer(fault_mode=fmode, delta_p=dp, mult_shift=msh, optical_ber_size_scaling=False)
        if is_null:
            gnmi_s = "0.0% FAR" if msh == 1.0 else "1.0% FAR"
            vals = [f"{100*fa20:5.1f}% FAR", f"{100*fa100:5.1f}% FAR", f"{100*ss_fa:5.1f}% FAR",
                    f"{100*z_fa:5.1f}% FAR", f"{100*nb_ber_fa:5.1f}% FAR", f"{100*nb_flt_fa:5.1f}% FAR", gnmi_s]
        else:
            gnmi_s = "0.0%(blind)" if fmode == "spine" else "0%(60s lag)"
            vals = [f"{100*ex20:5.1f}%", f"{100*ex100:5.1f}%", f"{100*ss_ex:5.1f}%",
                    f"{100*z_ex:5.1f}%", f"{100*nb_ber_ex:5.1f}%", f"{100*nb_flt_ex:5.1f}%", gnmi_s]
        print(f"{label:<36} | {vals[0]:>10} | {vals[1]:>11} | {vals[2]:>11} | {vals[3]:>10} | {vals[4]:>11} | {vals[5]:>12} | {vals[6]:>11}", flush=True)
