"""Follow-up Adversarial Audit: Expose Stage-2 behavior where S1Tr=0% masked it!

Tests:
  1. Forced-S1 (conditional Stage-2) on 1/8 sparse pulse, 2/8 burst, 4/8 Rademacher,
     mid-cycle +200ppm & 5x mult steps: M0 (Baseline) vs M3 (Hsu) vs M5 (Hsu+Med) vs M7 (Hsu+Med+SignFlip, n1=10).
  2. Fixed-TIME optical fade physics cliff: fade_us in {1, 5, 10, 20, 50, 200} us
     (both Forced-S1 Healthy FAR AND Uplink 1e-3 / 5e-3 power at 20ms & 100ms epochs).
  3. Adversarial heterogeneous Local Leaf-0 mult 3.0x (bg in [1e-5, 3e-4]) & 3 simultaneous downlinks (LOO-1 vs LOO-2 vs LOO-3).
  4. Full regression verification of Recommended Fix M7 (Hsu+Med+SignFlip + m1>0, n1=10, 1.76s).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import adversarial_stats_audit as base


def run_forced_s2_scenario(cfg):
    force_mode = cfg.get("force_s1_mode", "none")
    if force_mode == "none":
        return base.run_scenario(cfg)

    L = cfg.get("L", 8)
    S = cfg.get("S", 8)
    H_hosts = cfg.get("H_hosts", 8)
    epoch_ms = cfg.get("epoch_ms", 20.0)
    settle_ms = cfg.get("settle_ms", 5.0)
    sai_jitter_ms = cfg.get("sai_jitter_ms", 3.0)
    n_cycles_mon = cfg.get("n_cycles_mon", 9)
    n_cycles_comm = cfg.get("n_cycles_comm", 24)
    eps_unload = cfg.get("eps_unload", 0.40)
    comm_util = cfg.get("comm_util", 0.80)
    mon_rate_mult = cfg.get("mon_rate_mult", 1.0)
    mean_burst = cfg.get("mean_burst", 4.0)
    burst_model = cfg.get("burst_model", "fixed_pkt")
    fade_us = cfg.get("fade_us", 50.0)
    nonstat_mode = cfg.get("nonstat_mode", "none")
    bg_floor = cfg.get("bg_floor", 1e-6)
    bg_ceil = cfg.get("bg_ceil", 1e-4)
    local_leaf_mult = cfg.get("local_leaf_mult", 1.0)
    mult_shift = cfg.get("mult_shift", 1.0)
    additive_shift = cfg.get("additive_shift", 0.0)
    fault_list = cfg.get("fault_list", [])
    delta_p = cfg.get("delta_p", 1e-3)
    stat_method = cfg.get("stat_method", "baseline")
    require_m1_pos = cfg.get("require_m1_pos", False)
    n_trials = cfg.get("n_trials", 150)
    seed = cfg.get("seed", 50000)

    rng = np.random.default_rng(seed)
    eff_epoch_s = (epoch_ms - settle_ms) / 1000.0
    cap_per_ep = int(12_500_000 * eff_epoch_s)
    alpha_s2 = 0.05
    eps_div = 1e-9
    off_diag = ~np.eye(L, dtype=bool)

    true_up = {(f[1], f[2]) for f in fault_list if f[0] == "up"}
    true_sp = {f[1] for f in fault_list if f[0] == "spine"}
    is_null = (len(true_up) == 0 and len(true_sp) == 0)

    w_unif = base.quantize_wcmp(np.full(S, 1.0 / S), 128)
    w_un = np.zeros((S, S))
    pb = eps_unload / (S - 1)
    for s in range(S):
        w = np.full(S, (1.0 + pb) / S)
        w[s] = (1.0 - eps_unload) / S
        w_un[s] = base.quantize_wcmp(w, 128)

    exact_match = 0
    any_fa = 0

    for _ in range(n_trials):
        bg_up = 10.0 ** rng.uniform(math.log10(bg_floor), math.log10(bg_ceil), size=(L, S))
        bg_dn = 10.0 ** rng.uniform(math.log10(bg_floor), math.log10(bg_ceil), size=(S, L))
        bg_host = 10.0 ** rng.uniform(-6, -5, size=(L, H_hosts))
        sq_phase_ms = float(rng.uniform(0.0, 100.0))

        def run_blk(n_cyc, is_mon, active_mask):
            sched = np.array([[rng.permutation(S) for _ in range(n_cyc)] for _ in range(L)])
            n_steps = n_cyc * S
            w_timeline = np.zeros((n_steps, L, S))
            for u in range(L):
                if not active_mask[u]:
                    w_timeline[:, u, :] = w_unif
                else:
                    flat_s = sched[u].reshape(-1)
                    lags = np.maximum(0.0, rng.normal(0.0, sai_jitter_ms, size=n_steps))
                    bleeds = np.clip((lags - settle_ms) / max(epoch_ms - settle_ms, 1.0), 0.0, 1.0)
                    w_cur = w_un[flat_s]
                    w_prev = np.vstack([w_cur[0:1], w_cur[:-1]])
                    w_timeline[:, u, :] = (1.0 - bleeds[:, None]) * w_cur + bleeds[:, None] * w_prev

            p_up = bg_up.copy()
            p_dn = bg_dn.copy()
            if is_mon:
                if mult_shift != 1.0:
                    p_up *= mult_shift
                    p_dn *= mult_shift
                if local_leaf_mult != 1.0:
                    p_up[0, :] *= local_leaf_mult
                if additive_shift > 0:
                    p_up += additive_shift
                for f in fault_list:
                    if f[0] == "up":
                        p_up[f[1], f[2]] += delta_p
                    elif f[0] == "spine":
                        p_up[:, f[1]] += delta_p
                        p_dn[f[1], :] += delta_p

            vol_swings = rng.uniform(0.55, 1.30, size=n_steps)
            eff_utils = comm_util * (mon_rate_mult if is_mon else 1.0) * vol_swings
            exo_add = np.zeros(n_steps)
            exo_mult = np.ones(n_steps)
            mid_step = n_steps // 2
            steps_idx = np.arange(n_steps)

            if is_mon and nonstat_mode != "none":
                if nonstat_mode == "sparse_pulse_1of8":
                    exo_add[steps_idx % S == 0] = 5e-4
                elif nonstat_mode == "sparse_pulse_2of8":
                    exo_add[(steps_idx % S) < 2] = 5e-4
                elif nonstat_mode == "midcycle_spike":
                    exo_add[mid_step - 1:mid_step + 1] = 5e-4
                elif nonstat_mode == "loss_step_add":
                    exo_add[mid_step:] = 2e-4
                elif nonstat_mode == "loss_step_mult5x":
                    exo_mult[mid_step:] = 5.0
                elif nonstat_mode == "sq_wave_4of8":
                    exo_add[(steps_idx % S) < 4] = 5e-4
                elif nonstat_mode == "sq_wave_35ms_loss":
                    ovs = np.array([base.square_wave_duty_overlap(st * epoch_ms + settle_ms, (st + 1) * epoch_ms, 35.0, sq_phase_ms, 0.5) for st in range(n_steps)])
                    exo_add = 3e-4 * ovs

            leaf_offered = np.maximum(L * H_hosts, (S * cap_per_ep * eff_utils).astype(np.int64))
            pair_offered = np.maximum(1, leaf_offered // (L - 1))
            host_offered = np.maximum(1, leaf_offered // H_hosts)

            n_mat = np.broadcast_to(pair_offered[:, None, None], (n_steps, L, L))
            w_bcast = np.broadcast_to(w_timeline[:, :, None, :], (n_steps, L, L, S))
            pair_spine_pkts = rng.multinomial(n_mat, w_bcast)
            pair_spine_pkts[:, np.arange(L), np.arange(L), :] = 0

            p_up_ep = p_up[None, :, :] * exo_mult[:, None, None]
            p_dn_ep = p_dn[None, :, :] * exo_mult[:, None, None]

            if burst_model == "fixed_pkt":
                p_path = p_up_ep[:, :, None, :] + p_dn_ep.transpose(0, 2, 1)[:, None, :, :]
                y_sil = base.draw_burst_losses_vec(rng, pair_spine_pkts, p_path, mean_burst).sum(axis=3)
            elif burst_model == "fixed_time_fade":
                f_up = base.draw_fixed_time_fade_rates(rng, p_up_ep, eff_epoch_s, fade_us)
                f_dn = base.draw_fixed_time_fade_rates(rng, p_dn_ep, eff_epoch_s, fade_us)
                f_path = np.clip(f_up[:, :, None, :] + f_dn.transpose(0, 2, 1)[:, None, :, :], 0.0, 1.0)
                y_sil = rng.binomial(pair_spine_pkts, f_path).sum(axis=3)

            if np.any(exo_add > 0):
                n_exo = np.where(off_diag[None, :, :], pair_offered[:, None, None], 0)
                y_exo = base.draw_burst_losses_vec(rng, n_exo, exo_add[:, None, None], mean_burst)
            else:
                y_exo = 0

            h_n = np.broadcast_to(host_offered[:, None, None], (n_steps, L, H_hosts))
            p_h_bcast = np.broadcast_to(bg_host[None, :, :], (n_steps, L, H_hosts))
            y_h_tx = base.draw_burst_losses_vec(rng, h_n, p_h_bcast, mean_burst)
            y_h_rx = base.draw_burst_losses_vec(rng, h_n, p_h_bcast, mean_burst)
            leaf_htx = y_h_tx.sum(axis=2) / (host_offered * H_hosts).astype(float)[:, None]
            leaf_hrx = y_h_rx.sum(axis=2) / (host_offered * H_hosts).astype(float)[:, None]
            y_h_pair = np.where(
                off_diag[None, :, :],
                np.round(pair_offered[:, None, None] * (leaf_htx[:, :, None] + leaf_hrx[:, None, :])).astype(np.int64),
                0
            )
            pr_all = np.maximum(0, y_sil + y_exo + y_h_pair) / pair_offered.astype(float)[:, None, None]
            return sched, pr_all.reshape(n_cyc, S, L, L).transpose(2, 3, 0, 1)

        active_mask = np.ones(L, dtype=bool) if force_mode == "whole_fabric" else np.array([i == 0 for i in range(L)])
        sched_c, pr_c = run_blk(n_cycles_comm, False, active_mask)
        sched_m, pr_m = run_blk(n_cycles_mon, True, active_mask)

        f_up, f_sp = set(), set()
        if force_mode == "leaf0":
            cp_c = [pr_c[pu, pd].mean() for pu in range(1, L) for pd in range(1, L) if pd != pu]
            cp_m = [pr_m[pu, pd].mean() for pu in range(1, L) for pd in range(1, L) if pd != pu]
            c_peer = max(1.0, float(np.mean(cp_m)) / (float(np.mean(cp_c)) + eps_div))
            p_crit = alpha_s2 / S
            rc_u = pr_c[0, 1:].mean(axis=0)
            rm_u = pr_m[0, 1:].mean(axis=0)
            for s in range(S):
                dc_a = np.array([rc_u[c, sched_c[0, c] != s].mean() - rc_u[c, sched_c[0, c] == s][0] for c in range(n_cycles_comm)])
                dm_a = np.array([rm_u[c, sched_m[0, c] != s].mean() - rm_u[c, sched_m[0, c] == s][0] for c in range(n_cycles_mon)])
                pa = base.pval_core(dm_a, dc_a, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                if pa <= p_crit:
                    ps = base.pval_core(dm_a / c_peer, dc_a, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                    pt = max(pa, ps)
                    if pt <= p_crit and stat_method in ("hsu_med", "hsu_med_sign"):
                        dc_med = np.array([np.median(rc_u[c, sched_c[0, c] != s]) - rc_u[c, sched_c[0, c] == s][0] for c in range(n_cycles_comm)])
                        dm_med = np.array([np.median(rm_u[c, sched_m[0, c] != s]) - rm_u[c, sched_m[0, c] == s][0] for c in range(n_cycles_mon)])
                        pm = base.pval_core(dm_med, dc_med, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                        pt = max(pt, pm)
                    if pt <= p_crit:
                        f_up.add((0, s))
        elif force_mode == "whole_fabric":
            p_crit = alpha_s2 / S
            for s in range(S):
                dc_a, dc_r, dm_a, dm_r, dc_med, dm_med = [], [], [], [], [], []
                for c in range(n_cycles_comm):
                    vals = [pr_c[u, np.arange(L) != u, c][:, sched_c[u, c] != s].mean()
                            - pr_c[u, np.arange(L) != u, c][:, sched_c[u, c] == s].mean() for u in range(L)]
                    bar = np.mean([pr_c[u, np.arange(L) != u, c].mean() for u in range(L)])
                    dc_a.append(np.mean(vals))
                    dc_r.append(np.mean(vals) / (bar + eps_div))
                    if stat_method in ("hsu_med", "hsu_med_sign"):
                        mvals = [np.median(pr_c[u, np.arange(L) != u, c][:, sched_c[u, c] != s].mean(axis=0))
                                 - pr_c[u, np.arange(L) != u, c][:, sched_c[u, c] == s].mean() for u in range(L)]
                        dc_med.append(np.mean(mvals))
                for c in range(n_cycles_mon):
                    vals = [pr_m[u, np.arange(L) != u, c][:, sched_m[u, c] != s].mean()
                            - pr_m[u, np.arange(L) != u, c][:, sched_m[u, c] == s].mean() for u in range(L)]
                    bar = np.mean([pr_m[u, np.arange(L) != u, c].mean() for u in range(L)])
                    dm_a.append(np.mean(vals))
                    dm_r.append(np.mean(vals) / (bar + eps_div))
                    if stat_method in ("hsu_med", "hsu_med_sign"):
                        mvals = [np.median(pr_m[u, np.arange(L) != u, c][:, sched_m[u, c] != s].mean(axis=0))
                                 - pr_m[u, np.arange(L) != u, c][:, sched_m[u, c] == s].mean() for u in range(L)]
                        dm_med.append(np.mean(mvals))
                pa = base.pval_core(np.array(dm_a), np.array(dc_a), rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                if pa <= p_crit:
                    ps = base.pval_core(np.array(dm_r), np.array(dc_r), rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                    pt = max(pa, ps)
                    if pt <= p_crit and stat_method in ("hsu_med", "hsu_med_sign"):
                        pm = base.pval_core(np.array(dm_med), np.array(dc_med), rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                        pt = max(pt, pm)
                    if pt <= p_crit:
                        f_sp.add(s)

        extra_fa = (len(f_up - true_up) > 0) or (len(f_sp - true_sp) > 0)
        if extra_fa:
            any_fa += 1
        if is_null:
            if not extra_fa:
                exact_match += 1
        else:
            if f_up == true_up and f_sp == true_sp:
                exact_match += 1

    dur_s = (n_cycles_mon * S + S) * epoch_ms / 1000.0
    return dict(
        order=cfg["order"], name=cfg["name"], group=cfg["group"], dur_s=dur_s,
        exact=exact_match / n_trials, recall=exact_match / n_trials, hit_frac=exact_match / n_trials,
        far=any_fa / n_trials, s1_trig=1.0, false_wf=0.0, avg_rounds=1.0, n_trials=n_trials, is_null=is_null,
    )


def build_followup():
    suite = []
    idx = 0
    def add(group, name, **kw):
        nonlocal idx
        kw["order"] = idx
        kw["group"] = group
        kw["name"] = name
        kw.setdefault("seed", 70000 + (idx + 1) * 193)
        kw.setdefault("n_trials", 150)
        suite.append(kw)
        idx += 1

    for label, sm, nc, req in [
        ("M0(Base,n=9)", "baseline", 9, False),
        ("M3(Hsu,n=9)",  "hsu_scheffe", 9, True),
        ("M5(Hsu+Med,n=9)", "hsu_med", 9, True),
        ("M7(Hsu+Med+SF,n=10)", "hsu_med_sign", 10, True),
    ]:
        add("S2_BOMB", f"Forced-L0 1/8 sparse +500p | {label}", force_s1_mode="leaf0", nonstat_mode="sparse_pulse_1of8", stat_method=sm, n_cycles_mon=nc, require_m1_pos=req, n_trials=200)
        add("S2_BOMB", f"Forced-L0 2/8 burst +500p  | {label}", force_s1_mode="leaf0", nonstat_mode="sparse_pulse_2of8", stat_method=sm, n_cycles_mon=nc, require_m1_pos=req, n_trials=200)
        add("S2_BOMB", f"Forced-L0 4/8 Radem +500p  | {label}", force_s1_mode="leaf0", nonstat_mode="sq_wave_4of8",      stat_method=sm, n_cycles_mon=nc, require_m1_pos=req, n_trials=200)
        add("S2_BOMB", f"Forced-L0 Mid-2ep +500p    | {label}", force_s1_mode="leaf0", nonstat_mode="midcycle_spike",    stat_method=sm, n_cycles_mon=nc, require_m1_pos=req, n_trials=200)
    add("S2_BOMB", "Forced-WF 1/8 sparse +500p | M0(Base,n=9)", force_s1_mode="whole_fabric", nonstat_mode="sparse_pulse_1of8", stat_method="baseline", n_cycles_mon=9, n_trials=200)
    add("S2_BOMB", "Forced-WF 1/8 sparse +500p | M7(Hsu+Med+SF,n=10)", force_s1_mode="whole_fabric", nonstat_mode="sparse_pulse_1of8", stat_method="hsu_med_sign", n_cycles_mon=10, require_m1_pos=True, n_trials=200)
    add("S2_BOMB", "Forced-L0 Mid-step +200p add | M0(Base,n=9)", force_s1_mode="leaf0", nonstat_mode="loss_step_add", stat_method="baseline", n_cycles_mon=9, n_trials=200)
    add("S2_BOMB", "Forced-L0 Mid-step 5x mult   | M0(Base,n=9)", force_s1_mode="leaf0", nonstat_mode="loss_step_mult5x", stat_method="baseline", n_cycles_mon=9, n_trials=200)

    for fade in (1.0, 5.0, 10.0, 20.0, 50.0, 200.0):
        add("FADE_CLIFF", f"Fade {fade:>4.0f}us Forced-L0 Healthy (mon=1.0x)", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=fade, comm_util=0.40, mon_rate_mult=1.0, n_trials=150)
        add("FADE_CLIFF", f"Fade {fade:>4.0f}us Forced-L0 Uplink 1e-3 (20ms)", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=fade, comm_util=0.40, mon_rate_mult=1.0, fault_list=[("up", 0, 0)], n_trials=150)
    add("FADE_CLIFF", "Fade 50us Forced-L0 Healthy (mon=0.25x) M0", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=50.0, comm_util=0.40, mon_rate_mult=0.25, n_trials=150)
    add("FADE_CLIFF", "Fade 200us Forced-L0 Healthy (mon=0.25x) M0", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=200.0, comm_util=0.40, mon_rate_mult=0.25, n_trials=150)
    add("FADE_CLIFF", "Fade 200us Forced-L0 Healthy (mon=0.25x) M7", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=200.0, comm_util=0.40, mon_rate_mult=0.25, stat_method="hsu_med_sign", n_cycles_mon=10, require_m1_pos=True, n_trials=150)
    add("FADE_CLIFF", "Fade 50us Forced-L0 Uplink 5e-3 (20ms)", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=50.0, comm_util=0.40, delta_p=5e-3, fault_list=[("up", 0, 0)], n_trials=150)
    add("FADE_CLIFF", "Fade 50us Forced-L0 Uplink 1e-3 (100ms,n1=6)", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=50.0, epoch_ms=100.0, settle_ms=20.0, n_cycles_mon=6, comm_util=0.40, fault_list=[("up", 0, 0)], n_trials=150)
    add("FADE_CLIFF", "Fade 200us Forced-L0 Uplink 5e-3 (100ms,n1=6)", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=200.0, epoch_ms=100.0, settle_ms=20.0, n_cycles_mon=6, comm_util=0.40, delta_p=5e-3, fault_list=[("up", 0, 0)], n_trials=150)

    add("CRACKS", "Local Leaf-0 mult 3.0x HETEROG bg[1e-5..3e-4]", local_leaf_mult=3.0, bg_floor=1e-5, bg_ceil=3e-4, fault_list=[], n_trials=150)
    add("CRACKS", "3 DOWNLINKS (0->1,2->3,4->5) LOO-1 (Crack 6A!)", max_peel_rounds=4, loo_k=1, fault_list=[("dn", 0, 1), ("dn", 2, 3), ("dn", 4, 5)], n_trials=120)
    add("CRACKS", "3 DOWNLINKS (0->1,2->3,4->5) LOO-2",             max_peel_rounds=4, loo_k=2, fault_list=[("dn", 0, 1), ("dn", 2, 3), ("dn", 4, 5)], n_trials=120)
    add("CRACKS", "3 DOWNLINKS (0->1,2->3,4->5) LOO-3 FIX",         max_peel_rounds=4, loo_k=3, fault_list=[("dn", 0, 1), ("dn", 2, 3), ("dn", 4, 5)], n_trials=120)

    m7 = dict(stat_method="hsu_med_sign", require_m1_pos=True, n_cycles_mon=10)
    add("M7_REG", "M7 | Healthy + +50ppm global", additive_shift=5e-5, fault_list=[], n_trials=200, **m7)
    add("M7_REG", "M7 | Healthy + 3.0x global", mult_shift=3.0, fault_list=[], n_trials=200, **m7)
    add("M7_REG", "M7 | Global 3.0x + unscaled bg_host=5e-5 (E11)", mult_shift=3.0, bg_host_fixed=5e-5, fault_list=[], n_trials=200, **m7)
    add("M7_REG", "M7 | Single Uplink 1e-3", fault_list=[("up", 0, 0)], n_trials=200, **m7)
    add("M7_REG", "M7 | Single Downlink 1e-3", fault_list=[("dn", 0, 1)], n_trials=200, **m7)
    add("M7_REG", "M7 | Entire Spine 0 fault 1e-3", fault_list=[("spine", 0)], n_trials=200, **m7)
    add("M7_REG", "M7 | Host NIC single (1/8) 1e-3", fault_list=[("host_single", 0)], n_trials=200, **m7)
    add("M7_REG", "M7 | Adversarial All-8-Host (Row 10)", fault_list=[("host_all", 0)], n_trials=300, **m7)
    add("M7_REG", "M7 | 50ms ep (settle 15ms) Lognorm20 n1=8 (3.6s)", epoch_ms=50.0, settle_ms=15.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), fault_list=[("up", 0, 0)], stat_method="hsu_med_sign", require_m1_pos=True, n_cycles_mon=8, n_trials=150)

    return suite


def main():
    t0 = time.time()
    suite = build_followup()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "followup_results.txt")
    print(f"Running {len(suite)} follow-up adversarial scenarios across 16 workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(run_forced_s2_scenario, cfg) for cfg in suite]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["order"])

    by_group = {}
    for r in results:
        by_group.setdefault(r["group"], []).append(r)

    titles = {
        "S2_BOMB":    "FOLLOW-UP 1: FORCED-S1 STAGE-2 BOMB TESTS (SPARSE PULSES, RADEMACHER 4/8, MID-CYCLE STEPS)",
        "FADE_CLIFF": "FOLLOW-UP 2: FIXED-TIME OPTICAL FADE PHYSICS CLIFF (1us..200us) & FORCED-S1 FAR",
        "CRACKS":     "FOLLOW-UP 3: HETEROGENEOUS LOCAL LEAF 3x & 3-DOWNLINK LOO-1/2/3 CRACK",
        "M7_REG":     "FOLLOW-UP 4: FULL REGRESSION OF RECOMMENDED FIX M7 (Hsu+Med+SignFlip+m1>0, n1=10, 1.76s)",
    }
    lines = []
    for g in ["S2_BOMB", "FADE_CLIFF", "CRACKS", "M7_REG"]:
        lines.append("\n" + "=" * 116)
        lines.append(f"  {titles[g]}")
        lines.append("=" * 116)
        lines.append(f"{'Scenario':<58} | {'N':>3} | {'Time':>5} | {'Exact%':>6} | {'Rec%':>6} | {'FAR%':>6} | {'S1Tr%':>5} | {'fWF%':>4}")
        lines.append("-" * 116)
        for r in by_group[g]:
            ex_s = "  --  " if r["is_null"] else f"{100*r['exact']:5.1f}%"
            rc_s = "  --  " if r["is_null"] else f"{100*r['recall']:5.1f}%"
            lines.append(
                f"{r['name']:<58} | {r['n_trials']:>3} | {r['dur_s']:4.2f}s | {ex_s:>6} | {rc_s:>6} | "
                f"{100*r['far']:5.1f}% | {100*r['s1_trig']:4.0f}% | {100*r['false_wf']:3.0f}%"
            )
    lines.append(f"\nTotal follow-up runtime: {time.time() - t0:.1f}s")
    report = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
