"""Adversarial Proof & Statistical Robustness Audit for Lock-In Spraying (Gate 2).

Vectorized, exact-physics simulator testing the Two-Stage Selective Randomization
& Scale-Invariant IUT Theorem across 6 harsh adversarial regimes (>=120-250 trials/row):
  (a) Fixed-TIME bursts (50us & 200us link-level optical fades + fixed-time-rate
      packet bursts) across 0.25x, 0.5x, 1.0x, 2.0x commissioning traffic rates.
  (b) Non-stationary mid-cycle 5x rate/loss steps, periodic All-Reduce 35ms & 70ms
      square waves (50% duty), AND 1/8 sparse positive pulse bursts (left-skew attack).
  (c) Severe SAI apply jitter exceeding settle_ms (8ms, 15ms, heavy-tailed lognormal
      up to 20ms+, symmetric & asymmetric comm/mon) + realistic 50ms & 100ms epochs.
  (d) Fixing Row 10 (Adversarial All-8-Host fault) + Left-Skew Bomb cleanly while
      preserving >=93% Single Uplink 1e-3 exact ID.
  (e) Non-identical background shifts & asymmetric link degradation (honest null boundary).
  (f) Multi-fault scaling (2, 3, 4 simultaneous faults: mixed/same-leaf/multi-downlink)
      with iterative peeling + healthy & partial-null FWER check + LOO-2/comm-reuse check.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import t as t_dist


def quantize_wcmp(weights, table_size=128):
    raw = weights * table_size
    floored = np.floor(raw).astype(int)
    rem = table_size - int(floored.sum())
    if rem > 0:
        floored[np.argsort(-(raw - floored))[:rem]] += 1
    return floored / float(table_size)


def draw_burst_losses_vec(rng, n_pkts_arr, rate_arr, mean_burst=4.0):
    n_pkts_arr = np.asarray(n_pkts_arr, dtype=np.int64)
    rate_arr = np.clip(np.asarray(rate_arr, dtype=float), 0.0, 1.0)
    if mean_burst <= 1.0:
        return rng.binomial(n_pkts_arr, rate_arr)
    p_start = np.clip(rate_arr / mean_burst, 0.0, 0.5)
    nb = rng.binomial(n_pkts_arr, p_start)
    out = np.zeros_like(n_pkts_arr)
    pos = nb > 0
    if np.any(pos):
        extra = rng.negative_binomial(nb[pos], 1.0 / mean_burst)
        out[pos] = np.minimum(n_pkts_arr[pos], nb[pos] + extra)
    return out


def draw_fixed_time_fade_rates(rng, rate_mat, eff_epoch_s, fade_us):
    """True link-level fixed-duration optical fades: K ~ Poisson(p * T_eff / D),
    loss fraction in epoch = min(1, K * D / T_eff). Shared across all flows on link."""
    fade_s = fade_us * 1e-6
    lam_ep = np.clip(rate_mat, 0.0, 1.0) * (eff_epoch_s / fade_s)
    k_events = rng.poisson(lam_ep)
    return np.minimum(1.0, k_events * (fade_s / eff_epoch_s))


def queue_congestion_vec(rng, load_arr, cap_pkts, buffer_pkts=4000):
    out = np.zeros_like(load_arr, dtype=np.int64)
    over = load_arr > cap_pkts
    if np.any(over):
        out[over] = np.maximum(0, load_arr[over] - cap_pkts - buffer_pkts)
    near = (~over) & (load_arr > 0.96 * cap_pkts)
    if np.any(near):
        util = load_arr[near] / float(cap_pkts)
        p_micro = 5e-4 * ((util - 0.96) / 0.04) ** 2
        out[near] = draw_burst_losses_vec(rng, load_arr[near], p_micro, mean_burst=2.0)
    return out


def square_wave_duty_overlap(t0_ms, t1_ms, period_ms, phase_ms, duty=0.5):
    on_len = duty * period_ms
    a = t0_ms + phase_ms
    b = t1_ms + phase_ms
    dur = b - a
    if dur <= 0:
        return 0.0
    k_start = int(math.floor(a / period_ms))
    k_end = int(math.floor(b / period_ms))
    overlap = 0.0
    for k in range(k_start, k_end + 1):
        seg_l = max(a, k * period_ms)
        seg_r = min(b, k * period_ms + on_len)
        if seg_r > seg_l:
            overlap += seg_r - seg_l
    return overlap / dur


# Cache sign-flip bitmasks per n1 <= 12
_SIGN_CACHE = {}
def get_sign_matrix(n1):
    if n1 not in _SIGN_CACHE:
        n_flips = 1 << n1
        bits = ((np.arange(n_flips, dtype=np.uint32)[:, None] >> np.arange(n1, dtype=np.uint32)) & 1)
        _SIGN_CACHE[n1] = np.where(bits == 1, 1.0, -1.0)
    return _SIGN_CACHE[n1]


def pval_core(x_mon, x_comm, rng, p_crit=0.005, mode="baseline", require_m1_pos=False):
    n1, n2 = len(x_mon), len(x_comm)
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2:
        return 0.5
    if require_m1_pos and m1 <= 0.0:
        return 0.5
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se_obs = math.sqrt(v1 / n1 + v2 / n2)
    if se_obs <= 1e-18:
        return 0.0
    t_obs = (m1 - m2) / se_obs

    if mode in ("hsu_scheffe", "hsu_med", "hsu_sign", "hsu_med_sign", "hsu_trimmed"):
        df_t = float(max(1, min(n1 - 1, n2 - 1)))
    else:
        num = (v1 / n1 + v2 / n2) ** 2
        den = (v1 / n1) ** 2 / max(n1 - 1, 1) + (v2 / n2) ** 2 / max(n2 - 1, 1) + 1e-30
        df_t = max(1.0, num / den)

    p_t = float(t_dist.sf(t_obs, df=df_t))
    if p_t > p_crit:
        return p_t

    p_sign = 0.0
    if mode in ("hsu_sign", "hsu_med_sign"):
        d_c = x_mon - m2
        if n1 <= 12:
            signs = get_sign_matrix(n1)
            fl = signs * d_c[None, :]
            fm = fl.mean(axis=1)
            fv = fl.var(axis=1, ddof=1)
            fse = np.sqrt(fv / n1 + v2 / n2) + 1e-18
            p_sign = float(np.mean((fm / fse) >= t_obs - 1e-12))
        else:
            B_sf = 4096
            signs = rng.choice([-1.0, 1.0], size=(B_sf, n1))
            fl = signs * d_c[None, :]
            fm = fl.mean(axis=1)
            fv = fl.var(axis=1, ddof=1)
            fse = np.sqrt(fv / n1 + v2 / n2) + 1e-18
            p_sign = (1 + int(np.sum((fm / fse) >= t_obs - 1e-12))) / (B_sf + 1.0)
        if p_sign > p_crit:
            return max(p_t, p_sign)

    p_boot = 0.0
    if mode == "bootstrap_t":
        B_bt = 2500
        z1 = x_mon - m1
        z2 = x_comm - m2
        b1 = z1[rng.integers(0, n1, size=(B_bt, n1))]
        b2 = z2[rng.integers(0, n2, size=(B_bt, n2))]
        bm = b1.mean(axis=1) - b2.mean(axis=1)
        bse = np.sqrt(b1.var(axis=1, ddof=1) / n1 + b2.var(axis=1, ddof=1) / n2) + 1e-18
        p_boot = (1 + int(np.sum((bm / bse) >= t_obs - 1e-12))) / (B_bt + 1.0)
        if p_boot > p_crit:
            return max(p_t, p_boot)

    pooled = np.concatenate([x_mon, x_comm])
    n_tot = n1 + n2
    B_full = min(5000, max(2000, int(6.0 / max(p_crit, 1e-4))))
    idx = np.argpartition(rng.random((B_full, n_tot)), n1, axis=1)
    g1 = pooled[idx[:, :n1]]
    g2 = pooled[idx[:, n1:]]
    dm = g1.mean(axis=1) - g2.mean(axis=1)
    se = np.sqrt(g1.var(axis=1, ddof=1) / n1 + g2.var(axis=1, ddof=1) / n2) + 1e-18
    h = int(np.sum((dm / se) >= t_obs - 1e-12))
    p_perm = (1 + h) / (B_full + 1.0)
    return max(p_perm, p_t, p_sign, p_boot)


def run_scenario(cfg):
    L = cfg.get("L", 8)
    S = cfg.get("S", 8)
    H_hosts = cfg.get("H_hosts", 8)
    epoch_ms = cfg.get("epoch_ms", 20.0)
    settle_ms = cfg.get("settle_ms", 5.0)
    sai_model_comm = cfg.get("sai_model_comm", cfg.get("sai_model", "half_normal"))
    sai_model_mon = cfg.get("sai_model_mon", cfg.get("sai_model", "half_normal"))
    sai_jitter_comm = cfg.get("sai_jitter_comm", cfg.get("sai_jitter_ms", 3.0))
    sai_jitter_mon = cfg.get("sai_jitter_mon", cfg.get("sai_jitter_ms", 3.0))
    n_cycles_mon = cfg.get("n_cycles_mon", 9)
    n_cycles_comm = cfg.get("n_cycles_comm", 24)
    eps_unload = cfg.get("eps_unload", 0.40)
    wcmp_table_size = cfg.get("wcmp_table_size", 128)
    link_cap_pps = cfg.get("link_cap_pps", 12_500_000)
    comm_util = cfg.get("comm_util", cfg.get("base_util", 0.80))
    mon_rate_mult = cfg.get("mon_rate_mult", 1.0)
    mean_burst = cfg.get("mean_burst", 4.0)
    burst_model = cfg.get("burst_model", "fixed_pkt")
    fade_us = cfg.get("fade_us", 50.0)
    nonstat_mode = cfg.get("nonstat_mode", "none")
    use_mib_sub = cfg.get("use_mib_sub", True)

    bg_floor = cfg.get("bg_floor", 1e-6)
    bg_ceil = cfg.get("bg_ceil", 1e-4)
    bg_host_fixed = cfg.get("bg_host_fixed", None)
    additive_shift = cfg.get("additive_shift", 0.0)
    mult_shift = cfg.get("mult_shift", 1.0)
    local_leaf_mult = cfg.get("local_leaf_mult", 1.0)
    asym_mode = cfg.get("asym_mode", "none")

    fault_list = cfg.get("fault_list", [])
    delta_p = cfg.get("delta_p", 1e-3)

    stat_method = cfg.get("stat_method", "baseline")
    require_m1_pos = cfg.get("require_m1_pos", False)
    max_peel_rounds = cfg.get("max_peel_rounds", 1)
    loo_k = cfg.get("loo_k", 1)
    reuse_comm_on_peel = cfg.get("reuse_comm_on_peel", False)
    n_trials = cfg.get("n_trials", 120)
    seed = cfg.get("seed", 2026)

    rng = np.random.default_rng(seed)
    eff_epoch_s = (epoch_ms - settle_ms) / 1000.0
    cap_per_ep = int(link_cap_pps * eff_epoch_s)
    alpha_s1 = 0.05
    alpha_s2 = 0.05
    eps_div = 1e-9
    off_diag = ~np.eye(L, dtype=bool)

    true_up = {(f[1], f[2]) for f in fault_list if f[0] == "up"}
    true_dn = {(f[1], f[2]) for f in fault_list if f[0] == "dn"}
    true_sp = {f[1] for f in fault_list if f[0] == "spine"}
    is_fabric_null = (len(true_up) == 0 and len(true_dn) == 0 and len(true_sp) == 0)

    def build_wcmp_table(drained_spines):
        avail = [s for s in range(S) if s not in drained_spines]
        k = len(avail)
        w_unif = np.zeros(S)
        if k > 0:
            w_unif[avail] = 1.0 / k
            w_unif = quantize_wcmp(w_unif, wcmp_table_size)
        w_un = np.zeros((S, S))
        if k >= 2:
            pb = eps_unload / (k - 1)
            for s in avail:
                w = np.zeros(S)
                for j in avail:
                    w[j] = ((1.0 - eps_unload) / k) if j == s else ((1.0 + pb) / k)
                w_un[s] = quantize_wcmp(w, wcmp_table_size)
        return avail, w_unif, w_un

    def compute_effective_weights_timeline(u_sched_flat, W_un_u, sai_model, sai_param):
        n_steps = len(u_sched_flat)
        if sai_model == "half_normal":
            lags = np.maximum(0.0, rng.normal(0.0, sai_param, size=n_steps))
        elif sai_model == "lognormal":
            med, sig = sai_param
            lags = rng.lognormal(math.log(med), sig, size=n_steps)
        else:
            lags = np.zeros(n_steps)

        if np.all(lags <= settle_ms):
            return W_un_u[u_sched_flat]

        w_list = np.zeros((n_steps, S))
        events = [(-1e9, W_un_u[u_sched_flat[0]])]
        last_apply = -1e9
        for step in range(n_steps):
            t_req = step * epoch_ms
            t_app = max(last_apply + 0.01, t_req + float(lags[step]))
            last_apply = t_app
            events.append((t_app, W_un_u[u_sched_flat[step]]))
        ev_idx = 0
        n_ev = len(events)
        eff_dur = max(epoch_ms - settle_ms, 1e-6)
        for step in range(n_steps):
            win_l = step * epoch_ms + settle_ms
            win_r = (step + 1) * epoch_ms
            while ev_idx + 1 < n_ev and events[ev_idx + 1][0] <= win_l:
                ev_idx += 1
            cur_t = win_l
            idx = ev_idx
            w_acc = np.zeros(S)
            while cur_t < win_r:
                next_t = events[idx + 1][0] if (idx + 1 < n_ev) else win_r
                seg_r = min(win_r, next_t)
                if seg_r > cur_t:
                    w_acc += ((seg_r - cur_t) / eff_dur) * events[idx][1]
                    cur_t = seg_r
                if idx + 1 < n_ev and events[idx + 1][0] <= win_r:
                    idx += 1
                else:
                    break
            w_list[step] = w_acc
        return w_list

    exact_match = 0
    full_recall = 0
    any_fa = 0
    s1_trig = 0
    false_wf_cnt = 0
    total_found_frac = 0.0
    total_rounds_used = 0

    for _ in range(n_trials):
        if bg_floor == bg_ceil:
            bg_up = np.full((L, S), bg_floor)
            bg_dn = np.full((S, L), bg_floor)
        else:
            bg_up = 10.0 ** rng.uniform(math.log10(bg_floor), math.log10(bg_ceil), size=(L, S))
            bg_dn = 10.0 ** rng.uniform(math.log10(bg_floor), math.log10(bg_ceil), size=(S, L))
        if asym_mode in ("two_links_30pct_highbg", "two_links_100pct_highbg"):
            bg_up[0, 0] = 1.0e-4
            bg_dn[2, 3] = 1.0e-4
        if bg_host_fixed is not None:
            bg_host = np.full((L, H_hosts), bg_host_fixed)
        else:
            bg_host = 10.0 ** rng.uniform(-6, -5, size=(L, H_hosts))

        sq_phase_ms = float(rng.uniform(0.0, 100.0))

        def run_block(n_cyc, is_monitoring, active_leaves_mask, drained_up=None, drained_dn=None, t_offset_ms=0.0):
            drained_up = drained_up or set()
            drained_dn = drained_dn or set()

            avail_list = []
            W_unif_leaf = np.zeros((L, S))
            W_unload_leaf = np.zeros((L, S, S))
            for u in range(L):
                du = {s for (lu, s) in drained_up if lu == u}
                av, wu, wun = build_wcmp_table(du)
                avail_list.append(av)
                W_unif_leaf[u] = wu
                W_unload_leaf[u] = wun

            max_k = max(len(av) for av in avail_list)
            sched = np.full((L, n_cyc, max_k), -1, dtype=int)
            for u in range(L):
                av = avail_list[u]
                for c in range(n_cyc):
                    perm = rng.permutation(av)
                    sched[u, c, :len(av)] = perm
                    if len(av) < max_k:
                        sched[u, c, len(av):] = perm[0]

            n_steps = n_cyc * max_k
            w_timeline = np.zeros((n_steps, L, S))
            sai_mod = sai_model_mon if is_monitoring else sai_model_comm
            sai_par = sai_jitter_mon if is_monitoring else sai_jitter_comm
            for u in range(L):
                if not active_leaves_mask[u]:
                    w_timeline[:, u, :] = W_unif_leaf[u]
                else:
                    flat_s = sched[u].reshape(-1)
                    w_timeline[:, u, :] = compute_effective_weights_timeline(flat_s, W_unload_leaf[u], sai_mod, sai_par)

            p_up_base = bg_up.copy()
            p_dn_base = bg_dn.copy()
            p_host_base = bg_host.copy()
            if is_monitoring:
                if mult_shift != 1.0:
                    p_up_base *= mult_shift
                    p_dn_base *= mult_shift
                if local_leaf_mult != 1.0:
                    p_up_base[0, :] *= local_leaf_mult
                if additive_shift > 0:
                    p_up_base += additive_shift

                if asym_mode in ("two_links_30pct", "two_links_30pct_highbg"):
                    p_up_base[0, 0] *= 1.30
                    p_dn_base[2, 3] *= 1.30
                elif asym_mode in ("two_links_100pct", "two_links_100pct_highbg"):
                    p_up_base[0, 0] *= 2.00
                    p_dn_base[2, 3] *= 2.00
                elif asym_mode == "half_fabric_mult25":
                    p_up_base[:L // 2, :] *= 2.5
                    p_dn_base[:, :L // 2] *= 2.5
                elif asym_mode == "one_spine_30pct":
                    p_up_base[:, 0] *= 1.30
                    p_dn_base[0, :] *= 1.30

                for f in fault_list:
                    kind = f[0]
                    if kind == "up":
                        p_up_base[f[1], f[2]] += delta_p
                    elif kind == "dn":
                        p_dn_base[f[1], f[2]] += delta_p
                    elif kind == "spine":
                        p_up_base[:, f[1]] += delta_p
                        p_dn_base[f[1], :] += delta_p
                    elif kind == "host_single":
                        p_host_base[f[1], 0] += delta_p
                    elif kind == "host_all":
                        p_host_base[f[1], :] += delta_p

            for (s_d, d_d) in drained_dn:
                p_dn_base[s_d, d_d] = bg_dn[s_d, d_d] * (mult_shift if is_monitoring else 1.0)

            vol_swings = rng.uniform(0.55, 1.30, size=n_steps)
            eff_utils = comm_util * (mon_rate_mult if is_monitoring else 1.0) * vol_swings
            exo_add = np.zeros(n_steps)
            exo_mult = np.ones(n_steps)
            mid_step = n_steps // 2

            if is_monitoring and nonstat_mode != "none":
                steps_idx = np.arange(n_steps)
                if nonstat_mode == "rate_step_5x":
                    base_u = np.where(steps_idx < mid_step, 0.18, 0.90)
                    eff_utils = base_u * rng.uniform(0.85, 1.15, size=n_steps)
                elif nonstat_mode == "loss_step_add":
                    exo_add[mid_step:] = 2e-4
                elif nonstat_mode == "loss_step_mult5x":
                    exo_mult[mid_step:] = 5.0
                elif nonstat_mode in ("sq_wave_35ms_traffic", "sq_wave_70ms_traffic", "sq_wave_35ms_loss", "sq_wave_70ms_loss"):
                    per = 35.0 if "35ms" in nonstat_mode else 70.0
                    ovs = np.array([square_wave_duty_overlap(t_offset_ms + st * epoch_ms + settle_ms,
                                                             t_offset_ms + (st + 1) * epoch_ms,
                                                             per, sq_phase_ms, 0.5) for st in range(n_steps)])
                    if "traffic" in nonstat_mode:
                        eff_utils = (0.15 + 0.75 * ovs) * rng.uniform(0.85, 1.15, size=n_steps)
                    else:
                        exo_add = 3e-4 * ovs
                        eff_utils = (0.20 + 0.70 * ovs) * rng.uniform(0.85, 1.15, size=n_steps)
                elif nonstat_mode == "sparse_pulse_1of8":
                    exo_add[steps_idx % max_k == 0] = 5e-4
                elif nonstat_mode == "midcycle_spike":
                    if mid_step >= 1:
                        exo_add[mid_step - 1] = 5e-4
                    exo_add[mid_step] = 5e-4

            leaf_offered = np.maximum(L * H_hosts, (S * cap_per_ep * eff_utils).astype(np.int64))
            pair_offered = np.maximum(1, leaf_offered // (L - 1))
            host_offered = np.maximum(1, leaf_offered // H_hosts)

            n_mat = np.broadcast_to(pair_offered[:, None, None], (n_steps, L, L))
            w_bcast = np.broadcast_to(w_timeline[:, :, None, :], (n_steps, L, L, S))
            w_bcast = np.clip(w_bcast, 0.0, 1.0)
            w_sums = w_bcast.sum(axis=-1, keepdims=True)
            w_bcast = np.divide(w_bcast, w_sums, out=np.full_like(w_bcast, 1.0 / S), where=w_sums > 0)
            pair_spine_pkts = rng.multinomial(n_mat, w_bcast)
            pair_spine_pkts[:, np.arange(L), np.arange(L), :] = 0

            up_load = pair_spine_pkts.sum(axis=2)
            dn_load = pair_spine_pkts.sum(axis=1).transpose(0, 2, 1)
            up_cd = queue_congestion_vec(rng, up_load, cap_per_ep)
            dn_cd = queue_congestion_vec(rng, dn_load, cap_per_ep)
            up_cr = np.divide(up_cd, up_load, out=np.zeros_like(up_load, dtype=float), where=up_load > 0)
            dn_cr = np.divide(dn_cd, dn_load, out=np.zeros_like(dn_load, dtype=float), where=dn_load > 0)

            p_up_ep = p_up_base[None, :, :] * exo_mult[:, None, None]
            p_dn_ep = p_dn_base[None, :, :] * exo_mult[:, None, None]

            if burst_model == "fixed_pkt":
                p_path = p_up_ep[:, :, None, :] + p_dn_ep.transpose(0, 2, 1)[:, None, :, :]
                y_sil = draw_burst_losses_vec(rng, pair_spine_pkts, p_path, mean_burst).sum(axis=3)
            elif burst_model == "fixed_time_fade":
                f_up = draw_fixed_time_fade_rates(rng, p_up_ep, eff_epoch_s, fade_us)
                f_dn = draw_fixed_time_fade_rates(rng, p_dn_ep, eff_epoch_s, fade_us)
                f_path = np.clip(f_up[:, :, None, :] + f_dn.transpose(0, 2, 1)[:, None, :, :], 0.0, 1.0)
                y_sil = rng.binomial(pair_spine_pkts, f_path).sum(axis=3)
            elif burst_model == "fixed_time_rate_pkt":
                rate_scale = comm_util / np.maximum(eff_utils / vol_swings, 1e-4)
                p_path = np.clip(
                    (p_up_ep[:, :, None, :] + p_dn_ep.transpose(0, 2, 1)[:, None, :, :]) * rate_scale[:, None, None, None],
                    0.0, 1.0
                )
                y_sil = draw_burst_losses_vec(rng, pair_spine_pkts, p_path, mean_burst).sum(axis=3)

            if np.any(exo_add > 0):
                n_exo = np.where(off_diag[None, :, :], pair_offered[:, None, None], 0)
                y_exo = draw_burst_losses_vec(rng, n_exo, exo_add[:, None, None], mean_burst)
            else:
                y_exo = 0

            c_path = up_cr[:, :, None, :] + dn_cr.transpose(0, 2, 1)[:, None, :, :]
            if not use_mib_sub:
                y_cng = draw_burst_losses_vec(rng, pair_spine_pkts, c_path, 2.0).sum(axis=3)
                y_err = 0
            else:
                y_cng = 0
                tot_c = (pair_spine_pkts * c_path).sum(axis=3)
                y_err = np.where(tot_c > 0, rng.normal(0.0, np.sqrt(np.maximum(tot_c, 0.0)) * 0.1), 0.0).astype(np.int64)

            h_n = np.broadcast_to(host_offered[:, None, None], (n_steps, L, H_hosts))
            p_h_bcast = np.broadcast_to(p_host_base[None, :, :], (n_steps, L, H_hosts))
            y_h_tx = draw_burst_losses_vec(rng, h_n, p_h_bcast, mean_burst)
            y_h_rx = draw_burst_losses_vec(rng, h_n, p_h_bcast, mean_burst)

            fab_tot = y_sil + y_exo + y_cng + y_err
            denom_leaf = (pair_offered * (L - 1)).astype(float)[:, None]
            leaf_tx_fab = np.maximum(0, fab_tot.sum(axis=2)) / denom_leaf
            leaf_rx_fab = np.maximum(0, fab_tot.sum(axis=1)) / denom_leaf
            ho_f = host_offered.astype(float)[:, None, None]
            htx_r = leaf_tx_fab[:, :, None] + y_h_tx / ho_f
            hrx_r = leaf_rx_fab[:, :, None] + y_h_rx / ho_f

            leaf_htx = y_h_tx.sum(axis=2) / (host_offered * H_hosts).astype(float)[:, None]
            leaf_hrx = y_h_rx.sum(axis=2) / (host_offered * H_hosts).astype(float)[:, None]
            y_h_pair = np.where(
                off_diag[None, :, :],
                np.round(pair_offered[:, None, None] * (leaf_htx[:, :, None] + leaf_hrx[:, None, :])).astype(np.int64),
                0
            )
            pr_all = np.maximum(0, fab_tot + y_h_pair) / pair_offered.astype(float)[:, None, None]

            pair_rate = pr_all.reshape(n_cyc, max_k, L, L).transpose(2, 3, 0, 1)
            host_tx_rate = htx_r.reshape(n_cyc, max_k, L, H_hosts).transpose(2, 3, 0, 1)
            host_rx_rate = hrx_r.reshape(n_cyc, max_k, L, H_hosts).transpose(2, 3, 0, 1)
            return sched, pair_rate, host_tx_rate, host_rx_rate, avail_list

        cached_comm = None

        def eval_contrast_pair(rm_seq, rc_seq, sch_m, sch_c, ku_m, ku_c, s, c_scale, p_crit, bar_m=None, bar_c=None, scale_comm_k=1.0):
            n_cm = len(rm_seq)
            n_cc = len(rc_seq)
            dc_a = np.array([rc_seq[c, sch_c[c, :ku_c] != s].mean() - rc_seq[c, sch_c[c, :ku_c] == s][0] for c in range(n_cc)]) * scale_comm_k
            dm_a = np.array([rm_seq[c, sch_m[c, :ku_m] != s].mean() - rm_seq[c, sch_m[c, :ku_m] == s][0] for c in range(n_cm)])

            if stat_method == "hsu_trimmed":
                def trim_contrast(r_seq, sch, ku):
                    out = np.empty(len(r_seq))
                    for c in range(len(r_seq)):
                        peers = np.sort(r_seq[c, sch[c, :ku] != s])
                        trimmed = peers[1:-1] if len(peers) >= 4 else peers
                        out[c] = trimmed.mean() - r_seq[c, sch[c, :ku] == s][0]
                    return out
                dc_a = trim_contrast(rc_seq, sch_c, ku_c) * scale_comm_k
                dm_a = trim_contrast(rm_seq, sch_m, ku_m)

            p_abs = pval_core(dm_a, dc_a, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
            if p_abs > p_crit:
                return p_abs

            if stat_method == "per_leaf_rel" and bar_m is not None and bar_c is not None:
                p_sc = pval_core(dm_a / (bar_m + eps_div), dc_a / (bar_c + eps_div), rng, p_crit=p_crit, mode="baseline", require_m1_pos=require_m1_pos)
            else:
                p_sc = pval_core(dm_a / c_scale, dc_a, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
            p_out = max(p_abs, p_sc)
            if p_out > p_crit:
                return p_out

            if stat_method in ("hsu_med", "hsu_med_sign"):
                dc_med = np.array([np.median(rc_seq[c, sch_c[c, :ku_c] != s]) - rc_seq[c, sch_c[c, :ku_c] == s][0] for c in range(n_cc)]) * scale_comm_k
                dm_med = np.array([np.median(rm_seq[c, sch_m[c, :ku_m] != s]) - rm_seq[c, sch_m[c, :ku_m] == s][0] for c in range(n_cm)])
                p_med = pval_core(dm_med, dc_med, rng, p_crit=p_crit, mode=stat_method, require_m1_pos=require_m1_pos)
                p_out = max(p_out, p_med)
            return p_out

        def run_one_pass(drained_up, drained_dn, alpha_pass, pass_idx=0):
            nonlocal cached_comm, false_wf_cnt
            _, pr_pc, htx_pc, hrx_pc, _ = run_block(max(2, 24 // S), False, np.zeros(L, dtype=bool), drained_up if not reuse_comm_on_peel else set(), drained_dn if not reuse_comm_on_peel else set())
            _, pr_pm, htx_pm, hrx_pm, _ = run_block(1, True, np.zeros(L, dtype=bool), drained_up, drained_dn, t_offset_ms=pass_idx * 1000.0)
            pc_flat = pr_pc.reshape(L, L, -1)
            pm_flat = pr_pm.reshape(L, L, -1)
            htx_c = htx_pc.reshape(L, H_hosts, -1)
            htx_m = htx_pm.reshape(L, H_hosts, -1)
            hrx_c = hrx_pc.reshape(L, H_hosts, -1)
            hrx_m = hrx_pm.reshape(L, H_hosts, -1)

            E_mat = pm_flat.mean(axis=2) - pc_flat.mean(axis=2)
            np.fill_diagonal(E_mat, -1e9)

            p_crit_s1 = alpha_s1 / (2 * L)
            trig_src, trig_dst = [], []
            for u in range(L):
                cols = [d for d in range(L) if d != u]
                cols_sorted = sorted(cols, key=lambda d: E_mat[u, d], reverse=True)
                loo_cols = cols_sorted[loo_k:]
                if pval_core(pm_flat[u, loo_cols].mean(axis=0), pc_flat[u, loo_cols].mean(axis=0), rng, p_crit=p_crit_s1, mode="baseline") <= p_crit_s1:
                    if pval_core(np.median(htx_m[u], axis=0), np.median(htx_c[u], axis=0), rng, p_crit=0.05, mode="baseline") <= 0.05:
                        trig_src.append(u)

            whole_fabric = len(trig_src) >= L - 1
            if not whole_fabric:
                for d in range(L):
                    rows = [u for u in range(L) if u != d]
                    rows_sorted = sorted(rows, key=lambda u: E_mat[u, d], reverse=True)
                    loo_rows = rows_sorted[loo_k:]
                    if pval_core(pm_flat[loo_rows, d].mean(axis=0), pc_flat[loo_rows, d].mean(axis=0), rng, p_crit=p_crit_s1, mode="baseline") <= p_crit_s1:
                        if pval_core(np.median(hrx_m[d], axis=0), np.median(hrx_c[d], axis=0), rng, p_crit=0.05, mode="baseline") <= 0.05:
                            trig_dst.append(d)

            if whole_fabric and len(true_sp) == 0 and (len(true_up) > 0 or len(true_dn) > 0):
                false_wf_cnt += 1

            if not trig_src and not trig_dst and not whole_fabric:
                return False, [], [], []

            active_mask = np.zeros(L, dtype=bool)
            if whole_fabric or trig_dst:
                active_mask[:] = True
            else:
                for u in trig_src:
                    active_mask[u] = True

            if reuse_comm_on_peel and cached_comm is not None:
                sched_c, pr_c, av_c = cached_comm
            else:
                sched_c, pr_c, _, _, av_c = run_block(
                    n_cycles_comm, False,
                    np.ones(L, dtype=bool) if reuse_comm_on_peel else active_mask,
                    set() if reuse_comm_on_peel else drained_up,
                    set() if reuse_comm_on_peel else drained_dn
                )
                if reuse_comm_on_peel:
                    cached_comm = (sched_c, pr_c, av_c)

            sched_m, pr_m, _, _, av_m = run_block(n_cycles_mon, True, active_mask, drained_up, drained_dn, t_offset_ms=pass_idx * 2000.0 + S * epoch_ms)

            f_up, f_dn, f_sp = [], [], []
            if whole_fabric:
                p_crit_sp = alpha_pass / S
                for s in range(S):
                    dc_a, dc_r, dm_a, dm_r, dc_med, dm_med = [], [], [], [], [], []
                    for c in range(n_cycles_comm):
                        vals = [pr_c[u, np.arange(L) != u, c, :len(av_c[u])][:, sched_c[u, c, :len(av_c[u])] != s].mean()
                                - pr_c[u, np.arange(L) != u, c, :len(av_c[u])][:, sched_c[u, c, :len(av_c[u])] == s].mean()
                                for u in range(L) if s in av_c[u]]
                        bar = np.mean([pr_c[u, np.arange(L) != u, c, :len(av_c[u])].mean() for u in range(L)])
                        dc_a.append(np.mean(vals))
                        dc_r.append(np.mean(vals) / (bar + eps_div))
                        if stat_method in ("hsu_med", "hsu_med_sign"):
                            mvals = [np.median(pr_c[u, np.arange(L) != u, c, :len(av_c[u])][:, sched_c[u, c, :len(av_c[u])] != s].mean(axis=0))
                                     - pr_c[u, np.arange(L) != u, c, :len(av_c[u])][:, sched_c[u, c, :len(av_c[u])] == s].mean()
                                     for u in range(L) if s in av_c[u]]
                            dc_med.append(np.mean(mvals))
                    for c in range(n_cycles_mon):
                        vals = [pr_m[u, np.arange(L) != u, c, :len(av_m[u])][:, sched_m[u, c, :len(av_m[u])] != s].mean()
                                - pr_m[u, np.arange(L) != u, c, :len(av_m[u])][:, sched_m[u, c, :len(av_m[u])] == s].mean()
                                for u in range(L) if s in av_m[u]]
                        bar = np.mean([pr_m[u, np.arange(L) != u, c, :len(av_m[u])].mean() for u in range(L)])
                        dm_a.append(np.mean(vals))
                        dm_r.append(np.mean(vals) / (bar + eps_div))
                        if stat_method in ("hsu_med", "hsu_med_sign"):
                            mvals = [np.median(pr_m[u, np.arange(L) != u, c, :len(av_m[u])][:, sched_m[u, c, :len(av_m[u])] != s].mean(axis=0))
                                     - pr_m[u, np.arange(L) != u, c, :len(av_m[u])][:, sched_m[u, c, :len(av_m[u])] == s].mean()
                                     for u in range(L) if s in av_m[u]]
                            dm_med.append(np.mean(mvals))
                    pa = pval_core(np.array(dm_a), np.array(dc_a), rng, p_crit=p_crit_sp, mode=stat_method, require_m1_pos=require_m1_pos)
                    if pa <= p_crit_sp:
                        ps = pval_core(np.array(dm_r), np.array(dc_r), rng, p_crit=p_crit_sp, mode=stat_method, require_m1_pos=require_m1_pos)
                        p_tot = max(pa, ps)
                        if p_tot <= p_crit_sp and stat_method in ("hsu_med", "hsu_med_sign"):
                            pm = pval_core(np.array(dm_med), np.array(dc_med), rng, p_crit=p_crit_sp, mode=stat_method, require_m1_pos=require_m1_pos)
                            p_tot = max(p_tot, pm)
                        if p_tot <= p_crit_sp:
                            f_sp.append(s)
            else:
                clean_pairs_c, clean_pairs_m = [], []
                for pu in range(L):
                    if pu in trig_src:
                        continue
                    for pd in range(L):
                        if pd == pu or pd in trig_dst:
                            continue
                        clean_pairs_c.append(pr_c[pu, pd].mean())
                        clean_pairs_m.append(pr_m[pu, pd].mean())
                c_peer = max(1.0, float(np.mean(clean_pairs_m)) / (float(np.mean(clean_pairs_c)) + eps_div)) if clean_pairs_c else 1.0

                n_s2_tests = max(1, sum(len(av_m[u]) for u in trig_src) + S * len(trig_dst))
                p_crit_s2 = alpha_pass / n_s2_tests

                for u in trig_src:
                    ku_m = len(av_m[u])
                    ku_c = len(av_c[u])
                    scale_k = (ku_c - 1.0) / max(ku_m - 1.0, 1.0) if reuse_comm_on_peel else 1.0
                    clean_d = [d for d in range(L) if d != u and d not in trig_dst] or [d for d in range(L) if d != u]
                    rc_u = pr_c[u, clean_d, :, :ku_c].mean(axis=0)
                    rm_u = pr_m[u, clean_d, :, :ku_m].mean(axis=0)
                    bar_c_u = rc_u.mean(axis=1)
                    bar_m_u = rm_u.mean(axis=1)
                    for s in av_m[u]:
                        p_val = eval_contrast_pair(
                            rm_u, rc_u, sched_m[u], sched_c[u], ku_m, ku_c, s,
                            c_peer, p_crit_s2, bar_m=bar_m_u, bar_c=bar_c_u, scale_comm_k=scale_k
                        )
                        if p_val <= p_crit_s2:
                            f_up.append((u, s))

                for d in trig_dst:
                    clean_u = [u for u in range(L) if u != d and u not in trig_src] or [u for u in range(L) if u != d]
                    for s in range(S):
                        cu_s = [u for u in clean_u if (s in av_m[u]) and (s in av_c[u])]
                        if not cu_s:
                            continue
                        dc_a = np.array([np.mean([pr_c[u, d, c, :len(av_c[u])][sched_c[u, c, :len(av_c[u])] != s].mean()
                                                  - pr_c[u, d, c, :len(av_c[u])][sched_c[u, c, :len(av_c[u])] == s][0] for u in cu_s]) for c in range(n_cycles_comm)])
                        dm_a = np.array([np.mean([pr_m[u, d, c, :len(av_m[u])][sched_m[u, c, :len(av_m[u])] != s].mean()
                                                  - pr_m[u, d, c, :len(av_m[u])][sched_m[u, c, :len(av_m[u])] == s][0] for u in cu_s]) for c in range(n_cycles_mon)])
                        if stat_method == "hsu_trimmed":
                            def trim_dn(pr_arr, sch_arr, av_arr, n_c):
                                res = np.empty(n_c)
                                for c in range(n_c):
                                    vs = []
                                    for u in cu_s:
                                        ku = len(av_arr[u])
                                        peers = np.sort(pr_arr[u, d, c, :ku][sch_arr[u, c, :ku] != s])
                                        tr = peers[1:-1] if len(peers) >= 4 else peers
                                        vs.append(tr.mean() - pr_arr[u, d, c, :ku][sch_arr[u, c, :ku] == s][0])
                                    res[c] = np.mean(vs)
                                return res
                            dc_a = trim_dn(pr_c, sched_c, av_c, n_cycles_comm)
                            dm_a = trim_dn(pr_m, sched_m, av_m, n_cycles_mon)

                        p_abs = pval_core(dm_a, dc_a, rng, p_crit=p_crit_s2, mode=stat_method, require_m1_pos=require_m1_pos)
                        if p_abs <= p_crit_s2:
                            if stat_method == "per_leaf_rel":
                                bar_c_d = np.array([np.mean([pr_c[u, d, c, :len(av_c[u])].mean() for u in cu_s]) for c in range(n_cycles_comm)])
                                bar_m_d = np.array([np.mean([pr_m[u, d, c, :len(av_m[u])].mean() for u in cu_s]) for c in range(n_cycles_mon)])
                                p_sc = pval_core(dm_a / (bar_m_d + eps_div), dc_a / (bar_c_d + eps_div), rng, p_crit=p_crit_s2, mode="baseline", require_m1_pos=require_m1_pos)
                            else:
                                p_sc = pval_core(dm_a / c_peer, dc_a, rng, p_crit=p_crit_s2, mode=stat_method, require_m1_pos=require_m1_pos)
                            p_tot = max(p_abs, p_sc)
                            if p_tot <= p_crit_s2 and stat_method in ("hsu_med", "hsu_med_sign"):
                                dc_med = np.array([np.mean([np.median(pr_c[u, d, c, :len(av_c[u])][sched_c[u, c, :len(av_c[u])] != s])
                                                            - pr_c[u, d, c, :len(av_c[u])][sched_c[u, c, :len(av_c[u])] == s][0] for u in cu_s]) for c in range(n_cycles_comm)])
                                dm_med = np.array([np.mean([np.median(pr_m[u, d, c, :len(av_m[u])][sched_m[u, c, :len(av_m[u])] != s])
                                                            - pr_m[u, d, c, :len(av_m[u])][sched_m[u, c, :len(av_m[u])] == s][0] for u in cu_s]) for c in range(n_cycles_mon)])
                                p_med = pval_core(dm_med, dc_med, rng, p_crit=p_crit_s2, mode=stat_method, require_m1_pos=require_m1_pos)
                                p_tot = max(p_tot, p_med)
                            if p_tot <= p_crit_s2:
                                f_dn.append((s, d))
            return True, f_up, f_dn, f_sp

        if max_peel_rounds == 1:
            alphas = [alpha_s2]
        else:
            alphas = [alpha_s2 / (2 ** (r + 1)) for r in range(max_peel_rounds - 1)]
            alphas.append(alpha_s2 - sum(alphas))

        flagged_up, flagged_dn, flagged_sp = set(), set(), set()
        rounds_used = 0
        for r in range(max_peel_rounds):
            rounds_used += 1
            trig_r, f_u, f_d, f_s = run_one_pass(flagged_up, flagged_dn, alpha_pass=alphas[r], pass_idx=r)
            if r == 0 and trig_r:
                s1_trig += 1
            new_found = False
            for x in f_u:
                if x not in flagged_up:
                    flagged_up.add(x)
                    new_found = True
            for x in f_d:
                if x not in flagged_dn:
                    flagged_dn.add(x)
                    new_found = True
            for x in f_s:
                if x not in flagged_sp:
                    flagged_sp.add(x)
                    new_found = True
            if not new_found or flagged_sp:
                break

        total_rounds_used += rounds_used
        extra_fa = (len(flagged_up - true_up) > 0) or (len(flagged_dn - true_dn) > 0) or (len(flagged_sp - true_sp) > 0)
        if extra_fa:
            any_fa += 1
        if is_fabric_null:
            if not extra_fa:
                exact_match += 1
                full_recall += 1
        else:
            if flagged_up == true_up and flagged_dn == true_dn and flagged_sp == true_sp:
                exact_match += 1
            if true_up.issubset(flagged_up) and true_dn.issubset(flagged_dn) and true_sp.issubset(flagged_sp):
                full_recall += 1
            n_true = len(true_up) + len(true_dn) + len(true_sp)
            n_hit = len(true_up & flagged_up) + len(true_dn & flagged_dn) + len(true_sp & flagged_sp)
            total_found_frac += n_hit / float(n_true)

    dur_s = (n_cycles_mon * S + S) * epoch_ms / 1000.0
    return dict(
        order=cfg["order"],
        name=cfg["name"],
        group=cfg["group"],
        dur_s=dur_s,
        exact=exact_match / n_trials,
        recall=full_recall / n_trials,
        hit_frac=(total_found_frac / n_trials) if not is_fabric_null else (exact_match / n_trials),
        far=any_fa / n_trials,
        s1_trig=s1_trig / n_trials,
        false_wf=false_wf_cnt / n_trials,
        avg_rounds=total_rounds_used / n_trials,
        n_trials=n_trials,
        is_null=is_fabric_null,
    )


def build_suite():
    suite = []
    idx = 0

    def add(group, name, **kw):
        nonlocal idx
        kw["order"] = idx
        kw["group"] = group
        kw["name"] = name
        kw.setdefault("seed", 10000 + (idx + 1) * 137)
        kw.setdefault("n_trials", 120)
        suite.append(kw)
        idx += 1

    # REGIME (a)
    for fade in (50.0, 200.0):
        for rm in (0.25, 0.50, 1.0, 2.0):
            add("A", f"A1. Fade {int(fade)}us, Healthy, mon={rm:.2f}x comm",
                burst_model="fixed_time_fade", fade_us=fade, comm_util=0.40, mon_rate_mult=rm, fault_list=[], n_trials=150)
        for rm in (0.25, 0.50, 1.0, 2.0):
            add("A", f"A1. Fade {int(fade)}us, Uplink 1e-3, mon={rm:.2f}x comm",
                burst_model="fixed_time_fade", fade_us=fade, comm_util=0.40, mon_rate_mult=rm, fault_list=[("up", 0, 0)], n_trials=120)
    for rm in (0.25, 0.50, 2.0):
        add("A", f"A2. FixedTimeRate pkt-burst, Healthy, mon={rm:.2f}x",
            burst_model="fixed_time_rate_pkt", comm_util=0.40, mon_rate_mult=rm, fault_list=[], n_trials=150)
        add("A", f"A2. FixedTimeRate pkt-burst, Uplink 1e-3, mon={rm:.2f}x",
            burst_model="fixed_time_rate_pkt", comm_util=0.40, mon_rate_mult=rm, fault_list=[("up", 0, 0)], n_trials=120)

    # REGIME (b)
    add("B", "B1. Sudden 5x traffic step mid-mon (Healthy)", nonstat_mode="rate_step_5x", comm_util=0.50, fault_list=[], n_trials=150)
    add("B", "B1. Sudden 5x traffic step mid-mon (Uplink 1e-3)", nonstat_mode="rate_step_5x", comm_util=0.50, fault_list=[("up", 0, 0)], n_trials=120)
    add("B", "B2. Sudden +200ppm add-loss step mid-mon (Healthy)", nonstat_mode="loss_step_add", fault_list=[], n_trials=150)
    add("B", "B2. Sudden 5x mult-loss step mid-mon (Healthy)", nonstat_mode="loss_step_mult5x", fault_list=[], n_trials=150)
    add("B", "B3. SquareWave 35ms traffic-only 50% duty (Healthy)", nonstat_mode="sq_wave_35ms_traffic", fault_list=[], n_trials=150)
    add("B", "B3. SquareWave 70ms traffic-only 50% duty (Healthy)", nonstat_mode="sq_wave_70ms_traffic", fault_list=[], n_trials=150)
    add("B", "B3. SquareWave 35ms +300ppm burst 50% duty (Healthy)", nonstat_mode="sq_wave_35ms_loss", fault_list=[], n_trials=150)
    add("B", "B3. SquareWave 70ms +300ppm burst 50% duty (Healthy)", nonstat_mode="sq_wave_70ms_loss", fault_list=[], n_trials=150)
    add("B", "B3. SquareWave 35ms +300ppm burst (Uplink 1e-3)", nonstat_mode="sq_wave_35ms_loss", fault_list=[("up", 0, 0)], n_trials=120)
    add("B", "B4. KILL-TEST: 1/8 sparse +500ppm pulse (Baseline)", nonstat_mode="sparse_pulse_1of8", fault_list=[], n_trials=150)
    add("B", "B4. KILL-TEST: Mid-cycle 2-ep +500ppm spike (Baseline)", nonstat_mode="midcycle_spike", fault_list=[], n_trials=150)

    # REGIME (c)
    add("C", "C1. 20ms ep, settle 5ms, SAI jitter 3ms (Uplink 1e-3)", epoch_ms=20.0, settle_ms=5.0, sai_jitter_ms=3.0, fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C1. 20ms ep, settle 5ms, SAI jitter 8ms (Uplink 1e-3)", epoch_ms=20.0, settle_ms=5.0, sai_jitter_ms=8.0, fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C1. 20ms ep, settle 5ms, SAI jitter 15ms (Uplink 1e-3)", epoch_ms=20.0, settle_ms=5.0, sai_jitter_ms=15.0, fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C1. 20ms ep, settle 5ms, Lognorm(7ms,p95=20) (Uplink)", epoch_ms=20.0, settle_ms=5.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C1. 20ms ep, ASYM SAI (comm 3ms, mon Lognorm20) Healthy", epoch_ms=20.0, settle_ms=5.0, sai_model_comm="half_normal", sai_jitter_comm=3.0, sai_model_mon="lognormal", sai_jitter_mon=(7.0, 0.65), additive_shift=5e-5, fault_list=[], n_trials=150)
    for nc in (4, 6, 8):
        add("C", f"C2. 50ms ep (settle 15ms), Lognorm20, n1={nc} (Uplink)",
            epoch_ms=50.0, settle_ms=15.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), n_cycles_mon=nc, fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C2. 50ms ep (settle 15ms), Lognorm20, n1=6 (Healthy+50p)",
        epoch_ms=50.0, settle_ms=15.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), n_cycles_mon=6, additive_shift=5e-5, fault_list=[], n_trials=120)
    for nc in (3, 4, 6):
        add("C", f"C3. 100ms ep (settle 20ms), Lognorm20, n1={nc} (Uplink)",
            epoch_ms=100.0, settle_ms=20.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), n_cycles_mon=nc, fault_list=[("up", 0, 0)], n_trials=120)
    add("C", "C3. 100ms ep (settle 20ms), Lognorm20, n1=4 (Healthy+50p)",
        epoch_ms=100.0, settle_ms=20.0, sai_model="lognormal", sai_jitter_ms=(7.0, 0.65), n_cycles_mon=4, additive_shift=5e-5, fault_list=[], n_trials=120)

    # REGIME (d)
    d_methods = [
        ("M0: Baseline (c_peer, n1=9)",           dict(stat_method="baseline", n_cycles_mon=9)),
        ("M1: Per-leaf p_rel IUT (n1=9)",         dict(stat_method="per_leaf_rel", n_cycles_mon=9)),
        ("M2: Baseline + n1=12 (2.08s)",          dict(stat_method="baseline", n_cycles_mon=12)),
        ("M3: Hsu-Scheffe df=min + m1>0 (n1=9)",  dict(stat_method="hsu_scheffe", require_m1_pos=True, n_cycles_mon=9)),
        ("M4: Bootstrap-t + m1>0 (n1=9)",         dict(stat_method="bootstrap_t", require_m1_pos=True, n_cycles_mon=9)),
        ("M5: Hsu + Med-IUT guard + m1>0 (n1=9)", dict(stat_method="hsu_med", require_m1_pos=True, n_cycles_mon=9)),
        ("M6: Hsu + Trimmed(5/7) + m1>0 (n1=9)",  dict(stat_method="hsu_trimmed", require_m1_pos=True, n_cycles_mon=9)),
        ("M7: Hsu+Med+SignFlip + m1>0 (n1=10)",   dict(stat_method="hsu_med_sign", require_m1_pos=True, n_cycles_mon=10)),
        ("M8: Hsu+Med+SignFlip + m1>0 (n1=12)",   dict(stat_method="hsu_med_sign", require_m1_pos=True, n_cycles_mon=12)),
    ]
    for mlabel, mkw in d_methods:
        add("D", f"{mlabel} | All-8-Host (Row10)", fault_list=[("host_all", 0)], n_trials=250, **mkw)
        add("D", f"{mlabel} | Uplink 1e-3",        fault_list=[("up", 0, 0)],   n_trials=250, **mkw)
        add("D", f"{mlabel} | 1/8 Sparse +500ppm", nonstat_mode="sparse_pulse_1of8", fault_list=[], n_trials=150, **mkw)
        add("D", f"{mlabel} | SqWave 35ms +300p",  nonstat_mode="sq_wave_35ms_loss", fault_list=[], n_trials=150, **mkw)

    # REGIME (e)
    add("E", "E1. 2 healthy links +30% mult (random bg)", asym_mode="two_links_30pct", fault_list=[], n_trials=150)
    add("E", "E2. 2 healthy links +30% mult (bg=1e-4 -> 1.3e-4)", asym_mode="two_links_30pct_highbg", fault_list=[], n_trials=150)
    add("E", "E3. 2 healthy links +100% mult (random bg)", asym_mode="two_links_100pct", fault_list=[], n_trials=150)
    add("E", "E4. 2 healthy links +100% mult (bg=1e-4 -> 2e-4)", asym_mode="two_links_100pct_highbg", fault_list=[], n_trials=150)
    add("E", "E5. Local Leaf-0 mult 1.9x (random bg)", local_leaf_mult=1.9, fault_list=[], n_trials=150)
    add("E", "E6. Local Leaf-0 mult 3.0x (random bg)", local_leaf_mult=3.0, fault_list=[], n_trials=150)
    add("E", "E7. Local Leaf-0 mult 5.0x (random bg)", local_leaf_mult=5.0, fault_list=[], n_trials=150)
    add("E", "E8. Local Leaf-0 mult 3.0x (high bg=1e-4, S1=100%)", local_leaf_mult=3.0, bg_floor=1e-4, bg_ceil=1e-4, fault_list=[], n_trials=150)
    add("E", "E9. Half-fabric (4/8 leaves) mult 2.5x", asym_mode="half_fabric_mult25", fault_list=[], n_trials=150)
    add("E", "E10. 1 spine +30% mult (random bg)", asym_mode="one_spine_30pct", fault_list=[], n_trials=150)
    add("E", "E11. Global fabric 3.0x + unscaled bg_host=5e-5", mult_shift=3.0, bg_host_fixed=5e-5, fault_list=[], n_trials=150)
    add("E", "E12. Global mult 0.5x + additive +100ppm (c<1!)", mult_shift=0.5, additive_shift=1e-4, fault_list=[], n_trials=150)
    add("E", "E12b. Same (0.5x + 100ppm) WITH m1>0 guard", mult_shift=0.5, additive_shift=1e-4, require_m1_pos=True, fault_list=[], n_trials=150)

    # REGIME (f)
    add("F", "F0a. Healthy control + 4-round peeling (FWER)", max_peel_rounds=4, fault_list=[], n_trials=150)
    add("F", "F0b. Healthy + +50ppm global + 4-round peeling", max_peel_rounds=4, additive_shift=5e-5, fault_list=[], n_trials=150)
    add("F", "F0c. Healthy + 3.0x global + 4-round peeling", max_peel_rounds=4, mult_shift=3.0, fault_list=[], n_trials=150)
    add("F", "F1. 1 Uplink + 4-round peeling (Partial-Null FA)", max_peel_rounds=4, fault_list=[("up", 0, 0)], n_trials=150)
    add("F", "F2a. 2 faults: mixed (up 0->0, dn 2->3), peel=4", max_peel_rounds=4, fault_list=[("up", 0, 0), ("dn", 2, 3)], n_trials=120)
    add("F", "F2b. 2 faults: same-leaf (up 0->0, 0->1), peel=4", max_peel_rounds=4, fault_list=[("up", 0, 0), ("up", 0, 1)], n_trials=120)
    add("F", "F2c. 2 faults: 2 DOWNLINKS (0->1, 2->3), LOO-1", max_peel_rounds=4, loo_k=1, fault_list=[("dn", 0, 1), ("dn", 2, 3)], n_trials=120)
    add("F", "F2d. 2 faults: 2 DOWNLINKS (0->1, 2->3), LOO-2 FIX", max_peel_rounds=4, loo_k=2, fault_list=[("dn", 0, 1), ("dn", 2, 3)], n_trials=120)
    add("F", "F3a. 3 faults: 2 up + 1 dn (0->0, 1->2, dn 3->4)", max_peel_rounds=4, loo_k=1, fault_list=[("up", 0, 0), ("up", 1, 2), ("dn", 3, 4)], n_trials=120)
    add("F", "F3b. 3 faults: 1 up + 2 dn (0->0, dn 1->2, 3->4) LOO-1", max_peel_rounds=4, loo_k=1, fault_list=[("up", 0, 0), ("dn", 1, 2), ("dn", 3, 4)], n_trials=120)
    add("F", "F3c. 3 faults: 1 up + 2 dn, LOO-2 FIX", max_peel_rounds=4, loo_k=2, fault_list=[("up", 0, 0), ("dn", 1, 2), ("dn", 3, 4)], n_trials=120)
    add("F", "F3d. 3 faults: 3 SAME-LEAF uplinks (0->0,1,2)", max_peel_rounds=4, fault_list=[("up", 0, 0), ("up", 0, 1), ("up", 0, 2)], n_trials=120)
    add("F", "F4a. 4 faults: 2 up + 2 dn (LOO-1)", max_peel_rounds=4, loo_k=1, fault_list=[("up", 0, 0), ("up", 1, 1), ("dn", 2, 3), ("dn", 4, 5)], n_trials=120)
    add("F", "F4b. 4 faults: 2 up + 2 dn (LOO-2 FIX)", max_peel_rounds=4, loo_k=2, fault_list=[("up", 0, 0), ("up", 1, 1), ("dn", 2, 3), ("dn", 4, 5)], n_trials=120)
    add("F", "F4c. 4 faults: 3 up + 1 dn across 4 leaves", max_peel_rounds=4, loo_k=2, fault_list=[("up", 0, 0), ("up", 1, 2), ("up", 2, 4), ("dn", 3, 5)], n_trials=120)
    add("F", "F4d. 2 same-leaf uplinks, REUSE stored comm (no re-comm)", max_peel_rounds=4, reuse_comm_on_peel=True, fault_list=[("up", 0, 0), ("up", 0, 1)], n_trials=120)

    return suite


def main():
    t0 = time.time()
    suite = build_suite()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_results.txt")
    print(f"Running {len(suite)} vectorized adversarial scenarios across 16 workers...", flush=True)
    results = []
    done = 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(run_scenario, cfg) for cfg in suite]
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(suite):
                print(f"  Completed {done}/{len(suite)} ({time.time() - t0:.1f}s)", flush=True)

    results.sort(key=lambda r: r["order"])
    by_group = {}
    for r in results:
        by_group.setdefault(r["group"], []).append(r)

    titles = {
        "A": "REGIME (a): FIXED-TIME BURSTS (50us & 200us FADES + FIXED-RATE PKT) AT 0.25x-2.0x",
        "B": "REGIME (b): NON-STATIONARY STEPS, 35ms/70ms SQUARE WAVES & SPARSE PULSE ATTACK",
        "C": "REGIME (c): SEVERE SAI APPLY JITTER > SETTLE + REALISTIC 50ms & 100ms EPOCHS",
        "D": "REGIME (d): FIXING ROW 10 (ALL-8-HOST) & LEFT-SKEW BOMB TRADEOFF",
        "E": "REGIME (e): NON-IDENTICAL BACKGROUND SHIFTS & HONEST NULL BOUNDARY",
        "F": "REGIME (f): MULTI-FAULT SCALING (2, 3, 4 FAULTS) + PEELING FWER & LOO-2",
    }

    lines = []
    for g in ["A", "B", "C", "D", "E", "F"]:
        lines.append("\n" + "=" * 118)
        lines.append(f"  {titles[g]}")
        lines.append("=" * 118)
        lines.append(f"{'Scenario':<58} | {'N':>3} | {'Time':>5} | {'Exact%':>6} | {'Rec%':>6} | {'Hit%':>6} | {'FAR%':>6} | {'S1Tr%':>5} | {'fWF%':>4}")
        lines.append("-" * 118)
        for r in by_group[g]:
            ex_s = "  --  " if r["is_null"] else f"{100*r['exact']:5.1f}%"
            rc_s = "  --  " if r["is_null"] else f"{100*r['recall']:5.1f}%"
            ht_s = "  --  " if r["is_null"] else f"{100*r['hit_frac']:5.1f}%"
            lines.append(
                f"{r['name']:<58} | {r['n_trials']:>3} | {r['dur_s']:4.2f}s | {ex_s:>6} | {rc_s:>6} | {ht_s:>6} | "
                f"{100*r['far']:5.1f}% | {100*r['s1_trig']:4.0f}% | {100*r['false_wf']:3.0f}%"
            )

    lines.append(f"\nTotal audit runtime: {time.time() - t0:.1f}s")
    report = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
