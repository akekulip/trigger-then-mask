"""Canonical System Verification: Trigger-then-Mask (G_{-s} Binary Single-Spine Masking + LOO-2 + M7).

Evaluates the two-stage localization design across 20 verification scenarios and two operating points:
  - Plain pre-installed ECMP groups G_all, G_{-0}, ..., G_{-(S-1)} (eps = 1.00, 0 slots on masked spine),
    requiring zero WCMP weight hardware and eliminating adaptive-spraying weight cancellation.
  - Stage 1: LOO-2 row/column matrix filter + two-sided TX/RX median-host spread gate (0% healthy overhead).
  - Stage 2: Composite M7 test (Hsu-Scheffe df=min(n1-1,n2-1), median-peer contrast, exact 2^{n1} sign-flips,
    Chung-Romano Studentized permutations, and Berger scale-invariant IUT).
  - Operating points:
      * Fast Path / UEC Host-Only (RTX - NACK_trim): 20 ms epochs, n1=10 -> 1.76 s (S=8)
      * Unmodified Stock SONiC flex-counter floor:   100 ms epochs, n1=10 -> 8.80 s (S=8)
  - Covers 16x16 Clos (512 links), weak 0.03%/0.01% faults, 93% congestion at S=8 and S=16,
    sparse 1/8 burst perturbations, 4/8 Rademacher waves, all-host NIC faults, and multi-faults.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from scipy.stats import t as t_dist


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


_SIGN_CACHE = {}
def _get_signs(n1):
    if n1 not in _SIGN_CACHE:
        _SIGN_CACHE[n1] = (((np.arange(1 << n1)[:, None] >> np.arange(n1)) & 1) * 2 - 1).astype(float)
    return _SIGN_CACHE[n1]


def stage1_hsu_p(x_mon, x_comm):
    """Fast Stage-1 passive trigger test (Hsu-Scheffe t; no 2^n1 sign-flip floor on S=8 passive epochs).
    Formal conditional FWER control is enforced strictly by Stage 2 (M7) on fresh cycles!"""
    n1, n2 = len(x_mon), len(x_comm)
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2:
        return 0.5
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-18:
        return 0.0
    t_obs = (m1 - m2) / se
    return float(t_dist.sf(t_obs, df=max(1, min(n1 - 1, n2 - 1))))


def m7_base_p(x_mon, x_comm, rng, p_crit=0.005, require_pos_m1=True):
    n1, n2 = len(x_mon), len(x_comm)
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2 or (require_pos_m1 and m1 <= 0.0):
        return 0.5
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-18:
        return 0.0
    t_obs = (m1 - m2) / se

    # 1. Hsu-Scheffe exact Gaussian Behrens-Fisher: df = min(n1 - 1, n2 - 1)
    p_hsu = float(t_dist.sf(t_obs, df=max(1, min(n1 - 1, n2 - 1))))
    if p_hsu > p_crit:
        return p_hsu

    # 2. Exact 2^n1 Studentized Sign-Flip (kills 50% Rademacher & sparse-burst bombs!)
    d = x_mon - m2
    t_thr = t_obs - max(1e-12, 1e-12 * abs(t_obs))
    if n1 <= 12:
        signs = _get_signs(n1)
        flips = signs * d[None, :]
        fm = flips.mean(axis=1)
        fse = np.sqrt(flips.var(axis=1, ddof=1) / n1 + v2 / n2)
        ft = np.where(fse > 1e-18, fm / np.where(fse > 1e-18, fse, 1.0), np.where(fm > 0, np.inf, -np.inf))
        p_flip = max(1.0 / len(signs), float(np.mean(ft >= t_thr)))
    else:
        signs = rng.choice([-1.0, 1.0], size=(4000, n1))
        flips = signs * d[None, :]
        fm = flips.mean(axis=1)
        fse = np.sqrt(flips.var(axis=1, ddof=1) / n1 + v2 / n2)
        ft = np.where(fse > 1e-18, fm / np.where(fse > 1e-18, fse, 1.0), np.where(fm > 0, np.inf, -np.inf))
        p_flip = (1 + int(np.sum(ft >= t_thr))) / 4001.0
    if p_flip > p_crit:
        return p_flip

    # 3. Chung-Romano Studentized Permutation (exact finite-sample under exchangeability!)
    pooled = np.concatenate([x_mon, x_comm])
    n_tot = n1 + n2
    B = min(6000, max(2000, int(6.0 / max(p_crit, 1e-4))))
    idx = np.argpartition(rng.random((B, n_tot)), n1, axis=1)
    g1, g2 = pooled[idx[:, :n1]], pooled[idx[:, n1:]]
    dm = g1.mean(axis=1) - g2.mean(axis=1)
    sep = np.sqrt(g1.var(axis=1, ddof=1) / n1 + g2.var(axis=1, ddof=1) / n2)
    tp = np.where(sep > 1e-18, dm / np.where(sep > 1e-18, sep, 1.0), np.where(dm > 0, np.inf, -np.inf))
    p_perm = (1 + int(np.sum(tp >= t_thr))) / (B + 1.0)
    return max(p_hsu, p_flip, p_perm)


def m7_iut_p(dm_mean, dc_mean, dm_scale, dc_scale, dm_med, dc_med, rng, p_crit=0.005):
    p1 = m7_base_p(dm_mean, dc_mean, rng, p_crit)
    if p1 > p_crit:
        return p1
    p2 = m7_base_p(dm_scale, dc_scale, rng, p_crit)
    if p2 > p_crit:
        return p2
    p3 = m7_base_p(dm_med, dc_med, rng, p_crit)
    return max(p1, p2, p3)


def simulate_canonical(
    L=8, S=8, H_hosts=8,
    epoch_ms=20.0, settle_ms=5.0, sai_jitter_ms=3.0,
    n_cycles_mon=10, n_cycles_comm=24,
    eps_mask=1.00,           # 1.00 = G_{-s} Binary Single-Spine Masking (0 slots on masked spine!)
    base_util=0.80,
    fault_mode="none",       # none, uplink, downlink, spine, host_single, host_all_adv, two_mixed, three_dn, two_same_leaf
    delta_p=1e-3,
    mean_burst=4.0,
    bg_host_hi=1e-5,
    additive_shift=0.0,
    mult_shift=1.0,
    weight_skew=0.0,         # Optional unknown/dynamic DLB skew on Spine 2 during monitoring
    exog_pulse_frac=0.0,     # e.g. 1/8 sparse +500ppm pulse bomb OR 4/8 Rademacher wave!
    exog_pulse_amp=0.0,
    force_s1_l0=False,
    use_peeling=False,
    loo_k=2,
    n_trials=120,
    seed=31415,
):
    rng = np.random.default_rng(seed)
    eff_epoch_s = (epoch_ms - settle_ms) / 1000.0
    cap_per_ep = int(12_500_000 * eff_epoch_s)
    alpha_s1 = 0.05
    alpha_s2 = 0.05
    eps_div = 1e-9

    def build_ecmp_groups(drained_spines):
        avail = [s for s in range(S) if s not in drained_spines]
        k = len(avail)
        w_all = np.zeros(S)
        w_all[avail] = 1.0 / k
        w_mask = np.zeros((S, S))
        if k >= 2:
            pb = eps_mask / (k - 1)
            for s in avail:
                w = np.zeros(S)
                for j in avail:
                    w[j] = ((1.0 - eps_mask) / k) if j == s else ((1.0 + pb) / k)
                w_mask[s] = w
        return avail, w_all, w_mask

    exact_id = hit_id = any_fa = s1_trig = 0
    for _ in range(n_trials):
        bg_up = 10.0 ** rng.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** rng.uniform(-6, -4, size=(S, L))
        bg_host = 10.0 ** rng.uniform(-6, math.log10(bg_host_hi), size=(L, H_hosts))

        def run_block(n_cyc, is_mon, active_mask, drained_up=None, drained_dn=None):
            drained_up = drained_up or set()
            drained_dn = drained_dn or set()
            avail_list = []
            W_all_leaf = np.zeros((L, S))
            W_mask_leaf = np.zeros((L, S, S))
            for u in range(L):
                du = {s for (lu, s) in drained_up if lu == u}
                av, wa, wm = build_ecmp_groups(du)
                avail_list.append(av); W_all_leaf[u] = wa; W_mask_leaf[u] = wm
            max_k = max(len(av) for av in avail_list)
            sched = np.full((L, n_cyc, max_k), -1, dtype=int)
            for u in range(L):
                av = avail_list[u]
                for c in range(n_cyc):
                    perm = rng.permutation(av)
                    sched[u, c, :len(av)] = perm
                    if len(av) < max_k:
                        sched[u, c, len(av):] = perm[0]

            p_up, p_dn, p_host = bg_up.copy(), bg_dn.copy(), bg_host.copy()
            if is_mon:
                if mult_shift != 1.0:
                    p_up *= mult_shift; p_dn *= mult_shift
                if additive_shift > 0:
                    p_up += additive_shift
                if fault_mode == "uplink": p_up[0, 0] += delta_p
                elif fault_mode == "downlink": p_dn[0, 1] += delta_p
                elif fault_mode == "spine": p_up[:, 0] += delta_p; p_dn[0, :] += delta_p
                elif fault_mode == "host_single": p_host[0, 0] += delta_p
                elif fault_mode == "host_all_adv": p_host[0, :] += delta_p
                elif fault_mode == "two_mixed": p_up[0, 0] += delta_p; p_dn[2, 3] += delta_p
                elif fault_mode == "three_dn": p_dn[0, 1] += delta_p; p_dn[2, 3] += delta_p; p_dn[4, 5] += delta_p
                elif fault_mode == "two_same_leaf": p_up[0, 0] += delta_p; p_up[0, 1] += delta_p
            for (sd, dd) in drained_dn:
                p_dn[sd, dd] = bg_dn[sd, dd] * (mult_shift if is_mon else 1.0)

            pair_rate = np.zeros((L, L, n_cyc, max_k))
            host_tx = np.zeros((L, H_hosts, n_cyc, max_k))
            host_rx = np.zeros((L, H_hosts, n_cyc, max_k))
            prev_s = np.full(L, -1)
            off_diag = ~np.eye(L, dtype=bool)
            n_pulse_slots = int(round(exog_pulse_frac * max_k))

            for c in range(n_cyc):
                for k in range(max_k):
                    vol = rng.uniform(0.55, 1.30)
                    leaf_off = int(S * cap_per_ep * base_util * vol)
                    pair_off = max(1, leaf_off // (L - 1))
                    host_off = max(1, leaf_off // H_hosts)

                    w_eff = np.zeros((L, S))
                    for u in range(L):
                        if not active_mask[u]:
                            w = W_all_leaf[u].copy()
                        else:
                            s_cur = sched[u, c, k]
                            lag = max(0.0, rng.normal(0.0, sai_jitter_ms))
                            bleed = min(1.0, max(0.0, (lag - settle_ms) / max(epoch_ms - settle_ms, 1.0)))
                            if prev_s[u] >= 0 and bleed > 0:
                                w = (1.0 - bleed) * W_mask_leaf[u, s_cur] + bleed * W_mask_leaf[u, prev_s[u]]
                            else:
                                w = W_mask_leaf[u, s_cur].copy()
                            prev_s[u] = s_cur
                        if is_mon and weight_skew > 0.0 and w[2 % S] > 0.0:
                            w = w.copy()
                            w[2 % S] *= (1.0 - weight_skew)
                            w /= w.sum()
                        w_eff[u] = w

                    ps_pkts = np.zeros((L, L, S), dtype=np.int64)
                    for u in range(L):
                        dr = rng.multinomial(pair_off, w_eff[u], size=L)
                        dr[u] = 0
                        ps_pkts[u] = dr
                    up_load = ps_pkts.sum(axis=1)
                    dn_load = ps_pkts.sum(axis=0).T
                    up_cd = queue_congestion_vec(rng, up_load, cap_per_ep)
                    dn_cd = queue_congestion_vec(rng, dn_load, cap_per_ep)
                    up_cr = np.divide(up_cd, up_load, out=np.zeros_like(up_load, dtype=float), where=up_load > 0)
                    dn_cr = np.divide(dn_cd, dn_load, out=np.zeros_like(dn_load, dtype=float), where=dn_load > 0)

                    exog_add = (exog_pulse_amp if (is_mon and n_pulse_slots > 0 and k < n_pulse_slots) else 0.0)
                    p_path = p_up[:, None, :] + p_dn.T[None, :, :] + exog_add
                    y_sil = draw_burst_losses_vec(rng, ps_pkts, p_path, mean_burst).sum(axis=2)
                    c_path = up_cr[:, None, :] + dn_cr.T[None, :, :]
                    tot_c = (ps_pkts * c_path).sum(axis=2)
                    y_err = np.where(tot_c > 0, rng.normal(0.0, np.sqrt(np.maximum(tot_c, 0.0)) * 0.1), 0.0).astype(np.int64)

                    y_htx = draw_burst_losses_vec(rng, np.full((L, H_hosts), host_off), p_host, mean_burst)
                    y_hrx = draw_burst_losses_vec(rng, np.full((L, H_hosts), host_off), p_host, mean_burst)
                    l_tx_f = np.maximum(0, (y_sil + y_err).sum(axis=1)) / float(pair_off * (L - 1))
                    l_rx_f = np.maximum(0, (y_sil + y_err).sum(axis=0)) / float(pair_off * (L - 1))
                    host_tx[:, :, c, k] = l_tx_f[:, None] + y_htx / float(host_off)
                    host_rx[:, :, c, k] = l_rx_f[:, None] + y_hrx / float(host_off)
                    l_htx = y_htx.sum(axis=1) / float(host_off * H_hosts)
                    l_hrx = y_hrx.sum(axis=1) / float(host_off * H_hosts)
                    y_hp = np.where(off_diag, np.round(pair_off * (l_htx[:, None] + l_hrx[None, :])).astype(np.int64), 0)
                    pair_rate[:, :, c, k] = np.maximum(0, y_sil + y_hp + y_err) / float(pair_off)
            return sched, pair_rate, host_tx, host_rx, avail_list

        def run_pass(drained_up, drained_dn, alpha_p=alpha_s2):
            if force_s1_l0:
                trig_src, trig_dst, whole_fabric = [0], [], False
            else:
                _, pr_pc, htx_pc, hrx_pc, _ = run_block(max(2, 24 // S), False, np.zeros(L, dtype=bool), drained_up, drained_dn)
                _, pr_pm, htx_pm, hrx_pm, _ = run_block(1, True, np.zeros(L, dtype=bool), drained_up, drained_dn)
                pc_f, pm_f = pr_pc.reshape(L, L, -1), pr_pm.reshape(L, L, -1)
                htx_c, htx_m = htx_pc.reshape(L, H_hosts, -1), htx_pm.reshape(L, H_hosts, -1)
                hrx_c, hrx_m = hrx_pc.reshape(L, H_hosts, -1), hrx_pm.reshape(L, H_hosts, -1)
                E = pm_f.mean(axis=2) - pc_f.mean(axis=2)
                np.fill_diagonal(E, -1e9)
                pc_s1 = alpha_s1 / (2 * L)
                trig_src, trig_dst = [], []
                for u in range(L):
                    cols = sorted([d for d in range(L) if d != u], key=lambda d: E[u, d])
                    loo = cols[:-loo_k] if len(cols) > loo_k else cols[:1]
                    if stage1_hsu_p(pm_f[u, loo].mean(axis=0), pc_f[u, loo].mean(axis=0)) <= pc_s1:
                        if stage1_hsu_p(np.median(htx_m[u], axis=0), np.median(htx_c[u], axis=0)) <= 0.05:
                            trig_src.append(u)
                whole_fabric = len(trig_src) >= L - 1
                if not whole_fabric:
                    for d in range(L):
                        rows = sorted([u for u in range(L) if u != d], key=lambda u: E[u, d])
                        loo = rows[:-loo_k] if len(rows) > loo_k else rows[:1]
                        if stage1_hsu_p(pm_f[loo, d].mean(axis=0), pc_f[loo, d].mean(axis=0)) <= pc_s1:
                            if stage1_hsu_p(np.median(hrx_m[d], axis=0), np.median(hrx_c[d], axis=0)) <= 0.05:
                                trig_dst.append(d)
                if not trig_src and not trig_dst and not whole_fabric:
                    return False, [], [], []

            am = np.zeros(L, dtype=bool)
            if whole_fabric or trig_dst: am[:] = True
            else:
                for u in trig_src: am[u] = True
            sc_c, pr_c, _, _, av_c = run_block(n_cycles_comm, False, am, drained_up, drained_dn)
            sc_m, pr_m, _, _, av_m = run_block(n_cycles_mon, True, am, drained_up, drained_dn)

            f_up, f_dn, f_sp = [], [], []
            if whole_fabric:
                pc_sp = alpha_p / S
                for s in range(S):
                    dca, dcr, dcd = [], [], []
                    for c in range(n_cycles_comm):
                        va, vd, vb = [], [], []
                        for u in range(L):
                            ku = len(av_c[u]); r = pr_c[u, np.arange(L) != u, c, :ku].mean(axis=0)
                            off, on = r[sc_c[u, c, :ku] != s], r[sc_c[u, c, :ku] == s]
                            va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                        dca.append(np.mean(va)); dcd.append(np.mean(vd)); dcr.append(np.mean(va) / (np.mean(vb) + eps_div))
                    dma, dmr, dmd = [], [], []
                    for c in range(n_cycles_mon):
                        va, vd, vb = [], [], []
                        for u in range(L):
                            ku = len(av_m[u]); r = pr_m[u, np.arange(L) != u, c, :ku].mean(axis=0)
                            off, on = r[sc_m[u, c, :ku] != s], r[sc_m[u, c, :ku] == s]
                            va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                        dma.append(np.mean(va)); dmd.append(np.mean(vd)); dmr.append(np.mean(va) / (np.mean(vb) + eps_div))
                    if m7_iut_p(np.array(dma), np.array(dca), np.array(dmr), np.array(dcr), np.array(dmd), np.array(dcd), rng, pc_sp) <= pc_sp:
                        f_sp.append(s)
            else:
                cp_c, cp_m = [], []
                for pu in range(L):
                    if pu in trig_src: continue
                    for pd in range(L):
                        if pd == pu or pd in trig_dst: continue
                        cp_c.append(pr_c[pu, pd].mean()); cp_m.append(pr_m[pu, pd].mean())
                c_peer = max(1.0, float(np.mean(cp_m)) / (float(np.mean(cp_c)) + eps_div)) if cp_c else 1.0
                pc_s2 = alpha_p / max(1, sum(len(av_m[u]) for u in trig_src) + S * len(trig_dst))
                for u in trig_src:
                    ku = len(av_m[u])
                    cd = [d for d in range(L) if d != u and d not in trig_dst] or [d for d in range(L) if d != u]
                    rc_u, rm_u = pr_c[u, cd, :, :ku].mean(axis=0), pr_m[u, cd, :, :ku].mean(axis=0)
                    for s in av_m[u]:
                        dca = np.array([rc_u[c, sc_c[u, c, :ku] != s].mean() - rc_u[c, sc_c[u, c, :ku] == s][0] for c in range(n_cycles_comm)])
                        dma = np.array([rm_u[c, sc_m[u, c, :ku] != s].mean() - rm_u[c, sc_m[u, c, :ku] == s][0] for c in range(n_cycles_mon)])
                        dcd = np.array([np.median(rc_u[c, sc_c[u, c, :ku] != s]) - rc_u[c, sc_c[u, c, :ku] == s][0] for c in range(n_cycles_comm)])
                        dmd = np.array([np.median(rm_u[c, sc_m[u, c, :ku] != s]) - rm_u[c, sc_m[u, c, :ku] == s][0] for c in range(n_cycles_mon)])
                        if m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                            f_up.append((u, s))
                for d in trig_dst:
                    cu = [u for u in range(L) if u != d and u not in trig_src] or [u for u in range(L) if u != d]
                    for s in range(S):
                        cu_s = [u for u in cu if s in av_m[u]]
                        if not cu_s: continue
                        dca = np.array([np.mean([pr_c[u, d, c, :len(av_c[u])][sc_c[u, c, :len(av_c[u])] != s].mean() - pr_c[u, d, c, :len(av_c[u])][sc_c[u, c, :len(av_c[u])] == s][0] for u in cu_s]) for c in range(n_cycles_comm)])
                        dma = np.array([np.mean([pr_m[u, d, c, :len(av_m[u])][sc_m[u, c, :len(av_m[u])] != s].mean() - pr_m[u, d, c, :len(av_m[u])][sc_m[u, c, :len(av_m[u])] == s][0] for u in cu_s]) for c in range(n_cycles_mon)])
                        dcd = np.array([np.mean([np.median(pr_c[u, d, c, :len(av_c[u])][sc_c[u, c, :len(av_c[u])] != s]) - pr_c[u, d, c, :len(av_c[u])][sc_c[u, c, :len(av_c[u])] == s][0] for u in cu_s]) for c in range(n_cycles_comm)])
                        dmd = np.array([np.mean([np.median(pr_m[u, d, c, :len(av_m[u])][sc_m[u, c, :len(av_m[u])] != s]) - pr_m[u, d, c, :len(av_m[u])][sc_m[u, c, :len(av_m[u])] == s][0] for u in cu_s]) for c in range(n_cycles_mon)])
                        if m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                            f_dn.append((s, d))
            return True, f_up, f_dn, f_sp

        ap1 = alpha_s2 / 2.0 if use_peeling else alpha_s2
        t1, f_up, f_dn, f_sp = run_pass(set(), set(), ap1)
        if t1: s1_trig += 1
        fl_up, fl_dn, fl_sp = list(f_up), list(f_dn), list(f_sp)
        if use_peeling and (fl_up or fl_dn) and not fl_sp:
            _, f_up2, f_dn2, f_sp2 = run_pass(set(fl_up), set(fl_dn), alpha_s2 / 2.0)
            for x in f_up2:
                if x not in fl_up: fl_up.append(x)
            for x in f_dn2:
                if x not in fl_dn: fl_dn.append(x)
            for x in f_sp2:
                if x not in fl_sp: fl_sp.append(x)

        if fault_mode == "none":
            if fl_up or fl_dn or fl_sp: any_fa += 1
        elif fault_mode in ("host_single", "host_all_adv"):
            if not fl_up and not fl_dn and not fl_sp: exact_id += 1; hit_id += 1
            else: any_fa += 1
        elif fault_mode == "uplink":
            if fl_up == [(0, 0)] and not fl_dn and not fl_sp: exact_id += 1
            if (0, 0) in fl_up: hit_id += 1
            if any(x != (0, 0) for x in fl_up) or fl_dn or fl_sp: any_fa += 1
        elif fault_mode == "downlink":
            if fl_dn == [(0, 1)] and not fl_up and not fl_sp: exact_id += 1
            if (0, 1) in fl_dn: hit_id += 1
            if any(x != (0, 1) for x in fl_dn) or fl_up or fl_sp: any_fa += 1
        elif fault_mode == "spine":
            if fl_sp == [0]: exact_id += 1; hit_id += 1
            if any(x != 0 for x in fl_sp): any_fa += 1
        elif fault_mode == "two_mixed":
            if set(fl_up) == {(0, 0)} and set(fl_dn) == {(2, 3)} and not fl_sp: exact_id += 1
            if (0, 0) in fl_up and (2, 3) in fl_dn: hit_id += 1
        elif fault_mode == "three_dn":
            if set(fl_dn) == {(0, 1), (2, 3), (4, 5)} and not fl_up and not fl_sp: exact_id += 1
            if {(0, 1), (2, 3), (4, 5)}.issubset(set(fl_dn)): hit_id += 1
        elif fault_mode == "two_same_leaf":
            if set(fl_up) == {(0, 0), (0, 1)} and not fl_dn and not fl_sp: exact_id += 1
            if {(0, 0), (0, 1)}.issubset(set(fl_up)): hit_id += 1

    dur_s = (n_cycles_mon * S + S) * epoch_ms / 1000.0
    return dur_s, exact_id / n_trials, hit_id / n_trials, any_fa / n_trials


def _run_one_task(item):
    idx, name, kw = item
    kw2 = dict(kw)
    kw2.setdefault("seed", 31415 + idx * 1009)
    dur, ex, hit, far = simulate_canonical(**kw2)
    return idx, name, dur, ex, hit, far


if __name__ == "__main__":
    print("=== FINAL CANONICAL VERIFICATION: TRIGGER-THEN-MASK (G_{-s} + LOO-2 + M7) ===", flush=True)
    tests = [
        # Fast Path (20ms epochs, 1.76s — Direct-SAI or UEC Host RTX-NACK!)
        ("1.  Healthy control [20ms]",                         dict(fault_mode="none")),
        ("2.  Global ADD +50ppm [20ms]",                       dict(fault_mode="none", additive_shift=5e-5)),
        ("3.  Global MULT 1.9x [20ms]",                        dict(fault_mode="none", mult_shift=1.9)),
        ("4.  Global MULT 3.0x + unscaled host 5e-5 [20ms]",   dict(fault_mode="none", mult_shift=3.0, bg_host_hi=5e-5)),
        ("5.  Forced-S2 1/8 sparse +500ppm bomb [20ms]",       dict(fault_mode="none", exog_pulse_frac=0.125, exog_pulse_amp=5e-4, force_s1_l0=True)),
        ("6.  Forced-S2 4/8 Rademacher wave bomb [20ms]",      dict(fault_mode="none", exog_pulse_frac=0.50, exog_pulse_amp=5e-4, force_s1_l0=True)),
        ("7.  HOST NIC 1-of-8 (0.1%) [20ms]",                  dict(fault_mode="host_single", delta_p=1e-3)),
        ("8.  ADVERSARIAL ALL-8-HOST (no spread!) [20ms]",     dict(fault_mode="host_all_adv", delta_p=1e-3, n_trials=200)),
        ("9.  Single UPLINK 0->0 (0.1%) [20ms]",               dict(fault_mode="uplink", delta_p=1e-3)),
        ("10. Weak UPLINK 0->0 (0.03%) [20ms]",                dict(fault_mode="uplink", delta_p=3e-4)),
        ("11. Ultra-Weak UPLINK 0->0 (0.01% = 1e-4!) [100ms]", dict(fault_mode="uplink", delta_p=1e-4, epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=5.0, n_cycles_mon=10)),
        ("12. Single UPLINK 0->0 (0.1%) [Stock SONiC 100ms]",  dict(fault_mode="uplink", delta_p=1e-3, epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=5.0, n_cycles_mon=10)),
        ("13. Single DOWNLINK 0->1 (0.1%) [20ms]",             dict(fault_mode="downlink", delta_p=1e-3)),
        ("14. Internal SPINE 0 (0.1%) [20ms]",                 dict(fault_mode="spine", delta_p=1e-3)),
        ("15. TWO MIXED (0->0 + 2->3) [20ms, single pass]",    dict(fault_mode="two_mixed", delta_p=1e-3)),
        ("16. THREE DOWNLINKS (LOO-2!) [20ms, single pass]",   dict(fault_mode="three_dn", delta_p=1e-3)),
        ("17. TWO SAME-LEAF (0->0 + 0->1) [20ms, peeling]",    dict(fault_mode="two_same_leaf", delta_p=1e-3, use_peeling=True)),
        ("18. CONGESTION 93% load S=8 + ifOutDiscards [20ms]", dict(fault_mode="uplink", delta_p=1e-3, base_util=0.93)),
        ("19. CONGESTION 93% load S=16 + ifOutDiscards [20ms]",dict(L=16, S=16, fault_mode="uplink", delta_p=1e-3, base_util=0.93, n_cycles_mon=10, n_cycles_comm=20, n_trials=60)),
        ("20. SCALE 16x16 Clos (512 links!), Uplink 0.1%",     dict(L=16, S=16, fault_mode="uplink", delta_p=1e-3, n_cycles_mon=10, n_cycles_comm=20, n_trials=60)),
    ]
    print(f"{'Scenario':<54} | {'Time':>5} | {'Exact%':>7} | {'Hit%':>6} | {'FAR%':>6}", flush=True)
    print("-" * 90, flush=True)
    items = [(i, n, kw) for i, (n, kw) in enumerate(tests)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = sorted(ex.map(_run_one_task, items), key=lambda x: x[0])
    for _, name, dur, ex_r, hit, far in results:
        print(f"{name:<54} | {dur:>4.2f}s | {100*ex_r:>6.1f}% | {100*hit:>5.1f}% | {100*far:>5.1f}%", flush=True)
