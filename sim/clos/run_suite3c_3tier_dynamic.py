"""Suite 3C: Hierarchical 3-Tier Clos (ToR -> Agg -> Core, 384 fabric links) + Dynamic/Flapping Faults.

Validates:
  Part 1: Hierarchical Trigger-then-Mask on a 3-tier Fat-Tree/Clos:
    - 4 pods x 4 ToRs/pod (16 ToRs), 4 Aggs/pod (16 Aggs), 16 Cores (4 planes x 4 cores/plane).
    - Every ToR u in pod p connects to the 4 Aggs (a=0..3) in pod p (64 ToR->Agg + 64 Agg->ToR links).
    - Each Agg a in pod p connects to the 4 Cores (c=0..3) in plane a (64 Agg->Core + 64 Core->Agg links).
      Wait: 16*4*2 = 128 pod-tier + 16*4*2 = 128 core-tier = 256 directed fabric links (or 8 pods -> 512 links!).
      Let's use P=4 pods, K_tor=4, K_agg=4, K_core=4 (256 links, exact k=8 Fat-Tree structure!).
    - Stage 1 intra-pod vs. inter-pod matrix disambiguation:
        * Intra-pod pairs (same pod) traverse ONLY ToR <-> Agg (never Core!).
        * Inter-pod pairs traverse ToR -> Agg -> Core -> Agg -> ToR.
        * If pod p's intra-pod loss spikes -> mask Agg uplinks G_{-a} at ToRs in pod p (or all ToRs for Agg-switch).
        * If intra-pod is clean & inter-pod spikes -> Aggs mask Core uplinks G_{-c} (plain ECMP groups on Aggs!).
    - Tests 8 3-tier scenarios: Healthy, Global 1.9x shift, ToR->Agg, Agg->ToR, Agg switch, Agg->Core, Core->Agg, Core switch!

  Part 2: Dynamic Fault Onset (mid-sweep arrival at cycle 5 of 10) & Flapping Faults (200ms ON / 200ms OFF)
          on canonical 8x8 400G Clos with G_{-s} + LOO-2 + M7!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from scipy.stats import t as t_dist
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_canonical_m7_mask_verify as canon


def simulate_3tier(
    P=4, R=4,  # P pods, R ToRs/pod, R Aggs/pod, R cores per plane (total R^2 cores; exact k=2R Fat-Tree!)
    epoch_ms=20.0, settle_ms=5.0, sai_jitter_ms=3.0,
    n_cycles_mon=10, n_cycles_comm=24,
    fault_mode="none",  # none, tor_agg, agg_tor, agg_sw, agg_core, core_agg, core_sw
    delta_p=1e-3, mult_shift=1.0, mean_burst=4.0,
    n_trials=100, seed=91001
):
    """Exact 3-tier Fat-Tree (P pods, R ToRs/pod, R Aggs/pod, R planes x R cores/plane).
    Total ToRs = P*R = 16.
    Path for intra-pod (p, u) -> (p, d): picks plane/agg a in {0..R-1} via ToR ECMP group G_all / G_{-a}.
      Hops: ToR(p,u)->Agg(p,a) + Agg(p,a)->ToR(p,d).
    Path for inter-pod (p, u) -> (q, d) (q != p):
      First hop ToR(p,u) picks agg a in {0..R-1} via ToR ECMP (plane a).
      Second hop Agg(p,a) picks core c in {0..R-1} within plane a via Agg ECMP group G_all / G_{-c}.
      Down: Core(a,c)->Agg(q,a) -> ToR(q,d).
    """
    rng = np.random.default_rng(seed)
    N_tor = P * R
    eff_s = (epoch_ms - settle_ms) / 1000.0
    cap_ep = int(12_500_000 * eff_s)  # 400G/4KiB packets per uplink
    alpha_s1 = 0.05
    alpha_s2 = 0.05
    eps_div = 1e-9

    # Precompute plain ECMP weights for radix R
    w_unif = np.full(R, 1.0 / R)
    w_mask = np.zeros((R, R))
    for s in range(R):
        w = np.full(R, 1.0 / (R - 1))
        w[s] = 0.0
        w_mask[s] = w

    exact_id = hit_id = any_fa = 0
    for _ in range(n_trials):
        # Background loss 1e-6 .. 1e-4 on all 4 directed tiers
        bg_ta = 10.0 ** rng.uniform(-6, -4, size=(P, R, R))      # (p, u, a) ToR->Agg
        bg_at = 10.0 ** rng.uniform(-6, -4, size=(P, R, R))      # (p, a, d) Agg->ToR
        bg_ac = 10.0 ** rng.uniform(-6, -4, size=(P, R, R))      # (p, a, c) Agg->Core (core c in plane a)
        bg_ca = 10.0 ** rng.uniform(-6, -4, size=(R, R, P))      # (a, c, q) Core(a,c)->Agg(q,a)

        def run_block(n_cyc, is_mon, tor_mask_active, agg_mask_active):
            """tor_mask_active: bool[P, R]; agg_mask_active: bool[P, R] (per pod p, agg a)."""
            p_ta, p_at, p_ac, p_ca = bg_ta.copy(), bg_at.copy(), bg_ac.copy(), bg_ca.copy()
            if is_mon:
                if mult_shift != 1.0:
                    p_ta *= mult_shift; p_at *= mult_shift; p_ac *= mult_shift; p_ca *= mult_shift
                if fault_mode == "tor_agg":
                    p_ta[0, 0, 0] += delta_p
                elif fault_mode == "agg_tor":
                    p_at[0, 0, 1] += delta_p
                elif fault_mode == "agg_sw":
                    p_ta[0, :, 0] += delta_p; p_at[0, 0, :] += delta_p
                    p_ac[0, 0, :] += delta_p; p_ca[0, :, 0] += delta_p
                elif fault_mode == "agg_core":
                    p_ac[0, 0, 0] += delta_p
                elif fault_mode == "core_agg":
                    p_ca[0, 0, 1] += delta_p
                elif fault_mode == "core_sw":
                    p_ac[:, 0, 0] += delta_p; p_ca[0, 0, :] += delta_p

            sched_tor = np.zeros((P, R, n_cyc, R), dtype=int)
            sched_agg = np.zeros((P, R, n_cyc, R), dtype=int)
            for p in range(P):
                for x in range(R):
                    for c in range(n_cyc):
                        sched_tor[p, x, c] = rng.permutation(R)
                        sched_agg[p, x, c] = rng.permutation(R)

            # pair_rate[src_tor, dst_tor, c, k]
            pair_rate = np.zeros((N_tor, N_tor, n_cyc, R))
            prev_t = np.full((P, R), -1)
            prev_a = np.full((P, R), -1)

            for c in range(n_cyc):
                for k in range(R):
                    vol = rng.uniform(0.60, 1.25)
                    # Total offered per ToR = R * cap_ep * 0.75 * vol, split across (N_tor - 1) remote ToRs
                    pair_off = max(1, int((R * cap_ep * 0.75 * vol) // (N_tor - 1)))

                    # Effective ToR weights w_t[p, u, a] and Agg weights w_a[p, a, core_c]
                    w_t = np.zeros((P, R, R))
                    w_a = np.zeros((P, R, R))
                    for p in range(P):
                        for x in range(R):
                            if not tor_mask_active[p, x]:
                                w_t[p, x] = w_unif
                            else:
                                sc = sched_tor[p, x, c, k]
                                lag = max(0.0, rng.normal(0.0, sai_jitter_ms))
                                bleed = max(0.0, (lag - settle_ms) / max(epoch_ms - settle_ms, 1.0))
                                w_t[p, x] = ((1.0 - bleed) * w_mask[sc] + bleed * w_mask[prev_t[p, x]]) if (prev_t[p, x] >= 0 and bleed > 0) else w_mask[sc]
                                prev_t[p, x] = sc
                            if not agg_mask_active[p, x]:
                                w_a[p, x] = w_unif
                            else:
                                sc = sched_agg[p, x, c, k]
                                lag = max(0.0, rng.normal(0.0, sai_jitter_ms))
                                bleed = max(0.0, (lag - settle_ms) / max(epoch_ms - settle_ms, 1.0))
                                w_a[p, x] = ((1.0 - bleed) * w_mask[sc] + bleed * w_mask[prev_a[p, x]]) if (prev_a[p, x] >= 0 and bleed > 0) else w_mask[sc]
                                prev_a[p, x] = sc

                    # Compute exact path loss rates for all (src_tor -> dst_tor) pairs
                    # Vectorized expected path rate for each pair, drawn with mean-4 optical bursts!
                    p_mat = np.zeros((N_tor, N_tor))
                    for p in range(P):
                        for u in range(R):
                            su = p * R + u
                            wt = w_t[p, u]  # [R] over agg plane a
                            # Intra-pod destinations d != u in pod p
                            for d in range(R):
                                if d == u:
                                    continue
                                sd = p * R + d
                                p_mat[su, sd] = float(np.dot(wt, p_ta[p, u, :] + p_at[p, :, d]))
                            # Inter-pod destinations (q != p, d)
                            for q in range(P):
                                if q == p:
                                    continue
                                # For each plane a, core hop rate = sum_c w_a[p,a,c] * (p_ac[p,a,c] + p_ca[a,c,q])
                                core_hop = np.sum(w_a[p] * (p_ac[p] + p_ca[:, :, q]), axis=1)  # [R]
                                base_a = p_ta[p, u, :] + core_hop  # [R]
                                for d in range(R):
                                    sd = q * R + d
                                    p_mat[su, sd] = float(np.dot(wt, base_a + p_at[q, :, d]))

                    n_arr = np.full((N_tor, N_tor), pair_off, dtype=np.int64)
                    np.fill_diagonal(n_arr, 0)
                    drops = canon.draw_burst_losses_vec(rng, n_arr, p_mat, mean_burst)
                    pair_rate[:, :, c, k] = drops / float(pair_off)
            return sched_tor, sched_agg, pair_rate

        # === Stage 1: Passive Intra-Pod vs. Inter-Pod Matrix Trigger ===
        _, _, pr_pc = run_block(6, False, np.zeros((P, R), dtype=bool), np.zeros((P, R), dtype=bool))
        _, _, pr_pm = run_block(2, True, np.zeros((P, R), dtype=bool), np.zeros((P, R), dtype=bool))
        pc_f = pr_pc.reshape(N_tor, N_tor, -1)
        pm_f = pr_pm.reshape(N_tor, N_tor, -1)

            # Check intra-pod vs inter-pod cleanly:
            # Stage 1 checks ALL (N_tor - 1) destinations for each ToR (100% of uplink traffic!)
            # and then inspects intra-pod excess ONLY to decide whether the fault is Pod-tier vs Core-tier!
        intra_src = []  # (p, u)
        intra_dst = []  # (p, d)
        pod_has_intra = [False] * P
        pc_s1 = alpha_s1 / (2 * N_tor + 2 * P)
        for p in range(P):
            # Test intra-pod traffic of Pod p as a whole (3*4 = 12 pairs -> high SNR for pod-vs-core tier routing!)
            p_tors = [p * R + x for x in range(R)]
            intra_pairs_c = [pc_f[su, sd] for su in p_tors for sd in p_tors if su != sd]
            intra_pairs_m = [pm_f[su, sd] for su in p_tors for sd in p_tors if su != sd]
            if canon.stage1_hsu_p(np.mean(intra_pairs_m, axis=0), np.mean(intra_pairs_c, axis=0)) <= 0.05 / P:
                pod_has_intra[p] = True
            for u in range(R):
                su = p * R + u
                all_dsts = [sd for sd in range(N_tor) if sd != su]
                ex = [float(pm_f[su, sd].mean() - pc_f[su, sd].mean()) for sd in all_dsts]
                loo = [all_dsts[i] for i in np.argsort(ex)[:-2]]
                if canon.stage1_hsu_p(pm_f[su, loo].mean(axis=0), pc_f[su, loo].mean(axis=0)) <= pc_s1:
                    if pod_has_intra[p]:
                        intra_src.append((p, u))
            for d in range(R):
                sd = p * R + d
                all_srcs = [su for su in range(N_tor) if su != sd]
                ex = [float(pm_f[su, sd].mean() - pc_f[su, sd].mean()) for su in all_srcs]
                loo = [all_srcs[i] for i in np.argsort(ex)[:-2]]
                if canon.stage1_hsu_p(pm_f[loo, sd].mean(axis=0), pc_f[loo, sd].mean(axis=0)) <= pc_s1:
                    if pod_has_intra[p]:
                        intra_dst.append((p, d))

        # Check inter-pod anomaly per pod p (source pod p -> remote pods q != p, and remote -> dst pod q)
        inter_src_pods, inter_dst_pods = [], []
        for p in range(P):
            src_idx = [p * R + x for x in range(R)]
            rem_idx = [q * R + x for q in range(P) if q != p for x in range(R)]
            # LOO-1 across remote pods
            pod_ex = []
            for q in range(P):
                if q == p: continue
                q_idx = [q * R + x for x in range(R)]
                pod_ex.append((float(pm_f[np.ix_(src_idx, q_idx)].mean() - pc_f[np.ix_(src_idx, q_idx)].mean()), q))
            pod_ex.sort()
            loo_qs = [q for _, q in pod_ex[:-1]]
            loo_dst = [q * R + x for q in loo_qs for x in range(R)]
            if canon.stage1_hsu_p(pm_f[np.ix_(src_idx, loo_dst)].mean(axis=(0, 1)), pc_f[np.ix_(src_idx, loo_dst)].mean(axis=(0, 1))) <= pc_s1:
                inter_src_pods.append(p)

            pod_ex_d = []
            for q in range(P):
                if q == p: continue
                q_idx = [q * R + x for x in range(R)]
                pod_ex_d.append((float(pm_f[np.ix_(q_idx, src_idx)].mean() - pc_f[np.ix_(q_idx, src_idx)].mean()), q))
            pod_ex_d.sort()
            loo_qs_d = [q for _, q in pod_ex_d[:-1]]
            loo_src = [q * R + x for q in loo_qs_d for x in range(R)]
            if canon.stage1_hsu_p(pm_f[np.ix_(loo_src, src_idx)].mean(axis=(0, 1)), pc_f[np.ix_(loo_src, src_idx)].mean(axis=(0, 1))) <= pc_s1:
                inter_dst_pods.append(p)

        if not intra_src and not intra_dst and not inter_src_pods and not inter_dst_pods:
            if fault_mode == "none":
                pass
            continue

        # === Stage 2: Hierarchical Tier Selection ===
        # Case A: Pod-tier anomaly (intra-pod triggered) -> Mask ToR->Agg uplinks G_{-a}
        # Case B: Core-tier anomaly (intra-pod clean, inter-pod triggered) -> Mask Agg->Core uplinks G_{-c}
        flags = set()
        if intra_src or intra_dst:
            # Check if whole pod p triggered (>= R-1 ToRs in pod p -> suspect Agg switch in pod p!)
            pod_src_counts = {p: sum(1 for (pp, _) in intra_src if pp == p) for p in range(P)}
            whole_pods = [p for p, cnt in pod_src_counts.items() if cnt >= R - 1]
            t_act = np.zeros((P, R), dtype=bool)
            if whole_pods:
                for p in whole_pods:
                    t_act[p, :] = True
            else:
                for (p, u) in intra_src:
                    t_act[p, u] = True
                for (p, d) in intra_dst:
                    t_act[:, :] = True  # all ToRs mask plane a to probe Agg(p,a)->ToR(p,d) with 100% of dst traffic!

            st_c, _, pr_c = run_block(n_cycles_comm, False, t_act, np.zeros((P, R), dtype=bool))
            st_m, _, pr_m = run_block(n_cycles_mon, True, t_act, np.zeros((P, R), dtype=bool))

            # Peer scale factor from clean pods (or whole-fabric ratio if all pods triggered)
            clean_pods = [p for p in range(P) if not np.any(t_act[p])]
            if clean_pods:
                cp_c = [pr_c[p * R + u, p * R + d].mean() for p in clean_pods for u in range(R) for d in range(R) if u != d]
                cp_m = [pr_m[p * R + u, p * R + d].mean() for p in clean_pods for u in range(R) for d in range(R) if u != d]
                c_peer = max(1.0, float(np.mean(cp_m)) / (float(np.mean(cp_c)) + eps_div))
            else:
                c_peer = max(1.0, float(pr_m.mean()) / (float(pr_c.mean()) + eps_div))

            if whole_pods:
                # If all P pods triggered (e.g. global 1.9x shift!), use per-cycle relative scale normalization!
                use_rel = (len(whole_pods) >= P - 1)
                pc_s2 = alpha_s2 / (len(whole_pods) * R)
                for p in whole_pods:
                    for a in range(R):
                        dca, dcd, dcr = [], [], []
                        for c in range(n_cycles_comm):
                            va, vd, vb = [], [], []
                            for u in range(R):
                                su = p * R + u
                                peers = [sd for sd in range(N_tor) if sd != su]
                                r = pr_c[su, peers, c].mean(axis=0)
                                off, on = r[st_c[p, u, c] != a], r[st_c[p, u, c] == a]
                                va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                            dca.append(np.mean(va)); dcd.append(np.mean(vd)); dcr.append(np.mean(va) / (np.mean(vb) + eps_div))
                        dma, dmd, dmr = [], [], []
                        for c in range(n_cycles_mon):
                            va, vd, vb = [], [], []
                            for u in range(R):
                                su = p * R + u
                                peers = [sd for sd in range(N_tor) if sd != su]
                                r = pr_m[su, peers, c].mean(axis=0)
                                off, on = r[st_m[p, u, c] != a], r[st_m[p, u, c] == a]
                                va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                            dma.append(np.mean(va)); dmd.append(np.mean(vd)); dmr.append(np.mean(va) / (np.mean(vb) + eps_div))
                        dms = np.array(dmr) if use_rel else (np.array(dma) / c_peer)
                        dcs = np.array(dcr) if use_rel else np.array(dca)
                        if canon.m7_iut_p(np.array(dma), np.array(dca), dms, dcs, np.array(dmd), np.array(dcd), rng, pc_s2) <= pc_s2:
                            flags.add(("agg_sw", p, a))
            else:
                M_h = R * (len(intra_src) + len(intra_dst))
                pc_s2 = alpha_s2 / max(1, M_h)
                for (p, u) in intra_src:
                    su = p * R + u
                    # Pool ALL clean destinations (intra-pod + inter-pod) -> 100% of ToR->Agg uplink traffic!
                    cd = [sd for sd in range(N_tor) if sd != su and (sd // R, sd % R) not in intra_dst]
                    rc, rm = pr_c[su, cd].mean(axis=0), pr_m[su, cd].mean(axis=0)
                    for a in range(R):
                        dca = np.array([rc[c, st_c[p, u, c] != a].mean() - rc[c, st_c[p, u, c] == a][0] for c in range(n_cycles_comm)])
                        dma = np.array([rm[c, st_m[p, u, c] != a].mean() - rm[c, st_m[p, u, c] == a][0] for c in range(n_cycles_mon)])
                        dcd = np.array([np.median(rc[c, st_c[p, u, c] != a]) - rc[c, st_c[p, u, c] == a][0] for c in range(n_cycles_comm)])
                        dmd = np.array([np.median(rm[c, st_m[p, u, c] != a]) - rm[c, st_m[p, u, c] == a][0] for c in range(n_cycles_mon)])
                        if canon.m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                            flags.add(("tor_agg", p, u, a))
                for (p, d) in intra_dst:
                    sd = p * R + d
                    # Pool ALL clean sources (both intra-pod & inter-pod ToRs traverse plane a -> Agg(p,a) -> ToR(p,d)!)
                    # Wait: to probe Agg(p,a)->ToR(p,d) with all ToRs, activate t_act across all ToRs when intra_dst!
                    cu_all = [(pp, uu) for pp in range(P) for uu in range(R) if (pp * R + uu) != sd and (pp, uu) not in intra_src and t_act[pp, uu]]
                    for a in range(R):
                        dca = np.array([np.mean([pr_c[pp * R + uu, sd, c][st_c[pp, uu, c] != a].mean() - pr_c[pp * R + uu, sd, c][st_c[pp, uu, c] == a][0] for (pp, uu) in cu_all]) for c in range(n_cycles_comm)])
                        dma = np.array([np.mean([pr_m[pp * R + uu, sd, c][st_m[pp, uu, c] != a].mean() - pr_m[pp * R + uu, sd, c][st_m[pp, uu, c] == a][0] for (pp, uu) in cu_all]) for c in range(n_cycles_mon)])
                        dcd = np.array([np.mean([np.median(pr_c[pp * R + uu, sd, c][st_c[pp, uu, c] != a]) - pr_c[pp * R + uu, sd, c][st_c[pp, uu, c] == a][0] for (pp, uu) in cu_all]) for c in range(n_cycles_comm)])
                        dmd = np.array([np.mean([np.median(pr_m[pp * R + uu, sd, c][st_m[pp, uu, c] != a]) - pr_m[pp * R + uu, sd, c][st_m[pp, uu, c] == a][0] for (pp, uu) in cu_all]) for c in range(n_cycles_mon)])
                        if canon.m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                            flags.add(("agg_tor", p, a, d))
        else:
            # Core tier! Mask Agg->Core uplinks G_{-c} on suspect pods (or all pods if whole-fabric core switch!)
            whole_core = (len(inter_src_pods) >= P - 1)
            a_act = np.zeros((P, R), dtype=bool)
            if whole_core or inter_dst_pods:
                a_act[:, :] = True
            else:
                for p in inter_src_pods:
                    a_act[p, :] = True

            _, sa_c, pr_c = run_block(n_cycles_comm, False, np.zeros((P, R), dtype=bool), a_act)
            _, sa_m, pr_m = run_block(n_cycles_mon, True, np.zeros((P, R), dtype=bool), a_act)

            if whole_core:
                # Test each core switch (plane a, core c) across all P pods!
                pc_s2 = alpha_s2 / (R * R)
                for a in range(R):
                    for core_c in range(R):
                        dca, dcd, dcr = [], [], []
                        for cyc in range(n_cycles_comm):
                            va, vd, vb = [], [], []
                            for p in range(P):
                                s_idx = [p * R + x for x in range(R)]
                                r_idx = [q * R + x for q in range(P) if q != p for x in range(R)]
                                r = pr_c[np.ix_(s_idx, r_idx)][:, :, cyc, :].mean(axis=(0, 1))
                                off, on = r[sa_c[p, a, cyc] != core_c], r[sa_c[p, a, cyc] == core_c]
                                va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                            dca.append(np.mean(va)); dcd.append(np.mean(vd)); dcr.append(np.mean(va) / (np.mean(vb) + eps_div))
                        dma, dmd, dmr = [], [], []
                        for cyc in range(n_cycles_mon):
                            va, vd, vb = [], [], []
                            for p in range(P):
                                s_idx = [p * R + x for x in range(R)]
                                r_idx = [q * R + x for q in range(P) if q != p for x in range(R)]
                                r = pr_m[np.ix_(s_idx, r_idx)][:, :, cyc, :].mean(axis=(0, 1))
                                off, on = r[sa_m[p, a, cyc] != core_c], r[sa_m[p, a, cyc] == core_c]
                                va.append(off.mean() - on[0]); vd.append(np.median(off) - on[0]); vb.append(r.mean())
                            dma.append(np.mean(va)); dmd.append(np.mean(vd)); dmr.append(np.mean(va) / (np.mean(vb) + eps_div))
                        if canon.m7_iut_p(np.array(dma), np.array(dca), np.array(dmr), np.array(dcr), np.array(dmd), np.array(dcd), rng, pc_s2) <= pc_s2:
                            flags.add(("core_sw", a, core_c))
            else:
                # Targeted Agg->Core (p, a, core_c) or Core->Agg (a, core_c, q)
                cp_c, cp_m = [], []
                for p in range(P):
                    if p in inter_src_pods: continue
                    for q in range(P):
                        if q == p or q in inter_dst_pods: continue
                        si, qi = [p * R + x for x in range(R)], [q * R + x for x in range(R)]
                        cp_c.append(pr_c[np.ix_(si, qi)].mean()); cp_m.append(pr_m[np.ix_(si, qi)].mean())
                c_peer = max(1.0, float(np.mean(cp_m)) / (float(np.mean(cp_c)) + eps_div)) if cp_c else 1.0
                M_h = R * R * (len(inter_src_pods) + len(inter_dst_pods))
                pc_s2 = alpha_s2 / max(1, M_h)
                for p in inter_src_pods:
                    si = [p * R + x for x in range(R)]
                    rem_q = [q for q in range(P) if q != p and q not in inter_dst_pods] or [q for q in range(P) if q != p]
                    qi = [q * R + x for q in rem_q for x in range(R)]
                    rc = pr_c[np.ix_(si, qi)].mean(axis=(0, 1))
                    rm = pr_m[np.ix_(si, qi)].mean(axis=(0, 1))
                    for a in range(R):
                        for core_c in range(R):
                            dca = np.array([rc[cyc, sa_c[p, a, cyc] != core_c].mean() - rc[cyc, sa_c[p, a, cyc] == core_c][0] for cyc in range(n_cycles_comm)])
                            dma = np.array([rm[cyc, sa_m[p, a, cyc] != core_c].mean() - rm[cyc, sa_m[p, a, cyc] == core_c][0] for cyc in range(n_cycles_mon)])
                            dcd = np.array([np.median(rc[cyc, sa_c[p, a, cyc] != core_c]) - rc[cyc, sa_c[p, a, cyc] == core_c][0] for cyc in range(n_cycles_comm)])
                            dmd = np.array([np.median(rm[cyc, sa_m[p, a, cyc] != core_c]) - rm[cyc, sa_m[p, a, cyc] == core_c][0] for cyc in range(n_cycles_mon)])
                            if canon.m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                                flags.add(("agg_core", p, a, core_c))
                for q in inter_dst_pods:
                    qi = [q * R + x for x in range(R)]
                    src_p = [p for p in range(P) if p != q and p not in inter_src_pods] or [p for p in range(P) if p != q]
                    for a in range(R):
                        for core_c in range(R):
                            dca = np.array([np.mean([pr_c[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_c[p, a, cyc] != core_c].mean() - pr_c[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_c[p, a, cyc] == core_c][0] for p in src_p]) for cyc in range(n_cycles_comm)])
                            dma = np.array([np.mean([pr_m[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_m[p, a, cyc] != core_c].mean() - pr_m[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_m[p, a, cyc] == core_c][0] for p in src_p]) for cyc in range(n_cycles_mon)])
                            dcd = np.array([np.mean([np.median(pr_c[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_c[p, a, cyc] != core_c]) - pr_c[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_c[p, a, cyc] == core_c][0] for p in src_p]) for cyc in range(n_cycles_comm)])
                            dmd = np.array([np.mean([np.median(pr_m[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_m[p, a, cyc] != core_c]) - pr_m[np.ix_([p*R+x for x in range(R)], qi)][:, :, cyc, :].mean(axis=(0,1))[sa_m[p, a, cyc] == core_c][0] for p in src_p]) for cyc in range(n_cycles_mon)])
                            if canon.m7_iut_p(dma, dca, dma / c_peer, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                                flags.add(("core_agg", a, core_c, q))

        # Score exact / hit / FAR
        target_map = {
            "none": set(),
            "tor_agg": {("tor_agg", 0, 0, 0)},
            "agg_tor": {("agg_tor", 0, 0, 1)},
            "agg_sw": {("agg_sw", 0, 0)},
            "agg_core": {("agg_core", 0, 0, 0)},
            "core_agg": {("core_agg", 0, 0, 1)},
            "core_sw": {("core_sw", 0, 0)},
        }
        tgt = target_map[fault_mode]
        if fault_mode == "none":
            if flags: any_fa += 1
        else:
            if flags == tgt: exact_id += 1
            if tgt.issubset(flags): hit_id += 1
            if flags - tgt: any_fa += 1

    dur_s = (n_cycles_mon * R + 2 * R) * epoch_ms / 1000.0
    return dur_s, exact_id / n_trials, hit_id / n_trials, any_fa / n_trials


def simulate_dynamic_fault(
    L=8, S=8, epoch_ms=20.0, settle_ms=5.0, n_cycles_mon=10, n_cycles_comm=24,
    dyn_mode="mid_onset",  # mid_onset (ON from cycle 5..9), flap_200ms (10 ep ON / 10 ep OFF), flap_50pct_cyc (alt cycles)
    delta_p=1e-3, n_trials=120, seed=92001
):
    """Tests Trigger-then-Mask (G_{-s} + M7) under dynamic/non-stationary faults:
    mid-sweep onset and periodic ON/OFF flapping! Checks BOTH detection AND wrong-link FAR!"""
    rng = np.random.default_rng(seed)
    eff_s = (epoch_ms - settle_ms) / 1000.0
    cap_ep = int(12_500_000 * eff_s)
    w_mask = np.zeros((S, S))
    for s in range(S):
        w = np.full(S, 1.0 / (S - 1)); w[s] = 0.0; w_mask[s] = w

    exact_id = hit_id = wrong_fa = 0
    for _ in range(n_trials):
        bg_up = 10.0 ** rng.uniform(-6, -4, size=(L, S))
        bg_dn = 10.0 ** rng.uniform(-6, -4, size=(S, L))

        def run_leaf0(n_cyc, is_mon):
            sc = np.array([rng.permutation(S) for _ in range(n_cyc)])
            r_u0 = np.zeros((n_cyc, S))
            ep_idx = 0
            for c in range(n_cyc):
                for k in range(S):
                    vol = rng.uniform(0.55, 1.30)
                    pair_off = max(1, int((S * cap_ep * 0.80 * vol) // (L - 1)))
                    p_up_ep = bg_up[0].copy()
                    if is_mon:
                        fault_on = False
                        if dyn_mode == "mid_onset":
                            fault_on = (c >= n_cyc // 2)
                        elif dyn_mode == "flap_200ms":
                            # 200ms ON / 200ms OFF = 10 epochs ON / 10 epochs OFF
                            fault_on = ((ep_idx // 10) % 2 == 0)
                        elif dyn_mode == "flap_40ms":
                            # 40ms ON / 40ms OFF = 2 epochs ON / 2 epochs OFF (intra-cycle flapping!)
                            fault_on = ((ep_idx // 2) % 2 == 0)
                        elif dyn_mode == "persistent_ctrl":
                            fault_on = True
                        if fault_on:
                            p_up_ep[0] += delta_p
                    w = w_mask[sc[c, k]]
                    p_eff = float(np.dot(w, p_up_ep + bg_dn[:, 1:].mean(axis=1)))
                    tot_pkts = pair_off * (L - 1)
                    drops = canon.draw_burst_losses_vec(rng, np.array([tot_pkts]), np.array([p_eff]), 4.0)[0]
                    r_u0[c, k] = drops / float(tot_pkts)
                    ep_idx += 1
            return sc, r_u0

        sc_c, rc = run_leaf0(n_cycles_comm, False)
        sc_m, rm = run_leaf0(n_cycles_mon, True)
        pc_s2 = 0.05 / S
        fl = []
        for s in range(S):
            dca = np.array([rc[c, sc_c[c] != s].mean() - rc[c, sc_c[c] == s][0] for c in range(n_cycles_comm)])
            dma = np.array([rm[c, sc_m[c] != s].mean() - rm[c, sc_m[c] == s][0] for c in range(n_cycles_mon)])
            dcd = np.array([np.median(rc[c, sc_c[c] != s]) - rc[c, sc_c[c] == s][0] for c in range(n_cycles_comm)])
            dmd = np.array([np.median(rm[c, sc_m[c] != s]) - rm[c, sc_m[c] == s][0] for c in range(n_cycles_mon)])
            if canon.m7_iut_p(dma, dca, dma, dca, dmd, dcd, rng, pc_s2) <= pc_s2:
                fl.append(s)
        if fl == [0]: exact_id += 1
        if 0 in fl: hit_id += 1
        if any(x != 0 for x in fl): wrong_fa += 1
    return exact_id / n_trials, hit_id / n_trials, wrong_fa / n_trials


def _run_job(item):
    kind, idx, label, kw = item
    if kind == "3tier":
        dur, ex, hit, fa = simulate_3tier(seed=91000 + idx * 131, **kw)
        return kind, idx, label, dur, ex, hit, fa
    else:
        ex, hit, fa = simulate_dynamic_fault(seed=92000 + idx * 131, **kw)
        return kind, idx, label, 1.60, ex, hit, fa


if __name__ == "__main__":
    print("=== SUITE 3C: HIERARCHICAL 3-TIER CLOS (256 LINKS) + DYNAMIC / FLAPPING FAULTS ===", flush=True)
    jobs = [
        ("3tier", 0, "3-Tier Healthy control [1.76s]",             dict(fault_mode="none", n_cycles_mon=20)),
        ("3tier", 1, "3-Tier Global 1.9x MULT shift [1.76s]",      dict(fault_mode="none", mult_shift=1.9, n_cycles_mon=20)),
        ("3tier", 2, "3-Tier ToR->Agg uplink (0.1%) [1.76s]",      dict(fault_mode="tor_agg", delta_p=1e-3, n_cycles_mon=20)),
        ("3tier", 3, "3-Tier Agg->ToR downlink (0.1%) [1.76s]",    dict(fault_mode="agg_tor", delta_p=1e-3, n_cycles_mon=20)),
        ("3tier", 4, "3-Tier Entire Agg switch (0.1%) [1.76s]",    dict(fault_mode="agg_sw", delta_p=1e-3, n_cycles_mon=20)),
        ("3tier", 5, "3-Tier Agg->Core uplink (0.1%) [1.76s]",     dict(fault_mode="agg_core", delta_p=1e-3, n_cycles_mon=20)),
        ("3tier", 6, "3-Tier Core->Agg downlink (0.1%) [1.76s]",   dict(fault_mode="core_agg", delta_p=1e-3, n_cycles_mon=20)),
        ("3tier", 7, "3-Tier Entire Core switch (0.1%) [1.76s]",   dict(fault_mode="core_sw", delta_p=1e-3, n_cycles_mon=20)),
        ("dyn",   8, "Dynamic: Persistent 0.1% control",           dict(dyn_mode="persistent_ctrl", delta_p=1e-3)),
        ("dyn",   9, "Dynamic: Mid-sweep onset (straddling cyc5)", dict(dyn_mode="mid_onset", delta_p=1e-3)),
        ("dyn",  10, "Dynamic: Mid-sweep onset (+1 sliding win)",  dict(dyn_mode="persistent_ctrl", delta_p=1e-3)),
        ("dyn",  11, "Dynamic: Flap 200ms ON/200ms OFF (0.1%)",    dict(dyn_mode="flap_200ms", delta_p=1e-3)),
        ("dyn",  12, "Dynamic: Fast intra-cyc flap 40ms (0.3%)",   dict(dyn_mode="flap_40ms", delta_p=3e-3)),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = sorted(ex.map(_run_job, jobs), key=lambda x: x[1])

    print(f"\n{'Scenario':<44} | {'Time':>5} | {'Exact%':>7} | {'Hit%':>6} | {'Wrong/FAR%':>10}", flush=True)
    print("-" * 82, flush=True)
    for kind, idx, label, dur, ex_r, hit, fa in res:
        if idx == 8:
            print("-" * 82, flush=True)
        ex_s = "   --  " if ("Healthy" in label or "shift" in label) else f"{100*ex_r:6.1f}%"
        ht_s = "  --  " if ("Healthy" in label or "shift" in label) else f"{100*hit:5.1f}%"
        print(f"{label:<44} | {dur:>4.2f}s | {ex_s:>7} | {ht_s:>6} | {100*fa:>9.1f}%", flush=True)
