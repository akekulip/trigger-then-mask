"""Suite 3D: Publication-Ready M7 Ablation Table & Full Parameter Sensitivity Sweeps.

Generates exact numbers for paper Figures & Ablation Table:
  Part 1: Step-by-Step M7 + LOO-2 Component Ablation across 7 discriminating scenarios:
    - V0: Baseline (Welch df_W + Perm, no IUT, no Med, no Sign-Flip, LOO-1)
    - V1: + c_peer / bar_r Scale-Invariant IUT (fixes Global 1.9x shift!)
    - V2: + Hsu-Scheffe df=min(n1-1,n2-1) (fixes Row 10 All-8-Host!)
    - V3: + Median-Peer IUT guard (fixes 1/8 sparse +500ppm bomb!)
    - V4: + Exact 2^n1 Sign-Flip + m1>0 (fixes 4/8 Rademacher wave -> full M7!)
    - V5: + LOO-2 Stage-1 matrix filter (fixes 3 simultaneous downlinks -> Canonical Trigger-then-Mask!)

  Part 2: Parameter Sensitivity Sweeps (Canonical G_{-s} + LOO-2 + M7):
    - Sweep A: Fault severity delta_p in {0.01%, 0.02%, 0.03%, 0.05%, 0.1%, 0.2%, 0.5%, 1.0%} (20ms vs 100ms SONiC)
    - Sweep B: Optical burst length B in {1, 2, 4, 8, 16, 32} packets
    - Sweep C: Spine radix S in {4, 8, 16, 32} (up to 32-spine Tomahawk 5 / Spectrum-X AI pods!)
    - Sweep D: Fabric utilization rho in {25%, 50%, 75%, 90%, 95%}
    - Sweep E: SAI apply jitter in {0, 3, 6, 10, 15} ms (20ms Fast Path vs 100ms Stock SONiC)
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


def ablated_base_p(x_mon, x_comm, rng, p_crit, use_hsu, use_sign, use_m1_pos):
    n1, n2 = len(x_mon), len(x_comm)
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2 or (use_m1_pos and m1 <= 0.0):
        return 0.5
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-18:
        return 0.0
    t_obs = (m1 - m2) / se
    if use_hsu:
        df = max(1, min(n1 - 1, n2 - 1))
    else:
        num = (v1 / n1 + v2 / n2) ** 2
        den = (v1 / n1) ** 2 / max(n1 - 1, 1) + (v2 / n2) ** 2 / max(n2 - 1, 1) + 1e-30
        df = max(1.0, num / den)
    p_t = float(t_dist.sf(t_obs, df=df))
    if p_t > p_crit:
        return p_t
    p_flip = 0.0
    t_thr = t_obs - max(1e-12, 1e-12 * abs(t_obs))
    if use_sign:
        d = x_mon - m2
        signs = canon._get_signs(n1)
        flips = signs * d[None, :]
        fm = flips.mean(axis=1)
        fse = np.sqrt(flips.var(axis=1, ddof=1) / n1 + v2 / n2)
        ft = np.where(fse > 1e-18, fm / np.where(fse > 1e-18, fse, 1.0), np.where(fm > 0, np.inf, -np.inf))
        p_flip = max(1.0 / len(signs), float(np.mean(ft >= t_thr)))
        if p_flip > p_crit:
            return p_flip
    pooled = np.concatenate([x_mon, x_comm])
    n_tot = n1 + n2
    B = 2500
    idx = np.argpartition(rng.random((B, n_tot)), n1, axis=1)
    g1, g2 = pooled[idx[:, :n1]], pooled[idx[:, n1:]]
    dm = g1.mean(axis=1) - g2.mean(axis=1)
    sep = np.sqrt(g1.var(axis=1, ddof=1) / n1 + g2.var(axis=1, ddof=1) / n2)
    tp = np.where(sep > 1e-18, dm / np.where(sep > 1e-18, sep, 1.0), np.where(dm > 0, np.inf, -np.inf))
    p_perm = (1 + int(np.sum(tp >= t_thr))) / (B + 1.0)
    return max(p_t, p_flip, p_perm)


def run_ablation_cell(variant, scenario_kw, seed, n_trials=120):
    use_iut = variant >= 1
    use_hsu = variant >= 2
    use_med = variant >= 3
    use_sign = variant >= 4
    loo_k = 2 if variant >= 5 else 1

    # Temporarily patch canon.m7_iut_p inside this worker process only!
    def custom_iut(dm_mean, dc_mean, dm_scale, dc_scale, dm_med, dc_med, rng, p_crit=0.005):
        p1 = ablated_base_p(dm_mean, dc_mean, rng, p_crit, use_hsu, use_sign, use_sign)
        if p1 > p_crit:
            return p1
        p_out = p1
        if use_iut:
            p2 = ablated_base_p(dm_scale, dc_scale, rng, p_crit, use_hsu, use_sign, use_sign)
            p_out = max(p_out, p2)
            if p_out > p_crit:
                return p_out
        if use_med:
            p3 = ablated_base_p(dm_med, dc_med, rng, p_crit, use_hsu, use_sign, use_sign)
            p_out = max(p_out, p3)
        return p_out

    orig_iut = canon.m7_iut_p
    canon.m7_iut_p = custom_iut
    try:
        kw = dict(scenario_kw)
        kw["loo_k"] = loo_k
        kw["n_trials"] = n_trials
        kw["seed"] = seed
        dur, ex, hit, far = canon.simulate_canonical(**kw)
    finally:
        canon.m7_iut_p = orig_iut
    return ex, hit, far


def _exec_ablation(item):
    vi, si, sname, skw, is_null = item
    nt = 150 if "All-8-Host" in sname else 100
    ex, hit, far = run_ablation_cell(vi, skw, seed=94000 + vi * 500 + si * 37, n_trials=nt)
    return vi, si, ex, far, is_null


def _exec_sens(item):
    group, idx, label, kw = item
    kw2 = dict(kw)
    kw2.setdefault("seed", 96000 + idx * 101)
    dur, ex, hit, far = canon.simulate_canonical(**kw2)
    return group, idx, label, dur, ex, hit, far


if __name__ == "__main__":
    print("=== SUITE 3D: M7+LOO-2 COMPONENT ABLATION & PARAMETER SENSITIVITY SWEEPS ===", flush=True)
    sens_only = ("--sens-only" in sys.argv)

    # --- PART 1: ABLATION TABLE ---
    if not sens_only:
        variants = [
            (0, "V0: Welch+Perm (LOO-1)"),
            (1, "V1: + Scale IUT (c_peer)"),
            (2, "V2: + Hsu-Scheffe df"),
            (3, "V3: + Median-Peer guard"),
            (4, "V4: + Exact Sign-Flip (M7)"),
            (5, "V5: + LOO-2 (Canonical)"),
        ]
        abl_scens = [
            ("Global 1.9x",    dict(fault_mode="none", mult_shift=1.9), True),
            ("1/8 Bomb",       dict(fault_mode="none", exog_pulse_frac=0.125, exog_pulse_amp=5e-4, force_s1_l0=True), True),
            ("4/8 Radem.",     dict(fault_mode="none", exog_pulse_frac=0.50, exog_pulse_amp=5e-4, force_s1_l0=True), True),
            ("All-8-Host",     dict(fault_mode="host_all_adv", delta_p=1e-3), True),
            ("Uplink 0.1%",    dict(fault_mode="uplink", delta_p=1e-3), False),
            ("3-Downlink",     dict(fault_mode="three_dn", delta_p=1e-3), False),
        ]
        abl_jobs = [(vi, si, sname, skw, is_null) for vi, _ in variants for si, (sname, skw, is_null) in enumerate(abl_scens)]
        with ProcessPoolExecutor(max_workers=4) as ex:
            abl_res = list(ex.map(_exec_ablation, abl_jobs))

        grid = {(vi, si): (ex_r, fa, is_null) for vi, si, ex_r, fa, is_null in abl_res}
        print("\n--- Part 1: Step-by-Step M7 + LOO-2 Ablation Table (Null cols = FAR%, Fault cols = Exact%) ---", flush=True)
        hdr = f"{'Variant':<28} | " + " | ".join(f"{s[0]:>11}" for s in abl_scens)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for vi, vname in variants:
            cells = []
            for si, (_, _, is_null) in enumerate(abl_scens):
                ex_r, fa, _ = grid[(vi, si)]
                cells.append(f"{100*fa:7.1f}% FA" if is_null else f"{100*ex_r:10.1f}%")
            print(f"{vname:<28} | " + " | ".join(f"{c:>11}" for c in cells), flush=True)

    # --- PART 2: SENSITIVITY SWEEPS ---
    sens_jobs = []
    idx = 0
    # A. Severity sweep (20ms vs 100ms SONiC)
    for dp in [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 5e-3]:
        sens_jobs.append(("Severity (20ms Fast Path)", idx, f"dp={100*dp:.2f}% [20ms]", dict(fault_mode="uplink", delta_p=dp, n_trials=80))); idx += 1
        sens_jobs.append(("Severity (100ms Stock SONiC)", idx, f"dp={100*dp:.2f}% [100ms]", dict(fault_mode="uplink", delta_p=dp, epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=5.0, n_trials=80))); idx += 1
    # B. Burst length sweep (Uplink 0.1% + Healthy null at B=16,32)
    for B in [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        sens_jobs.append(("Burst Length B (Uplink 0.1%)", idx, f"B={int(B):2d} pkts [20ms]", dict(fault_mode="uplink", delta_p=1e-3, mean_burst=B, n_trials=80))); idx += 1
    sens_jobs.append(("Burst Length B (Healthy Null)", idx, "B=32 pkts Healthy [20ms]", dict(fault_mode="none", mean_burst=32.0, n_trials=80))); idx += 1
    # C. Spine Radix S in {4, 8, 16, 32} (using L=8 leaves so 32-spine stays fast!)
    for S_val, nt in [(4, 80), (8, 80), (16, 60), (32, 40)]:
        sens_jobs.append(("Spine Radix Scaling (S=4..32)", idx, f"S={S_val:2d} spines (L=8) Uplink 0.1%", dict(L=8, S=S_val, fault_mode="uplink", delta_p=1e-3, n_cycles_mon=10, n_cycles_comm=20, n_trials=nt))); idx += 1
    # D. Fabric Utilization sweep
    for util in [0.25, 0.50, 0.75, 0.90, 0.95]:
        sens_jobs.append(("Fabric Utilization (rho)", idx, f"rho={int(100*util):2d}% Uplink 0.1% [20ms]", dict(fault_mode="uplink", delta_p=1e-3, base_util=util, n_trials=80))); idx += 1
    # E. SAI Jitter sweep (20ms vs 100ms)
    for jit in [0.0, 3.0, 6.0, 10.0, 15.0]:
        sens_jobs.append(("SAI Apply Jitter [20ms]", idx, f"jitter={jit:4.1f}ms [20ms ep, 5ms stl]", dict(fault_mode="uplink", delta_p=1e-3, sai_jitter_ms=jit, n_trials=80))); idx += 1
    for jit in [5.0, 15.0]:
        sens_jobs.append(("SAI Apply Jitter [100ms]", idx, f"jitter={jit:4.1f}ms [100ms ep, 10ms stl]", dict(fault_mode="uplink", delta_p=1e-3, epoch_ms=100.0, settle_ms=10.0, sai_jitter_ms=jit, n_trials=80))); idx += 1

    with ProcessPoolExecutor(max_workers=4) as ex:
        sres = sorted(ex.map(_exec_sens, sens_jobs), key=lambda x: x[1])

    print("\n--- Part 2: Parameter Sensitivity Sweeps (Canonical G_{-s} + LOO-2 + M7) ---", flush=True)
    cur_grp = None
    for grp, _, label, dur, ex_r, hit, fa in sres:
        if grp != cur_grp:
            print(f"\n[{grp}]", flush=True)
            cur_grp = grp
        print(f"  {label:<38} | {dur:>4.2f}s | Exact={100*ex_r:5.1f}% | Hit={100*hit:5.1f}% | FAR={100*fa:4.1f}%", flush=True)
