"""Quick verification of M7 on Fade wrong-link FAR, A2 0.25x FAR, and LOO-2 single-fault regression."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
from concurrent.futures import ProcessPoolExecutor
import adversarial_followup_audit as fu


def main():
    t0 = time.time()
    m7 = dict(stat_method="hsu_med_sign", require_m1_pos=True, n_cycles_mon=10)
    suite = []
    idx = 0
    def add(name, **kw):
        nonlocal idx
        kw["order"] = idx
        kw["group"] = "VER"
        kw["name"] = name
        kw.setdefault("seed", 91000 + idx * 131)
        kw.setdefault("n_trials", 150)
        suite.append(kw)
        idx += 1

    add("Fade 50us Forced-L0 Uplink 1e-3 | M7", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=50.0, comm_util=0.40, fault_list=[("up", 0, 0)], **m7)
    add("Fade 200us Forced-L0 Uplink 1e-3 | M7", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=200.0, comm_util=0.40, fault_list=[("up", 0, 0)], **m7)
    add("Fade 5us Forced-L0 Healthy | M7", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=5.0, comm_util=0.40, fault_list=[], **m7)
    add("Fade 5us Forced-L0 Uplink 1e-3 | M7", force_s1_mode="leaf0", burst_model="fixed_time_fade", fade_us=5.0, comm_util=0.40, fault_list=[("up", 0, 0)], **m7)

    add("A2 FixedTimeRate Healthy mon=0.25x | M7", burst_model="fixed_time_rate_pkt", comm_util=0.40, mon_rate_mult=0.25, fault_list=[], **m7)
    add("A2 FixedTimeRate Uplink 1e-3 mon=0.25x | M7", burst_model="fixed_time_rate_pkt", comm_util=0.40, mon_rate_mult=0.25, fault_list=[("up", 0, 0)], **m7)

    add("LOO-2 + M7 | Healthy control", loo_k=2, fault_list=[], **m7)
    add("LOO-2 + M7 | Single Uplink 1e-3", loo_k=2, fault_list=[("up", 0, 0)], **m7)
    add("LOO-2 + M7 | Single Downlink 1e-3", loo_k=2, fault_list=[("dn", 0, 1)], **m7)
    add("LOO-2 + M7 | Entire Spine 0 1e-3", loo_k=2, fault_list=[("spine", 0)], **m7)

    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(fu.run_forced_s2_scenario, suite))
    res.sort(key=lambda r: r["order"])

    print(f"{'Scenario':<48} | {'N':>3} | {'Time':>5} | {'Exact%':>6} | {'FAR%':>6} | {'S1Tr%':>5}")
    print("-" * 88)
    for r in res:
        ex_s = "  --  " if r["is_null"] else f"{100*r['exact']:5.1f}%"
        print(f"{r['name']:<48} | {r['n_trials']:>3} | {r['dur_s']:4.2f}s | {ex_s:>6} | {100*r['far']:5.1f}% | {100*r['s1_trig']:4.0f}%")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
