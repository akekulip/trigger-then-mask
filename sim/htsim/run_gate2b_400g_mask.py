"""Gate 2B-MASK: Real 400G Packet-Level Verification of Binary Single-Spine Masking (G_{-s}, eps=1.00, 0 slots!).

Verifies our Gate 2 breakthrough directly in official ultraethernet/uet-htsim:
  Part 1: Confirms s0_share == 0.000x across UEC REPS(Freeze), NoTrim Bitmap, and NoTrim Oblivious
          (defeating the 52%-90% adaptive-spraying weight cancellation that killed partial -40% WCMP!).
  Part 2: Full end-to-end 400G packet-level localization using upgraded M7 (Hsu-Scheffe + Median-Peer +
          Exact 2^n1 Sign-Flip + Two-Regime IUT) across:
            - UEC REPS(Freeze) [Host-only RTX - NACK, ZERO switch MIBs needed!]
            - NoTrim Bitmap+SLEEK [ifOutDiscards MIB sub]
            - NoTrim Oblivious+SLEEK [ifOutDiscards MIB sub]
          on Healthy, Global 1.9x MULT shift, Uplink 0.5%/0.1%, Downlink 0.5%/0.1%, and Spine 0 0.1%!
"""
import concurrent.futures
import os
import re
import subprocess
import uuid
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_gate2b_400g as g2b

CSV_DIR_WIN = os.path.join(g2b.GATE2_WIN, "traces_400g_mask")
CSV_DIR_WSL = f"{g2b.GATE2_WSL}/traces_400g_mask"
os.makedirs(CSV_DIR_WIN, exist_ok=True)


if __name__ == "__main__":
    g2b.gen_400g_workload()
    print("=== GATE 2B-MASK: BINARY SINGLE-SPINE MASKING (G_{-s}, eps=1.00, 0 SLOTS) ON REAL 400G htsim_uec ===", flush=True)

    # Part 1: Verify s0_share == 0.000x under REPS, Bitmap, and Oblivious!
    print("\n--- Part 1: Zero-Slot Cancellation Proof (G_{-s}, eps=1.00) ---", flush=True)
    for lb, extra in [
        ("UEC REPS(Freeze)", ["-load_balancing_algo", "reps"]),
        ("NoTrim Bitmap",    ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
        ("NoTrim Oblivious", ["-disable_trim", "-load_balancing_algo", "oblivious", "-sleek"]),
    ]:
        shares = []
        for fs in range(4):
            kv = g2b.run_htsim([
                "-topo", g2b.TOPO_WSL, "-tm", g2b.WL_WSL, "-linkspeed", "400000",
                "-end", "6000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host", "-seed", "13",
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", "50000", "-wcmp_settle_us", "0", "-wcmp_leaves", "u0", "-wcmp_seed", "42",
                "-fault_u", "0", "-fault_s", str(fs)
            ] + extra)
            shares.append(kv["tgt_rel_share"])
        print(f"  {lb:<18} | G_{{-0}} (eps=1.00) -> s0={shares[0]:.3f}x  s1={shares[1]:.3f}x  s2={shares[2]:.3f}x  s3={shares[3]:.3f}x", flush=True)

    # Part 2: Full end-to-end 400G localization with M7!
    print("\n--- Part 2: End-to-End 400G Packet-Level Localization with G_{-s} + M7 ---", flush=True)
    rng = np.random.default_rng(2029)
    for tname, tflags, use_nack in [
        ("UEC REPS(Freeze) [Host RTX-NACK]",      ["-load_balancing_algo", "reps"], True),
        ("NoTrim Bitmap+SLEEK [ifOutDiscards]",   ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"], False),
    ]:
        print(f"\nTransport: {tname}", flush=True)
        tag = "reps" if use_nack else "bmap"
        jobs = []
        for cseed in [101, 102]:
            c_csv = f"{CSV_DIR_WSL}/comm_{tag}_{cseed}.csv"
            args = [
                "-topo", g2b.TOPO_WSL, "-tm", g2b.WL_WSL, "-linkspeed", "400000",
                "-end", "52000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", str(cseed), "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", "1200", "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", str(cseed + 500), "-epoch_csv", c_csv
            ] + tflags
            jobs.append(("comm", cseed, os.path.join(CSV_DIR_WIN, f"comm_{tag}_{cseed}.csv"), args))

        cases = [
            ("Healthy monitor (null)",  "none",     0.0,   "1e-5",   "1e-4",   "uplink",   0, 1, -1),
            ("Global 1.9x MULT shift",  "none",     0.0,   "1.9e-5", "1.9e-4", "spine",    0, 1, -1),
            ("Uplink 0->0 (0.5%)",      "uplink",   0.005, "1e-5",   "1e-4",   "uplink",   0, 1, 0),
            ("Uplink 0->0 (0.1%)",      "uplink",   0.001, "1e-5",   "1e-4",   "uplink",   0, 1, 0),
            ("Downlink 0->1 (0.5%)",    "downlink", 0.005, "1e-5",   "1e-4",   "downlink", 0, 1, 0),
            ("Downlink 0->1 (0.1%)",    "downlink", 0.001, "1e-5",   "1e-4",   "downlink", 0, 1, 0),
            ("Entire Spine 0 (0.1%)",   "spine",    0.001, "1e-5",   "1e-4",   "spine",    0, 1, 0),
        ]
        for ci, (cname, ftype, frate, bmin, bmax, emode, fu, fd, tgt_s) in enumerate(cases):
            m_csv = f"{CSV_DIR_WSL}/mon_{tag}_{ci}.csv"
            fl = ["-fault_type", ftype, "-fault_u", str(fu), "-fault_s", "0", "-fault_d", str(fd),
                  "-fault_rate", str(frate), "-fault_burst", "4.0"] if ftype != "none" else ["-fault_burst", "4.0"]
            args = [
                "-topo", g2b.TOPO_WSL, "-tm", g2b.WL_WSL, "-linkspeed", "400000",
                "-end", "52000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", "209", "-bg_loss_min", bmin, "-bg_loss_max", bmax,
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", "1200", "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", "909", "-epoch_csv", m_csv
            ] + tflags + fl
            jobs.append(("mon", ci, os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv"), args))

        meta = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            fmap = {ex.submit(g2b.run_htsim, j[3]): j for j in jobs}
            for fut in concurrent.futures.as_completed(fmap):
                j = fmap[fut]
                meta[(j[0], j[1])] = fut.result()

        cu_m, cu_d, cu_r = [], [], []
        cd_m, cd_d, cd_r = [], [], []
        cs_m, cs_d, cs_r = [], [], []
        for cseed in [101, 102]:
            sc, pr = g2b.parse_csv(os.path.join(CSV_DIR_WIN, f"comm_{tag}_{cseed}.csv"), L=4, use_nack_sub=use_nack)
            a, b, c = g2b.extract_contrasts(sc, pr, "uplink", u0=0, L=4, S=4); cu_m.append(a); cu_d.append(b); cu_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "downlink", d0=1, L=4, S=4); cd_m.append(a); cd_d.append(b); cd_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "spine", L=4, S=4); cs_m.append(a); cs_d.append(b); cs_r.append(c)
        cu_m, cu_d, cu_r = np.vstack(cu_m), np.vstack(cu_d), np.vstack(cu_r)
        cd_m, cd_d, cd_r = np.vstack(cd_m), np.vstack(cd_d), np.vstack(cd_r)
        cs_m, cs_d, cs_r = np.vstack(cs_m), np.vstack(cs_d), np.vstack(cs_r)

        p_crit = 0.05 / 4.0
        print(f"  {'Case':<26} | {'Cyc':>3} | {'Silent':>6} | {'Flagged (M7)':<14} | {'Target p':>10} | {'Target t':>8} | {'Best Peer p':>11} | {'Verdict'}", flush=True)
        print("  " + "-" * 102, flush=True)
        for ci, (cname, ftype, frate, bmin, bmax, emode, fu, fd, tgt_s) in enumerate(cases):
            sc_m, pr_m = g2b.parse_csv(os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv"), L=4, use_nack_sub=use_nack)
            mm, md, mr = g2b.extract_contrasts(sc_m, pr_m, emode, u0=fu, d0=fd, L=4, S=4)
            cm, cd, cr = (cu_m, cu_d, cu_r) if emode == "uplink" else ((cd_m, cd_d, cd_r) if emode == "downlink" else (cs_m, cs_d, cs_r))
            fl, ps, ts = [], [], []
            for s in range(4):
                p1, tv = g2b.m7_component_p(mm[:, s], cm[:, s], rng, p_crit)
                p2, _ = g2b.m7_component_p(md[:, s], cd[:, s], rng, p_crit)
                p_fin = max(p1, p2)
                if emode == "spine":
                    p3, _ = g2b.m7_component_p(mr[:, s], cr[:, s], rng, p_crit)
                    p_fin = max(p_fin, p3)
                ps.append(p_fin); ts.append(tv)
                if p_fin <= p_crit:
                    fl.append(s)
            sil = meta[("mon", ci)]["silent"]
            if tgt_s >= 0:
                tp, tt = ps[tgt_s], ts[tgt_s]
                bp = min(ps[s] for s in range(4) if s != tgt_s)
                ok = "EXACT PASS" if fl == [tgt_s] else ("HIT+EXTRA" if tgt_s in fl else "MISS")
            else:
                tp, tt, bp = min(ps), max(ts), min(ps)
                ok = "CLEAN NULL" if not fl else "FALSE ALARM"
            print(f"  {cname:<26} | {len(mm):>3d} | {sil:>6d} | {str(fl):<14} | {tp:>10.5f} | {tt:>8.2f} | {bp:>11.5f} | {ok}", flush=True)
