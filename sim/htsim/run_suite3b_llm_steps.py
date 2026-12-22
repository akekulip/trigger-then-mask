"""Suite 3B: Realistic Interleaved LLM Training Steps in Official htsim_uec.

Models realistic non-stationary LLM training steps (Forward/Backward compute gaps +
Ring AllReduce DP sync + MoE All-to-All expert dispatch) inside official uet-htsim
on a 64-host 8x8 100G (or 32-host 4x8 400G) non-blocking Clos:
  Part 1 (Step-Time Overhead): Measures exact LLM step completion time with G_{-s} vs OFF
          across 5 realistic training steps (Compute -> MoE All-to-All -> Compute -> Ring AllReduce)
          on BOTH UEC REPS(Freeze) and NoTrim Bitmap+SLEEK!
  Part 2 (End-to-End Localization Under Non-Stationary Compute-Comm Swings):
          Runs 10 full cycles across interleaved compute gaps (0% load!) and active collective
          bursts (75%-90% load!) on 32-host 4x8 400G Clos, testing:
            - Healthy LLM training (verifying 0 false alarms across abrupt 0% <-> 80% swings!)
            - Global 1.9x shift during LLM training (verifying CLEAN NULL!)
            - Uplink 0->0 (0.5% & 0.1%) active during LLM training!
            - Downlink 0->1 (0.1%) & Internal Spine 0 (0.1%) active during LLM training!
"""
import concurrent.futures
import csv
import os
import sys
import time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_gate2b_400g as g2b

G3_WIN = os.path.dirname(os.path.abspath(__file__))
G3_WSL = os.environ.get("HTSIM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
CSV_WIN = os.path.join(G3_WIN, "traces_3b_llm")
CSV_WSL = f"{G3_WSL}/traces_3b_llm"
os.makedirs(CSV_WIN, exist_ok=True)

WL_OVERHEAD_WIN = os.path.join(G3_WIN, "llm_steps_64n_100g.cm")
WL_OVERHEAD_WSL = f"{G3_WSL}/llm_steps_64n_100g.cm"
WL_LOC_WIN = os.path.join(G3_WIN, "llm_interleaved_16n_400g.cm")
WL_LOC_WSL = f"{G3_WSL}/llm_interleaved_16n_400g.cm"


def gen_llm_workloads():
    # Part 1: 64-node 8x8 100G Clos, 4 interleaved training steps (30ms total):
    #   Each 7.5ms step:
    #     t + 0.0ms: 1.5ms GPU compute gap (0% traffic!)
    #     t + 1.5ms: MoE All-to-All dispatch (6 of 8 GPUs/leaf -> 75% load, 3MB/flow -> ~2.0ms burst)
    #     t + 4.0ms: 1.0ms backward compute gap (0% traffic!)
    #     t + 5.0ms: DP Ring AllReduce (all 8 GPUs/leaf -> 100% ring burst, 18MB/flow -> ~1.5ms burst)
    conns = []
    fid = 1
    for step in range(4):
        base_us = step * 7500
        # MoE All-to-All burst at base + 1500us
        st_moe = base_us + 1500
        for u in range(8):
            for h in range(6):
                src = u * 8 + h
                for d in range(8):
                    if d == u: continue
                    dst = d * 8 + ((h + d + step) % 6)
                    conns.append(f"{src}->{dst} id {fid} start {st_moe} size 3200000")
                    fid += 1
        # DP Ring AllReduce burst at base + 5000us (inter-leaf ring across all 64 GPUs)
        st_ar = base_us + 5000
        for u in range(8):
            for h in range(8):
                src = u * 8 + h
                dst = ((u + 1) % 8) * 8 + h
                conns.append(f"{src}->{dst} id {fid} start {st_ar} size 18000000")
                fid += 1
    with open(WL_OVERHEAD_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns)}"] + conns) + "\n")

    # Part 2: 16-node 4x4 400G Clos, non-stationary LLM interleaved steps across 66ms!
    #   Alternates every 6.0ms between:
    #     - 1.2ms idle/light compute gap (only 1 background heartbeat flow/leaf -> <5% load)
    #     - 2.4ms MoE All-to-All burst (all 16 GPUs at 400G -> 90MB/flow -> ~2.2ms)
    #     - 2.4ms DP Ring AllReduce + Gradient sync (inter-leaf 4x4 mesh -> 80MB/flow -> ~2.2ms)
    #   Crucially: epochs land across BOTH compute gaps, MoE bursts, and Ring bursts (abrupt 5% <-> 95% swings!)
    c2 = []
    fid = 1
    for step in range(11):
        t0 = step * 6000
        # Light heartbeat during compute gap [t0, t0+1200]
        for u in range(4):
            src = u * 4
            dst = ((u + 1) % 4) * 4
            c2.append(f"{src}->{dst} id {fid} start {t0} size 4000000")
            fid += 1
        # MoE All-to-All burst [t0+1200, t0+3600]
        for src in range(16):
            u, h = src // 4, src % 4
            for d in range(4):
                if d == u: continue
                for cp in range(2):
                    dst = d * 4 + ((h + d + cp) % 4)
                    c2.append(f"{src}->{dst} id {fid} start {t0 + 1200} size 20000000")
                    fid += 1
        # DP Gradient AllReduce burst [t0+3600, t0+6000]
        for src in range(16):
            u, h = src // 4, src % 4
            for d in range(4):
                if d == u: continue
                dst = d * 4 + ((h + step + 1) % 4)
                c2.append(f"{src}->{dst} id {fid} start {t0 + 3600} size 38000000")
                fid += 1
    with open(WL_LOC_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 16", f"Connections {len(c2)}"] + c2) + "\n")


def parse_csv_llm(path, L=4, use_nack_sub=True):
    """Same as g2b.parse_csv, skipping near-empty compute-gap epochs (<10k pkts) cleanly via volume filter
    OR keeping all epochs with >=1 pkt (let's test keeping ALL active epochs with >=5000 pkts so abrupt swings remain!)."""
    ep_data, ep_sched = defaultdict(dict), defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ep, u, d = int(r["epoch"]), int(r["src_leaf"]), int(r["dst_leaf"])
            ep_sched[ep][u] = int(r["unloaded_s"])
            ep_data[ep][(u, d)] = (int(r["new_pkts"]), int(r["rtx_pkts"]), int(r["nacks"]),
                                   int(r["qdrops_src"]), int(r["qdrops_dst"]))
    eps = [ep for ep in sorted(ep_data) if sum(v[0] for v in ep_data[ep].values()) > 2000]
    if len(eps) > 2:
        eps = eps[1:-1]
    pr = np.zeros((len(eps), L, L))
    sc = np.full((len(eps), L), -1, dtype=int)
    for ti, ep in enumerate(eps):
        for u in range(L):
            sc[ti, u] = ep_sched[ep].get(u, -1)
        src_pkts = np.zeros(L); dst_pkts = np.zeros(L)
        src_qd = np.zeros(L); dst_qd = np.zeros(L)
        for (u, d), (nn, nr, nk, qs, qd) in ep_data[ep].items():
            src_pkts[u] += nn; dst_pkts[d] += nn
            src_qd[u] = qs; dst_qd[d] = qd
        for (u, d), (nn, nr, nk, qs, qd) in ep_data[ep].items():
            if nn <= 0: continue
            if use_nack_sub:
                net = max(0.0, float(nr - nk))
            else:
                qsh = src_qd[u] * (nn / max(src_pkts[u], 1.0)) + dst_qd[d] * (nn / max(dst_pkts[d], 1.0))
                net = max(0.0, float(nr) - qsh)
            pr[ti, u, d] = net / float(nn)
    return sc, pr


if __name__ == "__main__":
    gen_llm_workloads()
    print("=== SUITE 3B: REALISTIC INTERLEAVED LLM TRAINING STEPS IN OFFICIAL htsim_uec ===", flush=True)

    # --- PART 1: LLM Step-Time Overhead (64-node 8x8 100G, 4 interleaved Compute + MoE + Ring steps) ---
    print("\n--- Part 1: Interleaved 4-Step LLM Training Overhead (Compute + MoE All-to-All + Ring AllReduce) ---", flush=True)
    topo_8x8 = f"{g2b.GATE2_WSL}/topo_8x8_100g.topo"
    t_list = [
        ("UEC REPS(Freeze)",  ["-load_balancing_algo", "reps"]),
        ("NoTrim Bitmap+SLK", ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
    ]
    c_list = [
        ("OFF (G_all base)",      ["-wcmp_mode", "off"]),
        ("G_{-s} MASK u0 (2ms)",  ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "u0"]),
        ("G_{-s} MASK ALL (2ms)", ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "all"]),
    ]
    p1_jobs = []
    for ti, (tn, tf) in enumerate(t_list):
        for ci, (cn, cf) in enumerate(c_list):
            args = ["-topo", topo_8x8, "-tm", WL_OVERHEAD_WSL, "-end", "45000", "-mtu", "4150",
                    "-paths", "64", "-strat", "ecmp_host", "-seed", "19"] + tf + cf
            p1_jobs.append((ti, ci, tn, cn, args))
    p1_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        fmap = {ex.submit(g2b.run_htsim, j[4], 300): j for j in p1_jobs}
        for fut in concurrent.futures.as_completed(fmap):
            j = fmap[fut]
            p1_res[(j[0], j[1])] = fut.result()

    print(f"  {'Transport':<18} | {'Masking Mode':<22} | {'Done':>9} | {'4-Step CCT':>10} | {'Slow%':>6} | {'Rtx':>6} | {'RTO':>3}", flush=True)
    print("  " + "-" * 88, flush=True)
    for ti, (tn, _) in enumerate(t_list):
        base = p1_res[(ti, 0)]["max_us"]
        for ci, (cn, _) in enumerate(c_list):
            kv = p1_res[(ti, ci)]
            sl = 100.0 * (kv["max_us"] - base) / max(base, 1.0)
            print(f"  {tn:<18} | {cn:<22} | {kv['done']:>4d}/{kv['flows']:<4d} | {kv['max_us']:>8.1f}us | {sl:>+5.2f}% | {kv['rtx']:>6d} | {kv['rto']:>3d}", flush=True)

    # --- PART 2: End-to-End Localization Under Non-Stationary Compute-MoE-Ring Swings (16-node 4x4 400G) ---
    print("\n--- Part 2: Non-Stationary LLM Training Localization (Abrupt Compute Gaps <-> MoE <-> Ring, 400G) ---", flush=True)
    rng = np.random.default_rng(3137)
    for tname, tflags, use_nack in [
        ("UEC REPS(Freeze) [Host RTX-NACK]",    ["-load_balancing_algo", "reps"], True),
        ("NoTrim Bitmap+SLEEK [ifOutDiscards]", ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"], False),
    ]:
        print(f"\nTransport: {tname}", flush=True)
        tag = "reps" if use_nack else "bmap"
        jobs = []
        for cseed in [401, 402]:
            c_csv = f"{CSV_WSL}/comm_{tag}_{cseed}.csv"
            args = [
                "-topo", g2b.TOPO_WSL, "-tm", WL_LOC_WSL, "-linkspeed", "400000",
                "-end", "66000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", str(cseed), "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", "1500", "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", str(cseed + 500), "-epoch_csv", c_csv
            ] + tflags
            jobs.append(("comm", cseed, os.path.join(CSV_WIN, f"comm_{tag}_{cseed}.csv"), args))

        cases = [
            ("LLM Healthy (Compute+MoE+Ring)",  "none",     0.0,   "1e-5",   "1e-4",   "uplink",   0, 1, -1),
            ("LLM Global 1.9x shift (null)",    "none",     0.0,   "1.9e-5", "1.9e-4", "spine",    0, 1, -1),
            ("LLM Uplink 0->0 (0.5%)",          "uplink",   0.005, "1e-5",   "1e-4",   "uplink",   0, 1,  0),
            ("LLM Downlink 0->1 (0.1%)",        "downlink", 0.001, "1e-5",   "1e-4",   "downlink", 0, 1,  0),
            ("LLM Entire Spine 0 (0.1%)",       "spine",    0.001, "1e-5",   "1e-4",   "spine",    0, 1,  0),
        ]
        for ci, (cname, ftype, frate, bmin, bmax, emode, fu, fd, tgt_s) in enumerate(cases):
            m_csv = f"{CSV_WSL}/mon_{tag}_{ci}.csv"
            fl = ["-fault_type", ftype, "-fault_u", str(fu), "-fault_s", "0", "-fault_d", str(fd),
                  "-fault_rate", str(frate), "-fault_burst", "4.0"] if ftype != "none" else ["-fault_burst", "4.0"]
            args = [
                "-topo", g2b.TOPO_WSL, "-tm", WL_LOC_WSL, "-linkspeed", "400000",
                "-end", "66000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", "509", "-bg_loss_min", bmin, "-bg_loss_max", bmax,
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", "1500", "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", "959", "-epoch_csv", m_csv
            ] + tflags + fl
            jobs.append(("mon", ci, os.path.join(CSV_WIN, f"mon_{tag}_{ci}.csv"), args))

        meta = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            fmap = {ex.submit(g2b.run_htsim, j[3], 360): j for j in jobs}
            for fut in concurrent.futures.as_completed(fmap):
                j = fmap[fut]
                meta[(j[0], j[1])] = fut.result()

        cu_m, cu_d, cu_r = [], [], []
        cd_m, cd_d, cd_r = [], [], []
        cs_m, cs_d, cs_r = [], [], []
        for cseed in [401, 402]:
            sc, pr = parse_csv_llm(os.path.join(CSV_WIN, f"comm_{tag}_{cseed}.csv"), L=4, use_nack_sub=use_nack)
            a, b, c = g2b.extract_contrasts(sc, pr, "uplink", u0=0, L=4, S=4); cu_m.append(a); cu_d.append(b); cu_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "downlink", d0=1, L=4, S=4); cd_m.append(a); cd_d.append(b); cd_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "spine", L=4, S=4); cs_m.append(a); cs_d.append(b); cs_r.append(c)
        cu_m, cu_d, cu_r = np.vstack(cu_m), np.vstack(cu_d), np.vstack(cu_r)
        cd_m, cd_d, cd_r = np.vstack(cd_m), np.vstack(cd_d), np.vstack(cd_r)
        cs_m, cs_d, cs_r = np.vstack(cs_m), np.vstack(cs_d), np.vstack(cs_r)

        p_crit = 0.05 / 4.0
        print(f"  {'Case':<32} | {'Cyc':>3} | {'Silent':>6} | {'Flagged (M7)':<12} | {'Tgt p':>9} | {'Tgt t':>6} | {'Peer p':>8} | {'Verdict'}", flush=True)
        print("  " + "-" * 102, flush=True)
        for ci, (cname, ftype, frate, _, _, emode, fu, fd, tgt_s) in enumerate(cases):
            sc_m, pr_m = parse_csv_llm(os.path.join(CSV_WIN, f"mon_{tag}_{ci}.csv"), L=4, use_nack_sub=use_nack)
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
            print(f"  {cname:<32} | {len(mm):>3d} | {sil:>6d} | {str(fl):<12} | {tp:>9.5f} | {tt:>6.2f} | {bp:>8.5f} | {ok}", flush=True)
