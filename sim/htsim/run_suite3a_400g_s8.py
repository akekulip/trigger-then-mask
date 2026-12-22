"""Suite 3A: Real-Scale S=8 400G htsim_uec End-to-End 0.1% Localization + Simultaneous 16:1 Incast Stress.

Closes the Gate 2B 48ms S=4 micro-trace gap cleanly inside official ultraethernet/uet-htsim:
  - Exact S=8 400G non-blocking Clos (4 leaves x 8 spines x 8 hosts/leaf = 32 hosts, 64 directed 400G links)
  - 75% fabric utilization (6 of 8 hosts/leaf active -> under G_{-s}, 75% * 8/7 = 85.7% < 100%, ZERO peer saturation!)
  - Real-scale epoch duration: 2.2 ms epoch (200 us settle > 3.5x min_rto -> 2.0 ms effective = ~18,000 pkts/uplink!)
    10 cycles x 8 spines x 2.2 ms = 176 ms simulated time (~1.8x larger packet budget per uplink AND 0 spurious S=4 SLEEK bursts!)
  - Tests BOTH:
      1. UEC REPS(Freeze) [Host-Only RTX - NACK, ZERO switch MIBs!]
      2. NoTrim Bitmap+SLEEK [ifOutDiscards MIB sub]
    across:
      - Healthy monitor (null)
      - Global 1.9x MULT shift (null)
      - Single Uplink 0->0 (0.1%)  <-- THE KEY GAP TO CLOSE!
      - Single Uplink 0->0 (0.1%) + Simultaneous 16:1 Incast Congestion Bursts!
      - Single Downlink 0->1 (0.1%)
      - Entire Spine 0 (0.1%)
"""
import concurrent.futures
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_gate2b_400g as g2b

G3_WIN = os.path.dirname(os.path.abspath(__file__))
G3_WSL = os.environ.get("HTSIM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
TOPO_WIN = os.path.join(G3_WIN, "topo_4x8_400g.topo")
TOPO_WSL = f"{G3_WSL}/topo_4x8_400g.topo"
WL_BASE_WIN = os.path.join(G3_WIN, "a2a_32n_s8_75util.cm")
WL_BASE_WSL = f"{G3_WSL}/a2a_32n_s8_75util.cm"
WL_INC_WIN = os.path.join(G3_WIN, "a2a_32n_s8_75util_incast.cm")
WL_INC_WSL = f"{G3_WSL}/a2a_32n_s8_75util_incast.cm"
CSV_WIN = os.path.join(G3_WIN, "traces_3a_s8")
CSV_WSL = f"{G3_WSL}/traces_3a_s8"
os.makedirs(CSV_WIN, exist_ok=True)


def gen_s8_400g_assets():
    topo_txt = """Nodes 32
Tiers 2
Podsize 32

Tier 0
Downlink_speed_gbps 400
Radix_down 8
Radix_up 8
Oversubscribed 1
Bundle 1
Downlink_latency_ns 1000
Switch_latency_ns 500

Tier 1
Downlink_speed_gbps 400
Radix_down 4
Oversubscribed 1
Bundle 1
Downlink_latency_ns 1000
Switch_latency_ns 500
"""
    with open(TOPO_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write(topo_txt)

    # 75% fabric utilization: 6 of 8 hosts per leaf active -> each host sends to 3 remote leaves x 2 flows = 6 flows/host
    # Total 24 * 6 = 144 flows! At 400G = 50 GB/s per host, for 200ms -> 10 GB/host -> 1.8 GB per flow so flows never finish early!
    conns = []
    fid = 1
    for u in range(4):
        for h in range(6):
            src = u * 8 + h
            for d in range(4):
                if d == u:
                    continue
                for cp in range(2):
                    dst = d * 8 + ((h + d + cp) % 6)
                    conns.append(f"{src}->{dst} id {fid} start 0 size 1800000000")
                    fid += 1
    with open(WL_BASE_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 32", f"Connections {len(conns)}"] + conns) + "\n")

    # Same + periodic 16:1 incast waves onto host 15 (on Leaf 1, unused idle host 7!) every 15ms!
    # 16 senders from leaves 0,2,3 blast 2MB bursts simultaneously into host 15 -> real queue drops/trims on Leaf 1!
    conns_inc = list(conns)
    for wave_ms in range(10, 180, 15):
        st_us = wave_ms * 1000
        senders = [u * 8 + h for u in [0, 2, 3] for h in range(6)][:16]
        for s_host in senders:
            conns_inc.append(f"{s_host}->15 id {fid} start {st_us} size 2000000")
            fid += 1
    with open(WL_INC_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 32", f"Connections {len(conns_inc)}"] + conns_inc) + "\n")


if __name__ == "__main__":
    gen_s8_400g_assets()
    if len(sys.argv) > 1 and sys.argv[1] == "calib":
        # Quick calibration: 185ms sim time (10 cycles x 8 spines x 2.2ms = 176ms) on REPS
        csv_p = f"{CSV_WSL}/calib.csv"
        t0 = time.time()
        kv = g2b.run_htsim([
            "-topo", TOPO_WSL, "-tm", WL_BASE_WSL, "-linkspeed", "400000",
            "-end", "45000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
            "-seed", "101", "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
            "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
            "-wcmp_epoch_us", "2200", "-wcmp_settle_us", "200", "-wcmp_leaves", "u0",
            "-wcmp_seed", "501", "-epoch_csv", csv_p,
            "-load_balancing_algo", "reps",
            "-fault_type", "uplink", "-fault_u", "0", "-fault_s", "0", "-fault_rate", "0.001"
        ], timeout_s=300)
        print(f"CALIB 45ms@S=8 400G -> wall={time.time()-t0:.1f}s kv={kv}", flush=True)
        sys.exit(0)

    # Full Suite 3A! Epoch = 1700 us (200 us settle -> 1500 us eff -> ~14,000 pkts/uplink/ep; 10 cyc x 8 spines = 136ms, end=142ms)
    # Wait: scale epoch & end based on argv if passed!
    ep_us = int(sys.argv[1]) if len(sys.argv) > 1 else 1700
    n_cyc_target = 10
    end_us = (n_cyc_target * 8 + 2) * ep_us + 1000
    print(f"=== SUITE 3A: S=8 400G htsim_uec END-TO-END 0.1% LOCALIZATION + 16:1 INCAST (ep={ep_us}us, end={end_us/1000:.1f}ms) ===", flush=True)
    rng = np.random.default_rng(3031)

    for tname, tflags, use_nack in [
        ("UEC REPS(Freeze) [Host RTX-NACK]",    ["-load_balancing_algo", "reps"], True),
        ("NoTrim Bitmap+SLEEK [ifOutDiscards]", ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"], False),
    ]:
        print(f"\nTransport: {tname}", flush=True)
        tag = "reps" if use_nack else "bmap"
        jobs = []
        # 2 commissioning traces (all leaves masking -> gives clean baseline for u0, downlink, and spine!)
        for cseed in [301, 302]:
            c_csv = f"{CSV_WSL}/comm_{tag}_{cseed}.csv"
            args = [
                "-topo", TOPO_WSL, "-tm", WL_BASE_WSL, "-linkspeed", "400000",
                "-end", str(end_us), "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", str(cseed), "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", str(ep_us), "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", str(cseed + 500), "-epoch_csv", c_csv
            ] + tflags
            jobs.append(("comm", cseed, os.path.join(CSV_WIN, f"comm_{tag}_{cseed}.csv"), args))

        cases = [
            ("Healthy monitor (null)",          WL_BASE_WSL, "none",     0.0,   "1e-5",   "1e-4",   "uplink",   0, 1, -1, "u0"),
            ("Global 1.9x MULT shift (null)",   WL_BASE_WSL, "none",     0.0,   "1.9e-5", "1.9e-4", "spine",    0, 1, -1, "all"),
            ("Uplink 0->0 (0.1%) [S=8]",        WL_BASE_WSL, "uplink",   0.001, "1e-5",   "1e-4",   "uplink",   0, 1,  0, "u0"),
            ("Uplink 0->0 (0.1%) + 16:1 Incast",WL_INC_WSL,  "uplink",   0.001, "1e-5",   "1e-4",   "uplink",   0, 1,  0, "u0"),
            ("Downlink 0->1 (0.1%) [S=8]",      WL_BASE_WSL, "downlink", 0.001, "1e-5",   "1e-4",   "downlink", 0, 1,  0, "all"),
            ("Entire Spine 0 (0.1%) [S=8]",     WL_BASE_WSL, "spine",    0.001, "1e-5",   "1e-4",   "spine",    0, 1,  0, "all"),
        ]
        for ci, (cname, wl_use, ftype, frate, bmin, bmax, emode, fu, fd, tgt_s, lmask) in enumerate(cases):
            m_csv = f"{CSV_WSL}/mon_{tag}_{ci}.csv"
            fl = ["-fault_type", ftype, "-fault_u", str(fu), "-fault_s", "0", "-fault_d", str(fd),
                  "-fault_rate", str(frate), "-fault_burst", "4.0"] if ftype != "none" else ["-fault_burst", "4.0"]
            args = [
                "-topo", TOPO_WSL, "-tm", wl_use, "-linkspeed", "400000",
                "-end", str(end_us), "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", "409", "-bg_loss_min", bmin, "-bg_loss_max", bmax,
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00",
                "-wcmp_epoch_us", str(ep_us), "-wcmp_settle_us", "200", "-wcmp_leaves", lmask,
                "-wcmp_seed", "909", "-epoch_csv", m_csv
            ] + tflags + fl
            jobs.append(("mon", ci, os.path.join(CSV_WIN, f"mon_{tag}_{ci}.csv"), args))

        meta = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            fmap = {ex.submit(g2b.run_htsim, j[3], 600): j for j in jobs}
            for fut in concurrent.futures.as_completed(fmap):
                j = fmap[fut]
                meta[(j[0], j[1])] = fut.result()

        cu_m, cu_d, cu_r = [], [], []
        cd_m, cd_d, cd_r = [], [], []
        cs_m, cs_d, cs_r = [], [], []
        for cseed in [301, 302]:
            sc, pr = g2b.parse_csv(os.path.join(CSV_WIN, f"comm_{tag}_{cseed}.csv"), L=4, use_nack_sub=use_nack)
            a, b, c = g2b.extract_contrasts(sc, pr, "uplink", u0=0, L=4, S=8); cu_m.append(a); cu_d.append(b); cu_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "downlink", d0=1, L=4, S=8); cd_m.append(a); cd_d.append(b); cd_r.append(c)
            a, b, c = g2b.extract_contrasts(sc, pr, "spine", L=4, S=8); cs_m.append(a); cs_d.append(b); cs_r.append(c)
        cu_m, cu_d, cu_r = np.vstack(cu_m), np.vstack(cu_d), np.vstack(cu_r)
        cd_m, cd_d, cd_r = np.vstack(cd_m), np.vstack(cd_d), np.vstack(cd_r)
        cs_m, cs_d, cs_r = np.vstack(cs_m), np.vstack(cs_d), np.vstack(cs_r)

        p_crit = 0.05 / 8.0
        print(f"  {'Case':<34} | {'Cyc':>3} | {'Silent':>6} | {'QDrp/Tr':>7} | {'Flagged (M7)':<12} | {'Tgt p':>9} | {'Tgt t':>6} | {'Peer p':>8} | {'Verdict'}", flush=True)
        print("  " + "-" * 116, flush=True)
        for ci, (cname, _, ftype, frate, _, _, emode, fu, fd, tgt_s, _) in enumerate(cases):
            sc_m, pr_m = g2b.parse_csv(os.path.join(CSV_WIN, f"mon_{tag}_{ci}.csv"), L=4, use_nack_sub=use_nack)
            mm, md, mr = g2b.extract_contrasts(sc_m, pr_m, emode, u0=fu, d0=fd, L=4, S=8)
            cm, cd, cr = (cu_m, cu_d, cu_r) if emode == "uplink" else ((cd_m, cd_d, cd_r) if emode == "downlink" else (cs_m, cs_d, cs_r))
            fl, ps, ts = [], [], []
            for s in range(8):
                p1, tv = g2b.m7_component_p(mm[:, s], cm[:, s], rng, p_crit)
                p2, _ = g2b.m7_component_p(md[:, s], cd[:, s], rng, p_crit)
                p_fin = max(p1, p2)
                if emode == "spine":
                    p3, _ = g2b.m7_component_p(mr[:, s], cr[:, s], rng, p_crit)
                    p_fin = max(p_fin, p3)
                ps.append(p_fin); ts.append(tv)
                if p_fin <= p_crit:
                    fl.append(s)
            m_info = meta[("mon", ci)]
            sil = m_info["silent"]
            qdt = m_info["qtrims"] if use_nack else m_info["qdrops"]
            if tgt_s >= 0:
                tp, tt = ps[tgt_s], ts[tgt_s]
                bp = min(ps[s] for s in range(8) if s != tgt_s)
                ok = "EXACT PASS" if fl == [tgt_s] else ("HIT+EXTRA" if tgt_s in fl else "MISS")
            else:
                tp, tt, bp = min(ps), max(ts), min(ps)
                ok = "CLEAN NULL" if not fl else "FALSE ALARM"
            print(f"  {cname:<34} | {len(mm):>3d} | {sil:>6d} | {qdt:>7d} | {str(fl):<12} | {tp:>9.5f} | {tt:>6.2f} | {bp:>8.5f} | {ok}", flush=True)
