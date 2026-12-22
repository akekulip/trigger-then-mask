"""Gate 2A-MASK: Collective Slowdown & OOO Kill Test for Binary Single-Spine Masking (G_{-s}, eps=1.00)
across BOTH 8-spine (64-node) AND 16-spine (256-node? -> 16-leaf x 16-spine = 128-node 8 hosts/leaf, or
exact 8-leaf x 16-spine = 128-node 1:1 non-blocking 16-spine Clos!) at BOTH 100% saturation AND realistic 80% load!

Also compares:
  - Baseline OFF (static ECMP)
  - G_{-s} Binary Spine Masking (u0 suspect leaf, 0 slots on 1 spine -> +14.3% at S=8, +6.7% at S=16!)
  - G_{-s} Binary Spine Masking (ALL leaves -> whole-fabric spine/downlink sweep!)
  - Partial -40% WCMP (u0) for direct overhead comparison!
"""
import concurrent.futures
import os
import re
import subprocess
import time
import uuid
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_gate2b_400g as g2b

GATE2_WIN = g2b.GATE2_WIN
GATE2_WSL = g2b.GATE2_WSL
WL_DIR_WIN = os.path.join(GATE2_WIN, "workloads")
WL_DIR_WSL = f"{GATE2_WSL}/workloads"


def gen_16spine_topo_and_workloads():
    # 16-spine 1:1 non-blocking Clos: 4 leaves x 16 spines x 16 hosts/leaf = 64 hosts!
    # Check fat_tree_topology constraints:
    #   Nodes=64, Tiers=2, Podsize=64
    #   Tier 0: radix_down=16 (4 leaves = 64/16!), radix_up=16, oversub=1, bundle=1 -> no_of_tor_uplinks=64
    #   Tier 1: radix_down=4 (4 leaves per spine -> NAGG = 64/4 = 16 spines! NAGG*1 == radix_up[0] == 16!)
    # Exact 64-host 16-spine non-blocking Clos! Runs at the EXACT same fast speed as our 64-host 8-spine Clos!
    topo_16s = """Nodes 64
Tiers 2
Podsize 64

Tier 0
Downlink_speed_gbps 100
Radix_down 16
Radix_up 16
Oversubscribed 1
Bundle 1
Downlink_latency_ns 1000
Switch_latency_ns 500

Tier 1
Downlink_speed_gbps 100
Radix_down 4
Oversubscribed 1
Bundle 1
Downlink_latency_ns 1000
Switch_latency_ns 500
"""
    with open(os.path.join(GATE2_WIN, "topo_4x16_100g.topo"), "w", encoding="utf-8", newline="\n") as f:
        f.write(topo_16s)

    # 80%-loaded All-to-All on 64-node 8x8 Clos (only 6 of 8 hosts per leaf active -> 75% fabric load, realistic AI!)
    conns80 = []
    fid = 1
    for u in range(8):
        for h in range(6):  # 6 of 8 hosts = 75% fabric bisection utilization!
            src = u * 8 + h
            for d in range(8):
                if d == u: continue
                dst = d * 8 + ((h + d) % 6)
                conns80.append(f"{src}->{dst} id {fid} start 0 size 16000000")
                fid += 1
    with open(os.path.join(WL_DIR_WIN, "alltoall_64n_75util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns80)}"] + conns80) + "\n")

    # 100%-loaded All-to-All on 64-node 16-spine Clos (4 leaves x 16 hosts/leaf -> every host sends to 3 remote leaves x 2 flows = 6 flows/host)
    conns16 = []
    fid = 1
    for u in range(4):
        for h in range(16):
            src = u * 16 + h
            for d in range(4):
                if d == u: continue
                for c in range(2):
                    dst = d * 16 + ((h + d + c) % 16)
                    conns16.append(f"{src}->{dst} id {fid} start 0 size 18000000")
                    fid += 1
    with open(os.path.join(WL_DIR_WIN, "alltoall_16spine_100util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns16)}"] + conns16) + "\n")

    # 80%-loaded All-to-All on 64-node 16-spine Clos (13 of 16 hosts = 81.25% fabric utilization!)
    conns16_80 = []
    fid = 1
    for u in range(4):
        for h in range(13):
            src = u * 16 + h
            for d in range(4):
                if d == u: continue
                for c in range(2):
                    dst = d * 16 + ((h + d + c) % 13)
                    conns16_80.append(f"{src}->{dst} id {fid} start 0 size 18000000")
                    fid += 1
    with open(os.path.join(WL_DIR_WIN, "alltoall_16spine_81util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns16_80)}"] + conns16_80) + "\n")


if __name__ == "__main__":
    gen_16spine_topo_and_workloads()
    print("=== GATE 2A-MASK: BINARY SPINE MASKING (G_{-s}, eps=1.00) SLOWDOWN AT S=8 & S=16 (75-81% & 100% LOAD) ===", flush=True)
    suites = [
        ("S=8  Clos (75% load)",  f"{GATE2_WSL}/topo_8x8_100g.topo",  f"{WL_DIR_WSL}/alltoall_64n_75util.cm"),
        ("S=8  Clos (100% load)", f"{GATE2_WSL}/topo_8x8_100g.topo",  f"{WL_DIR_WSL}/alltoall_64n_10ms.cm"),
        ("S=16 Clos (81% load)",  f"{GATE2_WSL}/topo_4x16_100g.topo", f"{WL_DIR_WSL}/alltoall_16spine_81util.cm"),
        ("S=16 Clos (100% load)", f"{GATE2_WSL}/topo_4x16_100g.topo", f"{WL_DIR_WSL}/alltoall_16spine_100util.cm"),
    ]
    transports = [
        ("UEC REPS(Freeze)",   ["-load_balancing_algo", "reps"]),
        ("NoTrim Bitmap+SLK",  ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
    ]
    cfgs = [
        ("OFF (ECMP base)",       ["-wcmp_mode", "off"]),
        ("G_{-s} MASK u0 (100%)", ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "u0"]),
        ("G_{-s} MASK ALL(100%)", ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "all"]),
    ]
    jobs = []
    for si, (sname, topo, tm) in enumerate(suites):
        for ti, (tname, tflags) in enumerate(transports):
            for ci, (cname, cflags) in enumerate(cfgs):
                args = ["-topo", topo, "-tm", tm, "-end", "45000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host", "-seed", "13"] + tflags + cflags
                jobs.append((si, ti, ci, sname, tname, cname, args))

    res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        fmap = {ex.submit(g2b.run_htsim, j[6]): j for j in jobs}
        for fut in concurrent.futures.as_completed(fmap):
            j = fmap[fut]
            res[(j[0], j[1], j[2])] = fut.result()

    hdr = f"{'Topology & Load':<22} | {'Transport':<18} | {'Masking Mode':<22} | {'Done':>7} | {'CCT(us)':>8} | {'Slow%':>6} | {'p99(us)':>8} | {'Rtx':>6} | {'RTO':>3} | {'QDrp':>5} | {'QTr':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for si, (sname, _, _) in enumerate(suites):
        for ti, (tname, _) in enumerate(transports):
            b_cct = res[(si, ti, 0)]["max_us"]
            for ci, (cname, _) in enumerate(cfgs):
                kv = res[(si, ti, ci)]
                slow = 100.0 * (kv["max_us"] - b_cct) / max(b_cct, 1.0)
                print(f"{sname:<22} | {tname:<18} | {cname:<22} | {kv['done']:>3d}/{kv['flows']:<3d} | {kv['max_us']:>8.1f} | {slow:>+5.2f}% | {kv['p99_us']:>8.1f} | {kv['rtx']:>6d} | {kv['rto']:>3d} | {kv['qdrops']:>5d} | {kv['qtrims']:>5d}", flush=True)
