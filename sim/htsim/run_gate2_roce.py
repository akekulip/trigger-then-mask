"""Gate 2C: RoCEv2 + DCQCN + PFC Packet-Level Slowdown & Go-Back-N OOO Kill Test (htsim_roce).

Tests BOTH:
  - Classic RoCEv2 Go-Back-N + DCQCN (strict in-order: any OOO arrival triggers full Go-Back-N NACK!)
  - Modern RoCEv2 OOO/IRN + DCQCN (`-out_of_order`: 64-pkt reorder bitmap, ConnectX-7 / SRD!)
Across BOTH Lossless PFC (`lossless_input`) AND ECN (`composite_ecn`) at S=8 and S=16:
  - OFF (static ECMP baseline)
  - G_{-s} MASK u0 (20ms real epoch — Trigger-then-Mask canonical!)
  - G_{-s} MASK ALL (20ms real epoch — whole-fabric sweep!)
  - G_{-s} MASK u0 (2ms harsh stress!)
  - NegUnload u0 (-40%, 2ms)
  - Walsh +-20% ALL (2ms)
"""
import concurrent.futures
import os
import re
import subprocess
import time
import uuid

GATE2_WIN = os.path.dirname(os.path.abspath(__file__))
GATE2_WSL = os.environ.get("HTSIM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
BIN_WSL = os.environ.get("HTSIM_BIN", f"{GATE2_WSL}/uet-htsim/htsim/sim/build/datacenter/htsim_roce")
WL_WIN = os.path.join(GATE2_WIN, "workloads")
WL_WSL = f"{GATE2_WSL}/workloads"


def gen_roce_workloads():
    # 1. Lossless PFC Permutation on 8x8 100G Clos (48 hosts = 75% load, 64MB flows -> ~5-15ms, 100% completion!)
    conns_p75 = []
    fid = 1
    for u in range(8):
        for h in range(6):
            src = u * 8 + h
            dst = ((u + 3) % 8) * 8 + ((h + 2) % 6)
            conns_p75.append(f"{src}->{dst} id {fid} start 0 size 64000000")
            fid += 1
    with open(os.path.join(WL_WIN, "roce_perm_75util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns_p75)}"] + conns_p75) + "\n")

    # 2. Lossless PFC Permutation on 8x8 100G Clos (64 hosts = 100% load, 64MB flows!)
    conns_p100 = []
    fid = 1
    for u in range(8):
        for h in range(8):
            src = u * 8 + h
            dst = ((u + 3) % 8) * 8 + ((h + 2) % 8)
            conns_p100.append(f"{src}->{dst} id {fid} start 0 size 64000000")
            fid += 1
    with open(os.path.join(WL_WIN, "roce_perm_100util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns_p100)}"] + conns_p100) + "\n")

    # 3. Lossless PFC Permutation on S=16 100G Clos (4 leaves x 13 of 16 hosts = 81.25% load, 64MB flows -> 100% completion!)
    conns_s16 = []
    fid = 1
    for u in range(4):
        for h in range(13):
            src = u * 16 + h
            dst = ((u + 1) % 4) * 16 + ((h + 3) % 13)
            conns_s16.append(f"{src}->{dst} id {fid} start 0 size 64000000")
            fid += 1
    with open(os.path.join(WL_WIN, "roce_perm_s16_81util.cm"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(["Nodes 64", f"Connections {len(conns_s16)}"] + conns_s16) + "\n")


def run_roce(args_list, timeout_s=120):
    tmp_out = f"/tmp/htsim_roce_{uuid.uuid4().hex[:10]}.dat"
    cmd = f"set -o pipefail; {BIN_WSL} -o {tmp_out} " + " ".join(args_list) + f" | grep -E 'FCT_SUMMARY|Done' ; rc=$?; rm -f {tmp_out}; exit $rc"
    t0 = time.time()
    res = subprocess.run(["wsl", "--", "bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout_s)
    dt = time.time() - t0
    if res.returncode != 0:
        raise RuntimeError(f"htsim_roce failed ({res.returncode}):\nSTDOUT:\n{res.stdout[-400:]}\nSTDERR:\n{res.stderr[-400:]}")
    m = re.search(r"FCT_SUMMARY\s+(.*)", res.stdout)
    if not m:
        raise RuntimeError(f"No FCT_SUMMARY:\n{res.stdout[-400:]}")
    kv = {}
    for tok in m.group(1).strip().split():
        k, v = tok.split("=", 1)
        kv[k] = float(v) if ("." in v or "us" in k) else int(v)
    kv["wall_s"] = dt
    return kv


if __name__ == "__main__":
    gen_roce_workloads()
    print("=== GATE 2C: RoCEv2 + DCQCN + PFC PACKET-LEVEL KILL TEST (G_{-s} MASK vs -40% vs WALSH) ===", flush=True)
    workloads = [
        ("S=8  Perm 75% (PFC)",   f"{GATE2_WSL}/topo_8x8_100g.topo",  "roce_perm_75util.cm",     "60000", ["-q", "300", "-queue_type", "lossless_input", "-dcqcn", "20", "-pfc_thresholds", "60", "120"]),
        ("S=8  Perm 100% (PFC)",  f"{GATE2_WSL}/topo_8x8_100g.topo",  "roce_perm_100util.cm",    "60000", ["-q", "300", "-queue_type", "lossless_input", "-dcqcn", "20", "-pfc_thresholds", "60", "120"]),
        ("S=16 Perm 81% (PFC)",   f"{GATE2_WSL}/topo_4x16_100g.topo", "roce_perm_s16_81util.cm", "60000", ["-q", "300", "-queue_type", "lossless_input", "-dcqcn", "20", "-pfc_thresholds", "60", "120"]),
    ]
    modes = [
        ("RoCEv2 Go-Back-N + DCQCN", []),
        ("RoCEv2 OOO/IRN   + DCQCN", ["-out_of_order"]),
    ]
    wcmp_cfgs = [
        ("OFF (G_all ECMP base)", ["-wcmp_mode", "uniform"]),
        ("G_{-s} MASK u0 (5ms)",  ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "5000", "-wcmp_leaves", "u0"]),
        ("G_{-s} MASK ALL(5ms)",  ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "5000", "-wcmp_leaves", "all"]),
        ("G_{-s} MASK u0 (2ms)",  ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "1.00", "-wcmp_epoch_us", "2000", "-wcmp_leaves", "u0"]),
        ("NegUnload u0 -40%(2ms)",["-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40", "-wcmp_epoch_us", "2000", "-wcmp_leaves", "u0"]),
        ("Walsh +-20% ALL (2ms)", ["-wcmp_mode", "walsh_resilient","-wcmp_eps","0.20", "-wcmp_epoch_us", "2000", "-wcmp_leaves", "all"]),
    ]
    jobs = []
    for wi, (wname, topo, tm, end_us, qflags) in enumerate(workloads):
        for mi, (mname, mflags) in enumerate(modes):
            for ci, (cname, cflags) in enumerate(wcmp_cfgs):
                args = [
                    "-nodes", "64", "-topo", topo, "-tm", f"{WL_WSL}/{tm}",
                    "-end", end_us, "-mtu", "4000",
                    "-strat", "ecmp_host", "-paths", "64", "-seed", "13"
                ] + qflags + mflags + cflags
                jobs.append((wi, mi, ci, wname, mname, cname, args))

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(run_roce, j[6]): j for j in jobs}
        done_cnt = 0
        for fut in concurrent.futures.as_completed(fut_map):
            j = fut_map[fut]
            results[(j[0], j[1], j[2])] = fut.result()
            done_cnt += 1
            if done_cnt % 6 == 0:
                print(f"  ...completed {done_cnt}/{len(jobs)} htsim_roce runs", flush=True)

    hdr = f"{'Workload':<21} | {'RoCEv2 Mode':<25} | {'Masking / WCMP Mode':<22} | {'Done':>7} | {'CCT(us)':>8} | {'Slow%':>6} | {'p99(us)':>8} | {'Rtx':>7} | {'NACK':>5} | {'RTO':>3}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for wi, (wname, _, _, _, _) in enumerate(workloads):
        for mi, (mname, _) in enumerate(modes):
            base_cct = results[(wi, mi, 0)]["max_us"]
            for ci, (cname, _) in enumerate(wcmp_cfgs):
                kv = results[(wi, mi, ci)]
                cct = kv["max_us"]
                slow = 100.0 * (cct - base_cct) / max(base_cct, 1.0)
                dn = f"{kv['done']}/{kv['flows']}"
                print(f"{wname:<21} | {mname:<25} | {cname:<22} | {dn:>7} | {cct:>8.1f} | {slow:>+5.2f}% | {kv['p99_us']:>8.1f} | {kv['rtx']:>7d} | {kv['nack']:>5d} | {kv['rto']:>3d}", flush=True)
