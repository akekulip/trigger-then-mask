"""CloudLab Hardware Microbenchmark #1 & #2: Atomic G_all <-> G_{-s} Flip Latency, Zero-Drop, & OOO Audit.

Modes:
  --mode rx       Run on each receiver host h1 (spine 0), h2 (spine 1), h3 (spine 2)
                  Binds 0.0.0.0:9000 (or loopback VIP 10.100.0.10), logs (seq, flow_id, tx_ns, rx_ns) to CSV.
  --mode tx       Run on sender host h0: blasts sequenced 4 KiB UDP frames across 64 distinct source ports
                  (uniform 5-tuple ECMP spray across all 3 next-hops) to 10.100.0.10:9000.
  --mode ctrl     Run on SONiC switch (or over SSH): executes N randomized G_all <-> G_{-s} atomic APP_DB
                  flips, logging exact (epoch, masked_s, t_cmd_start_ns, t_cmd_done_ns) to flips.csv.
  --mode analyze  Merges rx_s0.csv, rx_s1.csv, rx_s2.csv + flips.csv to compute:
                  (1) Control-plane commit latency (p50/p95/p99 ms)
                  (2) Hardware data-plane cutover latency & apply jitter (last packet on masked spine!)
                  (3) Exact dropped packet count across all transitions (verifying 0 drops!)
                  (4) Exact per-flow out-of-order count & max reorder distance!
  --mode selftest Runs an automated local verification test (synthetic packets + transitions) with zero hardware.
"""
import argparse
import csv
import math
import os
import random
import socket
import struct
import subprocess
import time
from collections import defaultdict

HDR_FMT = "!QHQ"  # seq (uint64), flow_id (uint16), tx_ns (uint64) -> 18 bytes
HDR_SZ = struct.calcsize(HDR_FMT)


def run_rx(bind_ip, port, spine_id, out_csv, duration_s):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)
    sock.bind((bind_ip, port))
    sock.settimeout(0.5)
    rows = []
    t_end = time.time() + duration_s
    while time.time() < t_end:
        try:
            data, _ = sock.recvfrom(4200)
            rx_ns = time.time_ns()
            if len(data) >= HDR_SZ:
                seq, fid, tx_ns = struct.unpack_from(HDR_FMT, data, 0)
                rows.append((seq, fid, spine_id, tx_ns, rx_ns))
        except socket.timeout:
            continue
    sock.close()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "flow_id", "spine_id", "tx_ns", "rx_ns"])
        w.writerows(rows)
    print(f"[rx s={spine_id}] captured {len(rows)} packets -> {out_csv}", flush=True)


def run_tx(dst_ip, dst_port, n_flows, pps, pkt_bytes, duration_s, base_sport=20000):
    socks = []
    for f in range(n_flows):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", base_sport + f))
        socks.append(s)
    pad = b"X" * max(0, pkt_bytes - HDR_SZ)
    interval_ns = int(1e9 / max(pps, 1))
    seq = 0
    t0 = time.time_ns()
    t_end = t0 + int(duration_s * 1e9)
    next_tx = t0
    while True:
        now = time.time_ns()
        if now >= t_end:
            break
        if now < next_tx:
            if next_tx - now > 200_000:
                time.sleep((next_tx - now - 100_000) / 1e9)
            continue
        fid = seq % n_flows
        pkt = struct.pack(HDR_FMT, seq, fid, now) + pad
        socks[fid].sendto(pkt, (dst_ip, dst_port))
        seq += 1
        next_tx += interval_ns
    for s in socks:
        s.close()
    print(f"[tx] sent {seq} packets ({seq/max(duration_s,1e-6):.0f} pps, {n_flows} flows)", flush=True)


def run_ctrl(prefix, nexthops, ifnames, epoch_ms, n_flips, out_csv, dry_run=False):
    S = len(nexthops)
    rng = random.Random(42)
    rows = []
    # Precompute Redis APP_DB arguments for G_all and each G_{-s}
    groups = {-1: (",".join(nexthops), ",".join(ifnames))}
    for s in range(S):
        nhs = [nexthops[j] for j in range(S) if j != s]
        ifs = [ifnames[j] for j in range(S) if j != s]
        groups[s] = (",".join(nhs), ",".join(ifs))

    schedule = []
    while len(schedule) < n_flips:
        perm = list(range(S))
        rng.shuffle(perm)
        schedule.extend(perm)
    schedule = schedule[:n_flips]

    for ep, masked_s in enumerate(schedule):
        nh_str, if_str = groups[masked_s]
        t_start = time.time_ns()
        if not dry_run:
            subprocess.run(
                ["redis-cli", "-n", "0", "HSET", f"ROUTE_TABLE:{prefix}",
                 "nexthop", nh_str, "ifname", if_str],
                check=True, stdout=subprocess.DEVNULL
            )
        t_done = time.time_ns()
        rows.append((ep, masked_s, t_start, t_done))
        time.sleep(epoch_ms / 1000.0)

    # Restore G_all cleanly
    if not dry_run:
        nh_str, if_str = groups[-1]
        subprocess.run(
            ["redis-cli", "-n", "0", "HSET", f"ROUTE_TABLE:{prefix}",
             "nexthop", nh_str, "ifname", if_str],
            check=True, stdout=subprocess.DEVNULL
        )
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "masked_s", "t_cmd_start_ns", "t_cmd_done_ns"])
        w.writerows(rows)
    print(f"[ctrl] completed {len(rows)} atomic G_{{-s}} flips -> {out_csv}", flush=True)


def pct(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def analyze(rx_csvs, flips_csv, settle_ms=5.0):
    pkts = []
    for path in rx_csvs:
        with open(path, "r") as f:
            for r in csv.DictReader(f):
                pkts.append((int(r["seq"]), int(r["flow_id"]), int(r["spine_id"]), int(r["tx_ns"]), int(r["rx_ns"])))
    flips = []
    with open(flips_csv, "r") as f:
        for r in csv.DictReader(f):
            flips.append((int(r["epoch"]), int(r["masked_s"]), int(r["t_cmd_start_ns"]), int(r["t_cmd_done_ns"])))

    if not pkts or not flips:
        raise RuntimeError("Empty packet or flip log!")

    # 1. Exact packet drop count (global sequence gap analysis)
    seqs = sorted(p[0] for p in pkts)
    min_s, max_s = seqs[0], seqs[-1]
    expected = max_s - min_s + 1
    unique_rx = len(set(seqs))
    dropped = expected - unique_rx

    # 2. Per-flow reordering analysis (ordered by rx_ns!)
    by_flow = defaultdict(list)
    for seq, fid, sid, tx_ns, rx_ns in pkts:
        by_flow[fid].append((rx_ns, seq))
    ooo_pkts = 0
    max_reorder_dist = 0
    for fid, evs in by_flow.items():
        evs.sort(key=lambda x: x[0])
        hi = -1
        for _, seq in evs:
            if seq < hi:
                ooo_pkts += 1
                max_reorder_dist = max(max_reorder_dist, hi - seq)
            else:
                hi = seq

    # 3. Control-plane commit latency & data-plane cutover latency
    cp_ms = [(td - ts) / 1e6 for _, _, ts, td in flips]
    pkts_by_tx = sorted(pkts, key=lambda x: x[3])
    dp_cutover_ms = []
    leak_after_settle = 0
    total_post_settle = 0
    for idx, (ep, ms, ts, td) in enumerate(flips):
        t_next = flips[idx + 1][2] if idx + 1 < len(flips) else (ts + 20_000_000)
        last_masked_rx = None
        for seq, fid, sid, tx_ns, rx_ns in pkts_by_tx:
            if tx_ns < ts or tx_ns >= t_next:
                continue
            if tx_ns >= ts + int(settle_ms * 1e6):
                total_post_settle += 1
                if sid == ms:
                    leak_after_settle += 1
            if sid == ms and tx_ns < ts + int(settle_ms * 2e6):
                last_masked_rx = tx_ns
        if last_masked_rx is not None:
            dp_cutover_ms.append((last_masked_rx - ts) / 1e6)
        else:
            dp_cutover_ms.append(0.0)

    print("=== CLOUDLAB SONiC HARDWARE MICROBENCHMARK SUMMARY ===")
    print(f"  Transitions analyzed       : {len(flips)}")
    print(f"  Packets captured / expected: {unique_rx} / {expected}  (DROPPED = {dropped}, {100*dropped/max(expected,1):.5f}%)")
    print(f"  Per-flow OOO packets       : {ooo_pkts} ({1e6*ooo_pkts/max(unique_rx,1):.1f} ppm), max reorder dist = {max_reorder_dist}")
    print(f"  Control-plane commit (ms)  : p50={pct(cp_ms,0.50):.3f}  p95={pct(cp_ms,0.95):.3f}  p99={pct(cp_ms,0.99):.3f}")
    print(f"  Data-plane cutover (ms)    : p50={pct(dp_cutover_ms,0.50):.3f}  p95={pct(dp_cutover_ms,0.95):.3f}  p99={pct(dp_cutover_ms,0.99):.3f}")
    print(f"  Masked-spine leak >{settle_ms:.0f}ms   : {leak_after_settle} / {total_post_settle} ({100*leak_after_settle/max(total_post_settle,1):.4f}%)")
    return dropped, ooo_pkts, leak_after_settle


def selftest():
    """Verify analyzer math locally using synthetic 3-spine packets + simulated 1.4ms SAI cutover lag."""
    import tempfile
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as td:
        flips_csv = os.path.join(td, "flips.csv")
        rx_csvs = [os.path.join(td, f"rx_s{s}.csv") for s in range(3)]
        t0 = 1_700_000_000_000_000_000
        flips = []
        for ep in range(20):
            ts = t0 + ep * 20_000_000
            cmd_lat = int(rng.uniform(0.3, 0.9) * 1e6)
            flips.append((ep, ep % 3, ts, ts + cmd_lat))
        with open(flips_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "masked_s", "t_cmd_start_ns", "t_cmd_done_ns"])
            w.writerows(flips)

        by_s = {0: [], 1: [], 2: []}
        seq = 0
        for ep, ms, ts, td_ns in flips:
            hw_apply = ts + int(rng.uniform(0.8, 1.8) * 1e6)  # realistic 0.8-1.8ms Broadcom SAI apply!
            prev_ms = (ep - 1) % 3 if ep > 0 else -1
            for k in range(200):
                tx_ns = ts + k * 100_000
                fid = k % 32
                active_mask = ms if tx_ns >= hw_apply else prev_ms
                avail = [s for s in range(3) if s != active_mask]
                sid = avail[fid % len(avail)]
                rx_ns = tx_ns + 5_000 + (3_000 if sid == 1 else 0)
                by_s[sid].append((seq, fid, sid, tx_ns, rx_ns))
                seq += 1
        for s in range(3):
            with open(rx_csvs[s], "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["seq", "flow_id", "spine_id", "tx_ns", "rx_ns"])
                w.writerows(by_s[s])

        dropped, ooo, leak = analyze(rx_csvs, flips_csv, settle_ms=5.0)
        assert dropped == 0, f"Expected 0 drops, got {dropped}"
        assert leak == 0, f"Expected 0 leak after 5ms settle, got {leak}"
        print("[SELFTEST PASS] bench_flip_latency.py verified cleanly!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["rx", "tx", "ctrl", "analyze", "selftest"])
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--dst", default="10.100.0.10")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--spine-id", type=int, default=0)
    ap.add_argument("--flows", type=int, default=64)
    ap.add_argument("--pps", type=int, default=50000)
    ap.add_argument("--bytes", type=int, default=4096)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--epoch-ms", type=float, default=20.0)
    ap.add_argument("--flips", type=int, default=200)
    ap.add_argument("--prefix", default="10.100.0.0/24")
    ap.add_argument("--nexthops", default="10.10.1.2,10.10.2.2,10.10.3.2")
    ap.add_argument("--ifnames", default="Ethernet4,Ethernet8,Ethernet12")
    ap.add_argument("--out", default="out.csv")
    ap.add_argument("--rx-csvs", nargs="*", default=[])
    ap.add_argument("--flips-csv", default="flips.csv")
    ap.add_argument("--settle-ms", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.mode == "rx":
        run_rx(args.bind, args.port, args.spine_id, args.out, args.duration)
    elif args.mode == "tx":
        run_tx(args.dst, args.port, args.flows, args.pps, args.bytes, args.duration)
    elif args.mode == "ctrl":
        run_ctrl(args.prefix, args.nexthops.split(","), args.ifnames.split(","),
                 args.epoch_ms, args.flips, args.out, args.dry_run)
    elif args.mode == "analyze":
        analyze(args.rx_csvs, args.flips_csv, args.settle_ms)
    elif args.mode == "selftest":
        selftest()
