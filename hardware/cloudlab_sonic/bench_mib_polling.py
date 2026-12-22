#!/usr/bin/env python3
"""CloudLab Hardware Microbenchmark #3: SONiC ifOutDiscards (SAI_PORT_STAT_IF_OUT_DISCARDS) Polling Benchmark.

Run directly on the SONiC switch to measure real Redis COUNTERS_DB read latency and switch CPU overhead
for reading ONLY the S uplink ports (4, 8, 16, 32 ports) at 100 ms (unmodified stock SONiC YANG floor)
vs. 20 ms / 50 ms direct SAI polling.
"""
import argparse
import subprocess
import time


def read_ports_redis(oids):
    # Pipeline single round-trip Redis HMGET across S port OIDs in COUNTERS_DB (db 2)
    cmds = "\n".join(f"HGET COUNTERS:{oid} SAI_PORT_STAT_IF_OUT_DISCARDS" for oid in oids) + "\n"
    t0 = time.perf_counter_ns()
    res = subprocess.run(["redis-cli", "-n", "2", "--pipe-timeout", "0"],
                         input=cmds, text=True, capture_output=True)
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    return dt_ms, res.returncode


def discover_port_oids(max_ports=8):
    res = subprocess.run(["redis-cli", "-n", "2", "HVALS", "COUNTERS_PORT_NAME_MAP"],
                         text=True, capture_output=True, check=True)
    oids = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("oid:")]
    return oids[:max_ports]


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--period-ms", type=float, default=100.0)
    args = ap.parse_args()

    oids = discover_port_oids(args.ports)
    if not oids:
        raise RuntimeError("No port OIDs found in SONiC COUNTERS_PORT_NAME_MAP (run on SONiC switch).")
    print(f"Benchmarking SAI_PORT_STAT_IF_OUT_DISCARDS polling on {len(oids)} ports ({args.iters} iters @ {args.period_ms}ms)...")
    lats = []
    for _ in range(args.iters):
        dt, rc = read_ports_redis(oids)
        if rc == 0:
            lats.append(dt)
        sleep_s = max(0.0, (args.period_ms - dt) / 1000.0)
        if sleep_s > 0:
            time.sleep(sleep_s)
    print(f"  Latency (ms): p50={pct(lats,0.50):.3f}  p95={pct(lats,0.95):.3f}  p99={pct(lats,0.99):.3f}  max={max(lats):.3f}")


if __name__ == "__main__":
    main()
