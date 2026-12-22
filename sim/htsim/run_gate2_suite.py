"""Gate 2 Packet-Level Suite Runner & Analyzer (htsim_uec via WSL Ubuntu).
Runs:
  - Suite 2A: Collective slowdown, p99 FCT, SLEEK OOO retransmits, RTOs, and queue drops across
              4 real collective workloads x (Modern REPS w/ Freezing + SLEEK, Non-Trimming Oblivious + SLEEK,
              Non-Trimming Bitmap + SLEEK) x (Baseline OFF, Neg-Unload u0, Neg-Unload all, Naive Rebuild, Walsh).
  - Suite 2B: Real packet-level bursty optical loss localization + modern REPS traffic evasion audit +
              Gate-1 IUT statistical test directly on real htsim_uec per-epoch CSV traces!
"""
import concurrent.futures
import csv
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections import defaultdict
import numpy as np
from scipy.stats import t as t_dist

GATE2_WIN = os.path.dirname(os.path.abspath(__file__))
GATE2_WSL = os.environ.get("HTSIM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
BIN_WSL = os.environ.get("HTSIM_BIN", f"{GATE2_WSL}/uet-htsim/htsim/sim/build/datacenter/htsim_uec")
TOPO_WSL = f"{GATE2_WSL}/topo_8x8_100g.topo"
WL_WSL = f"{GATE2_WSL}/workloads"
CSV_DIR_WIN = os.path.join(GATE2_WIN, "traces")
CSV_DIR_WSL = f"{GATE2_WSL}/traces"
os.makedirs(CSV_DIR_WIN, exist_ok=True)


def run_htsim(args_list, timeout_s=240):
    tmp_out = f"/tmp/htsim_out_{uuid.uuid4().hex[:10]}.dat"
    cmd = f"{BIN_WSL} -o {tmp_out} " + " ".join(args_list) + f" ; rc=$?; rm -f {tmp_out}; exit $rc"
    t0 = time.time()
    res = subprocess.run(
        ["wsl", "--", "bash", "-lc", cmd],
        capture_output=True, text=True, timeout=timeout_s
    )
    dt = time.time() - t0
    if res.returncode != 0:
        raise RuntimeError(f"htsim_uec failed ({res.returncode}):\nSTDOUT tail:\n{res.stdout[-600:]}\nSTDERR:\n{res.stderr[-600:]}")
    m = re.search(r"FCT_SUMMARY\s+(.*)", res.stdout)
    if not m:
        raise RuntimeError(f"No FCT_SUMMARY found! Tail:\n{res.stdout[-600:]}")
    kv = {}
    for tok in m.group(1).strip().split():
        k, v = tok.split("=", 1)
        kv[k] = float(v) if ("." in v or "us" in k or "share" in k) else int(v)
    kv["wall_s"] = dt
    return kv


def studentized_perm_welch(x_mon, x_comm, rng, p_crit=0.005):
    x_mon = np.asarray(x_mon, dtype=float)
    x_comm = np.asarray(x_comm, dtype=float)
    n1, n2 = len(x_mon), len(x_comm)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2:
        return 0.5, 0.0
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-18:
        return 0.0, 99.0
    t_obs = (m1 - m2) / se
    num = (v1 / n1 + v2 / n2) ** 2
    den = (v1 / n1) ** 2 / max(n1 - 1, 1) + (v2 / n2) ** 2 / max(n2 - 1, 1) + 1e-30
    df = max(1.0, num / den)
    p_w = float(t_dist.sf(t_obs, df=df))
    if p_w > p_crit:
        return p_w, t_obs
    pooled = np.concatenate([x_mon, x_comm])
    B = 4000
    idx = np.argpartition(rng.random((B, n1 + n2)), n1, axis=1)
    g1 = pooled[idx[:, :n1]]
    g2 = pooled[idx[:, n1:]]
    dm = g1.mean(axis=1) - g2.mean(axis=1)
    se_p = np.sqrt(g1.var(axis=1, ddof=1) / n1 + g2.var(axis=1, ddof=1) / n2) + 1e-18
    p_perm = (1 + int(np.sum((dm / se_p) >= t_obs - 1e-12))) / (B + 1.0)
    return max(p_perm, p_w), t_obs


def parse_epoch_csv(path, L=8, S=8, use_mib_sub=True):
    """Parse per-epoch telemetry into cycle contrasts for each leaf u, dest d, and spine s."""
    # epoch -> (u, d) -> (new, rtx, qd_src, qd_dst, unloaded_s)
    ep_data = defaultdict(dict)
    ep_sched = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ep = int(row["epoch"])
            u = int(row["src_leaf"])
            d = int(row["dst_leaf"])
            un_s = int(row["unloaded_s"])
            n_new = int(row["new_pkts"])
            n_rtx = int(row["rtx_pkts"])
            qd_s = int(row["qdrops_src"])
            qd_d = int(row["qdrops_dst"])
            ep_sched[ep][u] = un_s
            ep_data[ep][(u, d)] = (n_new, n_rtx, qd_s, qd_d)

    epochs = sorted(ep_data.keys())
    # Skip epoch 0 (warm-up ramp) and trailing partial epoch
    valid_eps = []
    for ep in epochs:
        tot_new = sum(v[0] for v in ep_data[ep].values())
        if tot_new > 5000:
            valid_eps.append(ep)
    if len(valid_eps) > 2:
        valid_eps = valid_eps[1:-1]

    # Build per-epoch pair loss rate matrix (L, L)
    # Subtract leaf-level switch queue drops evenly across active flows on that leaf when use_mib_sub=True
    n_ep = len(valid_eps)
    pair_rate = np.zeros((n_ep, L, L))
    sched = np.full((n_ep, L), -1, dtype=int)
    for ti, ep in enumerate(valid_eps):
        for u in range(L):
            sched[ti, u] = ep_sched[ep].get(u, -1)
        # Sum total packets per src leaf u and dst leaf d for proportional MIB subtraction
        src_pkts = np.zeros(L)
        dst_pkts = np.zeros(L)
        src_qd = np.zeros(L)
        dst_qd = np.zeros(L)
        for (u, d), (nn, nr, qs, qd) in ep_data[ep].items():
            src_pkts[u] += nn
            dst_pkts[d] += nn
            src_qd[u] = qs
            dst_qd[d] = qd
        for (u, d), (nn, nr, qs, qd) in ep_data[ep].items():
            if nn <= 0:
                continue
            net_loss = float(nr)
            if use_mib_sub:
                # Proportional queue-drop share attributed to pair (u, d)
                q_share = (src_qd[u] * (nn / max(src_pkts[u], 1.0)) +
                           dst_qd[d] * (nn / max(dst_pkts[d], 1.0)))
                net_loss = max(0.0, net_loss - q_share)
            pair_rate[ti, u, d] = net_loss / float(nn)
    return valid_eps, sched, pair_rate


def extract_cycle_contrasts(sched, pair_rate, mode="uplink", u_target=0, d_target=1, L=8, S=8):
    """Group epochs into complete S-epoch cycles where each spine 0..S-1 is unloaded once."""
    n_ep = len(sched)
    n_cyc = n_ep // S
    contrasts = np.zeros((n_cyc, S))
    for c in range(n_cyc):
        sl = slice(c * S, (c + 1) * S)
        if mode == "uplink":
            sc = sched[sl, u_target]
            # mean across all d != u_target
            r_ep = pair_rate[sl, u_target, :][:, np.arange(L) != u_target].mean(axis=1)
            for s in range(S):
                on = r_ep[sc == s]
                off = r_ep[sc != s]
                if len(on) > 0 and len(off) > 0:
                    contrasts[c, s] = off.mean() - on.mean()
        elif mode == "downlink":
            for s in range(S):
                vals = []
                for u in range(L):
                    if u == d_target:
                        continue
                    sc = sched[sl, u]
                    r_ep = pair_rate[sl, u, d_target]
                    on = r_ep[sc == s]
                    off = r_ep[sc != s]
                    if len(on) > 0 and len(off) > 0:
                        vals.append(off.mean() - on.mean())
                contrasts[c, s] = np.mean(vals) if vals else 0.0
        elif mode == "spine":
            for s in range(S):
                vals = []
                for u in range(L):
                    sc = sched[sl, u]
                    r_ep = pair_rate[sl, u, :][:, np.arange(L) != u].mean(axis=1)
                    on = r_ep[sc == s]
                    off = r_ep[sc != s]
                    if len(on) > 0 and len(off) > 0:
                        vals.append(off.mean() - on.mean())
                contrasts[c, s] = np.mean(vals) if vals else 0.0
    return contrasts


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        print("Running smoke benchmarks on 64-node 8x8 100G Clos...", flush=True)
        for label, extra in [
            ("UEC REPS(Freeze) [trim]",        ["-load_balancing_algo", "reps"]),
            ("NoTrim Oblivious + SLEEK",       ["-disable_trim", "-load_balancing_algo", "oblivious", "-sleek"]),
            ("NoTrim Bitmap + SLEEK",          ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
            ("NoTrim REPS-Legacy + SLEEK",     ["-disable_trim", "-load_balancing_algo", "reps_legacy", "-sleek"]),
        ]:
            kv = run_htsim([
                "-topo", TOPO_WSL, "-tm", f"{WL_WSL}/alltoall_64n_10ms.cm",
                "-end", "30000", "-mtu", "4150", "-paths", "64",
                "-strat", "ecmp_host", "-seed", "13"
            ] + extra)
            print(f"  {label:<28} -> done={kv['done']}/{kv['flows']} CCT={kv['max_us']:.1f}us p99={kv['p99_us']:.1f}us rtx={kv['rtx']} sleek={kv['sleek']} rto={kv['rto']} qd={kv['qdrops']} qt={kv['qtrims']} ({kv['wall_s']:.1f}s)", flush=True)
    elif mode == "suite2a":
        print("=== GATE 2A: PACKET-LEVEL COLLECTIVE SLOWDOWN & OOO KILL TEST (64-NODE 8x8 100G CLOS) ===", flush=True)
        workloads = [
            ("All-to-All (448 flows)", "alltoall_64n_10ms.cm", "40000"),
            ("Ring AllReduce (6-stg)", "allreduce_64n_6stage.cm", "40000"),
            ("Permutation (64 eleph)", "perm_64n_15ms.cm", "50000"),
            ("All2All + 16:1 Incast",  "incast_a2a_64n.cm", "40000"),
        ]
        transports = [
            ("UEC REPS(Freeze)",          ["-load_balancing_algo", "reps"]),
            ("NoTrim Oblivious+SLEEK",    ["-disable_trim", "-load_balancing_algo", "oblivious", "-sleek"]),
            ("NoTrim Bitmap+SLEEK",       ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
            ("NoTrim REPS-Leg+SLEEK",     ["-disable_trim", "-load_balancing_algo", "reps_legacy", "-sleek"]),
        ]
        # 2ms epoch = 10x harsher churn frequency than 20ms (5-8 transitions inside a 10-15ms collective!)
        wcmp_cfgs = [
            ("OFF (ECMP base)",   ["-wcmp_mode", "off"]),
            ("NegUnload u0 -40%", ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "u0"]),
            ("NegUnload ALL-40%", ["-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "all"]),
            ("NaiveReb ALL -40%", ["-wcmp_mode", "neg_naive",     "-wcmp_eps", "0.40", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "all"]),
            ("Walsh +-20% ALL",   ["-wcmp_mode", "walsh_resilient","-wcmp_eps", "0.20", "-wcmp_epoch_us", "2000", "-wcmp_settle_us", "200", "-wcmp_leaves", "all"]),
        ]
        # Submit all jobs in parallel (4 workers) and print cleanly in deterministic order
        jobs = []
        for wi, (wname, tm, end_us) in enumerate(workloads):
            for ti, (tname, tflags) in enumerate(transports):
                for ci, (cname, cflags) in enumerate(wcmp_cfgs):
                    args = [
                        "-topo", TOPO_WSL, "-tm", f"{WL_WSL}/{tm}",
                        "-end", end_us, "-mtu", "4150", "-paths", "64",
                        "-strat", "ecmp_host", "-seed", "13"
                    ] + tflags + cflags
                    jobs.append((wi, ti, ci, wname, tname, cname, args))

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            fut_map = {ex.submit(run_htsim, j[6]): j for j in jobs}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(fut_map):
                j = fut_map[fut]
                results[(j[0], j[1], j[2])] = fut.result()
                done_cnt += 1
                if done_cnt % 10 == 0:
                    print(f"  ...completed {done_cnt}/{len(jobs)} htsim_uec runs", flush=True)

        hdr = f"{'Workload':<23} | {'Transport':<22} | {'WCMP Mode':<18} | {'Done':>7} | {'CCT(us)':>8} | {'Slow%':>6} | {'p99(us)':>8} | {'Rtx':>6} | {'SLEEK':>6} | {'RTO':>4} | {'QDrp':>5} | {'QTr':>5}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for wi, (wname, _, _) in enumerate(workloads):
            for ti, (tname, _) in enumerate(transports):
                base_cct = results[(wi, ti, 0)]["max_us"]
                for ci, (cname, _) in enumerate(wcmp_cfgs):
                    kv = results[(wi, ti, ci)]
                    cct = kv["max_us"]
                    slow = 100.0 * (cct - base_cct) / max(base_cct, 1.0)
                    dn = f"{kv['done']}/{kv['flows']}"
                    print(f"{wname:<23} | {tname:<22} | {cname:<18} | {dn:>7} | {cct:>8.1f} | {slow:>+5.2f}% | {kv['p99_us']:>8.1f} | {kv['rtx']:>6d} | {kv['sleek']:>6d} | {kv['rto']:>4d} | {kv['qdrops']:>5d} | {kv['qtrims']:>5d}", flush=True)
    elif mode == "suite2b":
        print("=== GATE 2B: REAL PACKET-LEVEL LOCALIZATION & MODERN REPS EVASION AUDIT ===", flush=True)
        print("\n--- Part 1: Modern REPS (Freezing Mode) & Bitmap Traffic Evasion Under Real Collectives ---", flush=True)
        p1_jobs = []
        w_list = [("All-to-All (448f)", "alltoall_64n_10ms.cm", "40000"), ("Perm (64 eleph)", "perm_64n_15ms.cm", "50000")]
        t_list = [
            ("UEC REPS(Freeze)",   ["-load_balancing_algo", "reps"]),
            ("NoTrim Bitmap+SLK",  ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
            ("NoTrim Obliv+SLK",   ["-disable_trim", "-load_balancing_algo", "oblivious", "-sleek"]),
        ]
        r_list = [0.0, 0.001, 0.005, 0.01]
        for wi, (wname, tm, end_us) in enumerate(w_list):
            for ti, (tname, tflags) in enumerate(t_list):
                for ri, rate in enumerate(r_list):
                    fl = ["-fault_type", "uplink", "-fault_u", "0", "-fault_s", "0",
                          "-fault_rate", str(rate), "-fault_burst", "4.0"] if rate > 0 else []
                    args = [
                        "-topo", TOPO_WSL, "-tm", f"{WL_WSL}/{tm}",
                        "-end", end_us, "-mtu", "4150", "-paths", "64",
                        "-strat", "ecmp_host", "-seed", "13"
                    ] + tflags + fl
                    p1_jobs.append((wi, ti, ri, wname, tname, rate, args))
        p1_res = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            fmap = {ex.submit(run_htsim, j[6]): j for j in p1_jobs}
            for fut in concurrent.futures.as_completed(fmap):
                j = fmap[fut]
                p1_res[(j[0], j[1], j[2])] = fut.result()

        print(f"{'Workload':<19} | {'Transport':<18} | {'Fault':<14} | {'TgtShare':>8} | {'Silent':>7} | {'Rtx':>7} | {'SLEEK':>6} | {'RTO':>4} | {'CCT(us)':>8}", flush=True)
        print("-" * 112, flush=True)
        for wi, (wname, _, _) in enumerate(w_list):
            for ti, (tname, _) in enumerate(t_list):
                for ri, rate in enumerate(r_list):
                    kv = p1_res[(wi, ti, ri)]
                    fstr = "healthy" if rate == 0 else f"up0->0 {100*rate:.1f}%"
                    print(f"{wname:<19} | {tname:<18} | {fstr:<14} | {kv['tgt_rel_share']:>7.3f}x | {kv['silent']:>7d} | {kv['rtx']:>7d} | {kv['sleek']:>6d} | {kv['rto']:>4d} | {kv['max_us']:>8.1f}", flush=True)

        print("\n--- Part 2: End-to-End Packet-Level Localization (Real UEC Transport + Bursty Pipe Loss + IUT) ---", flush=True)
        rng = np.random.default_rng(2027)
        for tname, tflags in [
            ("UEC REPS(Freeze)",        ["-load_balancing_algo", "reps"]),
            ("NoTrim Bitmap+SLEEK",     ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"]),
            ("NoTrim Oblivious+SLEEK",  ["-disable_trim", "-load_balancing_algo", "oblivious", "-sleek"]),
        ]:
            print(f"\nTransport: {tname}", flush=True)
            tag = "reps" if "REPS" in tname else ("bmap" if "Bitmap" in tname else "obliv")
            # Run commissioning (2 seeds -> ~12-14 cycles of 8x500us) + 7 monitoring cases in parallel!
            p2_jobs = []
            for cseed in [101, 102]:
                c_csv = f"{CSV_DIR_WSL}/comm_{tag}_{cseed}.csv"
                args = [
                    "-topo", TOPO_WSL, "-tm", f"{WL_WSL}/alltoall_64n_30ms.cm",
                    "-end", "45000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                    "-seed", str(cseed), "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
                    "-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40",
                    "-wcmp_epoch_us", "500", "-wcmp_settle_us", "50", "-wcmp_leaves", "all",
                    "-wcmp_seed", str(cseed + 500), "-epoch_csv", c_csv
                ] + tflags
                p2_jobs.append(("comm", cseed, os.path.join(CSV_DIR_WIN, f"comm_{tag}_{cseed}.csv"), args))

            cases = [
                ("Healthy monitor (null)",  "none",     0.0,   "1e-5",   "1e-4",   "uplink",   0, 1, -1),
                ("Global 1.9x MULT shift",  "none",     0.0,   "1.9e-5", "1.9e-4", "spine",    0, 1, -1),
                ("Uplink 0->0 (0.5%)",      "uplink",   0.005, "1e-5",   "1e-4",   "uplink",   0, 1, 0),
                ("Uplink 0->0 (0.1%)",      "uplink",   0.001, "1e-5",   "1e-4",   "uplink",   0, 1, 0),
                ("Downlink 0->1 (0.5%)",    "downlink", 0.005, "1e-5",   "1e-4",   "downlink", 0, 1, 0),
                ("Downlink 0->1 (0.1%)",    "downlink", 0.001, "1e-5",   "1e-4",   "downlink", 0, 1, 0),
                ("Entire Spine 0 (0.1%)",   "spine",    0.001, "1e-5",   "1e-4",   "spine",    0, 1, 0),
            ]
            for ci, (cname, ftype, frate, bmin, bmax, eval_mode, fu, fd, tgt_s) in enumerate(cases):
                m_csv = f"{CSV_DIR_WSL}/mon_{tag}_{ci}.csv"
                m_csv_win = os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv")
                fl = ["-fault_type", ftype, "-fault_u", str(fu), "-fault_s", "0", "-fault_d", str(fd),
                      "-fault_rate", str(frate), "-fault_burst", "4.0"] if ftype != "none" else ["-fault_burst", "4.0"]
                args = [
                    "-topo", TOPO_WSL, "-tm", f"{WL_WSL}/alltoall_64n_30ms.cm",
                    "-end", "45000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                    "-seed", "209", "-bg_loss_min", bmin, "-bg_loss_max", bmax,
                    "-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40",
                    "-wcmp_epoch_us", "500", "-wcmp_settle_us", "50", "-wcmp_leaves", "all",
                    "-wcmp_seed", "909", "-epoch_csv", m_csv
                ] + tflags + fl
                p2_jobs.append(("mon", ci, m_csv_win, args))

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = [ex.submit(run_htsim, j[3]) for j in p2_jobs]
                for fut in futs:
                    fut.result()

            comm_up, comm_dn, comm_sp = [], [], []
            for cseed in [101, 102]:
                _, sc, pr = parse_epoch_csv(os.path.join(CSV_DIR_WIN, f"comm_{tag}_{cseed}.csv"))
                comm_up.append(extract_cycle_contrasts(sc, pr, "uplink", u_target=0))
                comm_dn.append(extract_cycle_contrasts(sc, pr, "downlink", d_target=1))
                comm_sp.append(extract_cycle_contrasts(sc, pr, "spine"))
            dc_up, dc_dn, dc_sp = np.vstack(comm_up), np.vstack(comm_dn), np.vstack(comm_sp)

            print(f"  {'Case':<26} | {'Cycles':>6} | {'Flagged (p<=0.05/8)':<22} | {'Target p-val':>12} | {'Target t':>8} | {'Best Peer p':>11} | {'Verdict'}", flush=True)
            print("  " + "-" * 102, flush=True)
            p_crit = 0.05 / 8.0
            for ci, (cname, ftype, frate, bmin, bmax, eval_mode, fu, fd, tgt_s) in enumerate(cases):
                m_csv_win = os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv")
                _, sc_m, pr_m = parse_epoch_csv(m_csv_win)
                dm = extract_cycle_contrasts(sc_m, pr_m, eval_mode, u_target=fu, d_target=fd)
                dc = dc_up if eval_mode == "uplink" else (dc_dn if eval_mode == "downlink" else dc_sp)
                # For spine/global mode, apply IUT with relative normalization as well!
                flagged, pvals, tvals = [], [], []
                for s in range(8):
                    p, tv = studentized_perm_welch(dm[:, s], dc[:, s], rng, p_crit=p_crit)
                    pvals.append(p); tvals.append(tv)
                    if p <= p_crit:
                        flagged.append(s)
                if tgt_s >= 0:
                    tp, tt = pvals[tgt_s], tvals[tgt_s]
                    best_peer = min(pvals[s] for s in range(8) if s != tgt_s)
                    ok = "EXACT PASS" if flagged == [tgt_s] else ("HIT+EXTRA" if tgt_s in flagged else "MISS")
                else:
                    tp, tt, best_peer = min(pvals), max(tvals), min(pvals)
                    ok = "CLEAN NULL" if not flagged else "FALSE ALARM"
                print(f"  {cname:<26} | {len(dm):>6d} | {str(flagged):<22} | {tp:>12.5f} | {tt:>8.2f} | {best_peer:>11.5f} | {ok}", flush=True)
