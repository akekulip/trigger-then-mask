"""Gate 2B (400G Real Packet-Level End-to-End Localization Verification in htsim_uec).

Key physics fixes from initial 500us@100G diagnostic:
  1. Real 400 Gbps 4x4 Clos (16 hosts, 4 leaves x 4 spines, 32 directed 400G links):
     - Each 1.2ms epoch (200us settle > 3.5x min_rto -> ZERO inter-epoch RTO bleed!) carries ~12,000 pkts/uplink!
     - 10 full monitoring cycles (n1=10, matching upgraded M7!) = 48ms simulated time (~30s wall-clock/run!).
  2. Host-only (RTX - NACK) silent loss extraction for UEC trimming mode (UEC REPS w/ Freezing):
     - Exact per-flow subtraction of congestion trims (NACKs) directly at host NIC — ZERO switch MIB polling needed!
     - Plus standard (RTX - ifOutDiscards) for Non-Trimming Bitmap+SLEEK (Tomahawk 5 fixed-function mode)!
  3. Upgraded M7 detector (Hsu-Scheffe df + Median-Peer + Exact Sign-Flip + Two-Regime IUT) run directly
     on real htsim_uec packet traces across Healthy, Global 1.9x shift, Uplink 0.5%/0.1%, Downlink 0.5%/0.1%,
     and Internal Spine 0 0.1%!
"""
import concurrent.futures
import csv
import math
import os
import re
import subprocess
import time
import uuid
from collections import defaultdict
import numpy as np
from scipy.stats import t as t_dist

GATE2_WIN = os.path.dirname(os.path.abspath(__file__))
GATE2_WSL = os.environ.get("HTSIM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
BIN_WSL = os.environ.get("HTSIM_BIN", f"{GATE2_WSL}/uet-htsim/htsim/sim/build/datacenter/htsim_uec")
TOPO_WSL = f"{GATE2_WSL}/topo_4x4_400g.topo"
WL_WIN = os.path.join(GATE2_WIN, "workloads", "alltoall_16n_400g_55ms.cm")
WL_WSL = f"{GATE2_WSL}/workloads/alltoall_16n_400g_55ms.cm"
CSV_DIR_WIN = os.path.join(GATE2_WIN, "traces_400g")
CSV_DIR_WSL = f"{GATE2_WSL}/traces_400g"
os.makedirs(CSV_DIR_WIN, exist_ok=True)


def gen_400g_workload():
    # 16 hosts (4 per leaf), each host sends to 3 remote-leaf peers x 4 parallel flows = 12 flows/host (192 flows total!)
    # At 400G = 50 GB/s per host, 55ms -> 2.75 GB/host -> ~230 MB per flow!
    conns = []
    fid = 1
    for src in range(16):
        u = src // 4
        h = src % 4
        for d in range(4):
            if d == u:
                continue
            for copy in range(4):
                dst = d * 4 + ((h + d + copy) % 4)
                conns.append(f"{src}->{dst} id {fid} start 0 size 230000000")
                fid += 1
    lines = ["Nodes 16", f"Connections {len(conns)}"] + conns
    with open(WL_WIN, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def run_htsim(args_list, timeout_s=240):
    tmp_out = f"/tmp/htsim_400g_{uuid.uuid4().hex[:10]}.dat"
    cmd = f"set -o pipefail; {BIN_WSL} -o {tmp_out} " + " ".join(args_list) + f" | grep -E 'FCT_SUMMARY|Done|New:' ; rc=$?; rm -f {tmp_out}; exit $rc"
    t0 = time.time()
    res = subprocess.run(["wsl", "--", "bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout_s)
    dt = time.time() - t0
    if res.returncode != 0:
        raise RuntimeError(f"htsim_uec failed ({res.returncode}):\nSTDOUT:\n{res.stdout[-500:]}\nSTDERR:\n{res.stderr[-500:]}")
    m = re.search(r"FCT_SUMMARY\s+(.*)", res.stdout)
    if not m:
        raise RuntimeError(f"No FCT_SUMMARY:\n{res.stdout[-500:]}")
    kv = {}
    for tok in m.group(1).strip().split():
        k, v = tok.split("=", 1)
        kv[k] = float(v) if ("." in v or "us" in k or "share" in k) else int(v)
    kv["wall_s"] = dt
    return kv


def parse_csv(path, L=4, use_nack_sub=True):
    ep_data, ep_sched = defaultdict(dict), defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ep, u, d = int(r["epoch"]), int(r["src_leaf"]), int(r["dst_leaf"])
            ep_sched[ep][u] = int(r["unloaded_s"])
            ep_data[ep][(u, d)] = (int(r["new_pkts"]), int(r["rtx_pkts"]), int(r["nacks"]),
                                   int(r["qdrops_src"]), int(r["qdrops_dst"]))
    eps = [ep for ep in sorted(ep_data) if sum(v[0] for v in ep_data[ep].values()) > 20000]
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
            if nn <= 0:
                continue
            if use_nack_sub:
                net = max(0.0, float(nr - nk))
            else:
                qsh = src_qd[u] * (nn / max(src_pkts[u], 1.0)) + dst_qd[d] * (nn / max(dst_pkts[d], 1.0))
                net = max(0.0, float(nr) - qsh)
            pr[ti, u, d] = net / float(nn)
    return sc, pr


def extract_contrasts(sc, pr, mode, u0=0, d0=1, L=4, S=4):
    nc = len(sc) // S
    c_mean = np.zeros((nc, S))
    c_med = np.zeros((nc, S))
    c_rel = np.zeros((nc, S))
    for c in range(nc):
        sl = slice(c * S, (c + 1) * S)
        for s in range(S):
            if mode == "uplink":
                r = pr[sl, u0, :][:, np.arange(L) != u0].mean(axis=1)
                on, off = r[sc[sl, u0] == s], r[sc[sl, u0] != s]
                if len(on) and len(off):
                    c_mean[c, s] = off.mean() - on.mean()
                    c_med[c, s] = np.median(off) - on.mean()
                    c_rel[c, s] = c_mean[c, s] / (r.mean() + 1e-9)
            elif mode == "downlink":
                vm, vd, vb = [], [], []
                for u in range(L):
                    if u == d0:
                        continue
                    r = pr[sl, u, d0]
                    on, off = r[sc[sl, u] == s], r[sc[sl, u] != s]
                    if len(on) and len(off):
                        vm.append(off.mean() - on.mean())
                        vd.append(np.median(off) - on.mean())
                        vb.append(r.mean())
                if vm:
                    c_mean[c, s] = np.mean(vm)
                    c_med[c, s] = np.mean(vd)
                    c_rel[c, s] = c_mean[c, s] / (np.mean(vb) + 1e-9)
            elif mode == "spine":
                vm, vd, vb = [], [], []
                for u in range(L):
                    r = pr[sl, u, :][:, np.arange(L) != u].mean(axis=1)
                    on, off = r[sc[sl, u] == s], r[sc[sl, u] != s]
                    if len(on) and len(off):
                        vm.append(off.mean() - on.mean())
                        vd.append(np.median(off) - on.mean())
                        vb.append(r.mean())
                if vm:
                    c_mean[c, s] = np.mean(vm)
                    c_med[c, s] = np.mean(vd)
                    c_rel[c, s] = c_mean[c, s] / (np.mean(vb) + 1e-9)
    return c_mean, c_med, c_rel


def m7_component_p(x_mon, x_comm, rng, p_crit=0.0125):
    """Upgraded M7 test component: Hsu-Scheffe df=min(n1-1,n2-1) + Studentized Perm + m1 > 0 + Exact Sign-Flip."""
    n1, n2 = len(x_mon), len(x_comm)
    m1, m2 = float(x_mon.mean()), float(x_comm.mean())
    if m1 <= m2 or m1 <= 0.0:
        return 0.5, 0.0
    v1, v2 = float(x_mon.var(ddof=1)), float(x_comm.var(ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se <= 1e-18:
        return 0.0, 99.0
    t_obs = (m1 - m2) / se
    # Hsu-Scheffe exact df = min(n1 - 1, n2 - 1)
    p_hsu = float(t_dist.sf(t_obs, df=min(n1 - 1, n2 - 1)))
    # Exact/MC sign-flip on shifted monitoring contrasts (kills left-skew & Rademacher bombs!)
    d = x_mon - m2
    if n1 <= 12:
        # Exact 2^n1 sign-flip!
        signs = ((np.arange(1 << n1)[:, None] >> np.arange(n1)) & 1) * 2 - 1
        flips = signs * d[None, :]
        fm = flips.mean(axis=1)
        fse = np.sqrt(flips.var(axis=1, ddof=1) / n1 + v2 / n2) + 1e-18
        p_flip = float(np.mean((fm / fse) >= t_obs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(4000, n1))
        flips = signs * d[None, :]
        fm = flips.mean(axis=1)
        fse = np.sqrt(flips.var(axis=1, ddof=1) / n1 + v2 / n2) + 1e-18
        p_flip = (1 + int(np.sum((fm / fse) >= t_obs - 1e-12))) / 4001.0
    # Chung-Romano Studentized permutation
    pooled = np.concatenate([x_mon, x_comm])
    B = 4000
    idx = np.argpartition(rng.random((B, n1 + n2)), n1, axis=1)
    g1, g2 = pooled[idx[:, :n1]], pooled[idx[:, n1:]]
    dm = g1.mean(axis=1) - g2.mean(axis=1)
    sep = np.sqrt(g1.var(axis=1, ddof=1) / n1 + g2.var(axis=1, ddof=1) / n2) + 1e-18
    p_perm = (1 + int(np.sum((dm / sep) >= t_obs - 1e-12))) / (B + 1.0)
    return max(p_hsu, p_flip, p_perm), t_obs


if __name__ == "__main__":
    gen_400g_workload()
    print("=== GATE 2B (400G REAL PACKET-LEVEL LOCALIZATION WITH M7 + HOST (RTX-NACK) & MIB SUB) ===", flush=True)
    rng = np.random.default_rng(2028)

    for tname, tflags, use_nack in [
        ("UEC REPS(Freeze) [Host RTX-NACK]",      ["-load_balancing_algo", "reps"], True),
        ("NoTrim Bitmap+SLEEK [ifOutDiscards]",   ["-disable_trim", "-load_balancing_algo", "bitmap", "-sleek"], False),
    ]:
        print(f"\nTransport: {tname}", flush=True)
        tag = "reps" if use_nack else "bmap"
        # 1200us epoch, 200us settle (>3.5x min_rto at 400G!), 50ms end -> ~40 epochs = 10 full cycles of 4 spines!
        jobs = []
        for cseed in [101, 102]:
            c_csv = f"{CSV_DIR_WSL}/comm_{tag}_{cseed}.csv"
            args = [
                "-topo", TOPO_WSL, "-tm", WL_WSL, "-linkspeed", "400000",
                "-end", "52000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", str(cseed), "-bg_loss_min", "1e-5", "-bg_loss_max", "1e-4", "-fault_burst", "4.0",
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40",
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
                "-topo", TOPO_WSL, "-tm", WL_WSL, "-linkspeed", "400000",
                "-end", "52000", "-mtu", "4150", "-paths", "64", "-strat", "ecmp_host",
                "-seed", "209", "-bg_loss_min", bmin, "-bg_loss_max", bmax,
                "-wcmp_mode", "neg_resilient", "-wcmp_eps", "0.40",
                "-wcmp_epoch_us", "1200", "-wcmp_settle_us", "200", "-wcmp_leaves", "all",
                "-wcmp_seed", "909", "-epoch_csv", m_csv
            ] + tflags + fl
            jobs.append(("mon", ci, os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv"), args))

        meta = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            fmap = {ex.submit(run_htsim, j[3]): j for j in jobs}
            for fut in concurrent.futures.as_completed(fmap):
                j = fmap[fut]
                meta[(j[0], j[1])] = fut.result()

        # Stack commissioning cycles
        cu_m, cu_d, cu_r = [], [], []
        cd_m, cd_d, cd_r = [], [], []
        cs_m, cs_d, cs_r = [], [], []
        for cseed in [101, 102]:
            sc, pr = parse_csv(os.path.join(CSV_DIR_WIN, f"comm_{tag}_{cseed}.csv"), L=4, use_nack_sub=use_nack)
            a, b, c = extract_contrasts(sc, pr, "uplink", u0=0, L=4, S=4); cu_m.append(a); cu_d.append(b); cu_r.append(c)
            a, b, c = extract_contrasts(sc, pr, "downlink", d0=1, L=4, S=4); cd_m.append(a); cd_d.append(b); cd_r.append(c)
            a, b, c = extract_contrasts(sc, pr, "spine", L=4, S=4); cs_m.append(a); cs_d.append(b); cs_r.append(c)
        cu_m, cu_d, cu_r = np.vstack(cu_m), np.vstack(cu_d), np.vstack(cu_r)
        cd_m, cd_d, cd_r = np.vstack(cd_m), np.vstack(cd_d), np.vstack(cd_r)
        cs_m, cs_d, cs_r = np.vstack(cs_m), np.vstack(cs_d), np.vstack(cs_r)

        p_crit = 0.05 / 4.0
        print(f"  {'Case':<26} | {'Cyc':>3} | {'Silent':>6} | {'Flagged (M7)':<14} | {'Target p':>10} | {'Target t':>8} | {'Best Peer p':>11} | {'Verdict'}", flush=True)
        print("  " + "-" * 102, flush=True)
        for ci, (cname, ftype, frate, bmin, bmax, emode, fu, fd, tgt_s) in enumerate(cases):
            sc_m, pr_m = parse_csv(os.path.join(CSV_DIR_WIN, f"mon_{tag}_{ci}.csv"), L=4, use_nack_sub=use_nack)
            mm, md, mr = extract_contrasts(sc_m, pr_m, emode, u0=fu, d0=fd, L=4, S=4)
            cm, cd, cr = (cu_m, cu_d, cu_r) if emode == "uplink" else ((cd_m, cd_d, cd_r) if emode == "downlink" else (cs_m, cs_d, cs_r))
            fl, ps, ts = [], [], []
            for s in range(4):
                p1, tv = m7_component_p(mm[:, s], cm[:, s], rng, p_crit)
                p2, _ = m7_component_p(md[:, s], cd[:, s], rng, p_crit)
                p_fin = max(p1, p2)
                if emode == "spine":
                    p3, _ = m7_component_p(mr[:, s], cr[:, s], rng, p_crit)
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
