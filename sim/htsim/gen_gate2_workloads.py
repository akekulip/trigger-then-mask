"""Generate clean LF-only htsim traffic matrices for Gate 2 packet-level kill tests (64-node 8x8 Clos)."""
import os
import random

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workloads")
os.makedirs(OUT_DIR, exist_ok=True)


def write_lf(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def gen_alltoall_interleaf(fname, flow_bytes=8_000_000, n_nodes=64, hosts_per_leaf=8):
    """Every host sends to 1 peer on each of the other 7 leaves -> 448 concurrent inter-leaf flows!
    Total per host = 7 * flow_bytes (e.g., 56 MB/host -> ~5-6ms at 100G, or 280 MB/host -> ~25ms!).
    """
    conns = []
    fid = 1
    for src in range(n_nodes):
        u = src // hosts_per_leaf
        h = src % hosts_per_leaf
        for d in range(n_nodes // hosts_per_leaf):
            if d == u:
                continue
            dst = d * hosts_per_leaf + ((h + d) % hosts_per_leaf)
            conns.append(f"{src}->{dst} id {fid} start 0 size {flow_bytes}")
            fid += 1
    lines = [f"Nodes {n_nodes}", f"Connections {len(conns)}"] + conns
    write_lf(os.path.join(OUT_DIR, fname), lines)


def gen_permutation(fname, flow_bytes=120_000_000, n_nodes=64, hosts_per_leaf=8, seed=101):
    """64-node full-bisection inter-leaf permutation (1 heavy 100G elephant per host -> hardest OOO & congestion!)."""
    rng = random.Random(seed)
    # Pair leaf u -> (u + shift) % 8 with random host permutation
    conns = []
    fid = 1
    for u in range(n_nodes // hosts_per_leaf):
        d = (u + 3) % (n_nodes // hosts_per_leaf)
        dst_hosts = [d * hosts_per_leaf + h for h in range(hosts_per_leaf)]
        rng.shuffle(dst_hosts)
        for h in range(hosts_per_leaf):
            src = u * hosts_per_leaf + h
            dst = dst_hosts[h]
            conns.append(f"{src}->{dst} id {fid} start 0 size {flow_bytes}")
            fid += 1
    lines = [f"Nodes {n_nodes}", f"Connections {len(conns)}"] + conns
    write_lf(os.path.join(OUT_DIR, fname), lines)


def gen_allreduce_ring_stages(fname, stage_bytes=16_000_000, n_stages=6, n_nodes=64, hosts_per_leaf=8):
    """Multi-stage barrier-chained Ring AllReduce across all 64 GPUs (inter-leaf ring ordering!).
    Uses htsim trigger chains so any single straggler delays downstream stages — real collective tail sensitivity!
    """
    # Inter-leaf ring order: 0, 8, 16, 24, 32, 40, 48, 56, 1, 9, 17, ...
    ring = []
    for h in range(hosts_per_leaf):
        for u in range(n_nodes // hosts_per_leaf):
            ring.append(u * hosts_per_leaf + h)

    conns = []
    triggers = []
    fid = 1
    tid = 1
    prev_trig = {}  # node -> trigger_id that fires when node receives previous stage
    for st in range(n_stages):
        next_trig = {}
        for idx in range(n_nodes):
            src = ring[idx]
            dst = ring[(idx + 1) % n_nodes]
            line = f"{src}->{dst} id {fid}"
            if st == 0:
                line += " start 0"
            else:
                line += f" trigger {prev_trig[src]}"
            line += f" size {stage_bytes}"
            if st < n_stages - 1:
                line += f" send_done_trigger {tid}"
                triggers.append(f"trigger id {tid} oneshot")
                next_trig[dst] = tid
                tid += 1
            conns.append(line)
            fid += 1
        prev_trig = next_trig

    lines = [f"Nodes {n_nodes}", f"Connections {len(conns)}", f"Triggers {len(triggers)}"] + conns + triggers
    write_lf(os.path.join(OUT_DIR, fname), lines)


def gen_incast_plus_alltoall(fname, a2a_bytes=16_000_000, incast_bytes=2_000_000, n_nodes=64, hosts_per_leaf=8):
    """High-congestion mixed workload: 448-flow All-to-All PLUS 16-to-1 periodic incast bursts on Leaf 1!"""
    conns = []
    fid = 1
    for src in range(n_nodes):
        u = src // hosts_per_leaf
        h = src % hosts_per_leaf
        for d in range(n_nodes // hosts_per_leaf):
            if d == u:
                continue
            dst = d * hosts_per_leaf + ((h + d) % hosts_per_leaf)
            conns.append(f"{src}->{dst} id {fid} start 0 size {a2a_bytes}")
            fid += 1
    # Add 2 incast waves (at 2ms and 6ms) from 16 remote senders -> host 8 (on Leaf 1)
    for wave_us in (2000, 6000):
        for s_idx in range(16):
            src = (s_idx * 3) % n_nodes
            if src // hosts_per_leaf == 1:
                src = (src + 8) % n_nodes
            conns.append(f"{src}->8 id {fid} start {wave_us} size {incast_bytes}")
            fid += 1
    lines = [f"Nodes {n_nodes}", f"Connections {len(conns)}"] + conns
    write_lf(os.path.join(OUT_DIR, fname), lines)


if __name__ == "__main__":
    # Fast smoke + main collective slowdown benchmarks (~10-25ms simulated time at 100G)
    gen_alltoall_interleaf("alltoall_64n_10ms.cm", flow_bytes=16_000_000)      # 112 MB/host -> ~10ms
    gen_alltoall_interleaf("alltoall_64n_30ms.cm", flow_bytes=48_000_000)      # 336 MB/host -> ~30ms
    gen_alltoall_interleaf("alltoall_64n_100ms.cm", flow_bytes=160_000_000)    # 1.12 GB/host -> ~100ms (localization!)
    gen_permutation("perm_64n_15ms.cm", flow_bytes=180_000_000)                # 180 MB/host -> ~15ms
    gen_allreduce_ring_stages("allreduce_64n_6stage.cm", stage_bytes=20_000_000, n_stages=6)  # 6x20MB = 120MB -> ~11ms
    gen_incast_plus_alltoall("incast_a2a_64n.cm", a2a_bytes=16_000_000, incast_bytes=2_000_000)
    print("Generated 6 Gate-2 traffic matrices cleanly (LF endings) in", OUT_DIR)
