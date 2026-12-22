# CloudLab Utah Fixed-Function SONiC Microbenchmark Runbook

This turnkey kit measures the **exact 4 physical hardware metrics** needed to complete the **Trigger-then-Mask** SIGCOMM/NSDI paper on an unmodified fixed-function Broadcom/NVIDIA SONiC switch at CloudLab Utah.

## Hardware Topology (`cloudlab_utah_sonic_profile.py`)
- **1 Fixed-Function Switch (`sonic-sw`):** Dell S4048-ON (Broadcom Trident 2) or Mellanox MSN2410 (NVIDIA Spectrum-1), booted with community SONiC.
- **4 Bare-Metal Hosts (`h0..h3`):** `h0` (sender + 64-flow 5-tuple sprayer) connected to `sonic-sw`; `h1, h2, h3` act as $S = 3$ ECMP next-hop spines receiving `10.100.0.10/32` (configured as a loopback VIP on all 3 receivers).

## Day-1 Step-by-Step Commands (~2 Hours Total)

### Step 1: Create & Instantiate Profile on CloudLab
1. Go to `https://www.cloudlab.us/manage_profile.php` -> **Create Experiment Profile** -> upload `cloudlab_utah_sonic_profile.py`.
2. Reserve a 4-hour window at **Utah** with `dell-s4048` + `xl170` (or `mellanox-msn2410` + `c6525-25g`).
3. Boot `sonic-sw` with the latest community SONiC image (`sonic-broadcom.bin` or `sonic-mellanox.bin`).

### Step 2: Configure Hosts (`h0..h3`) and SONiC Switch (`sonic-sw`)
On `h0` (sender):
```bash
sudo ip route replace 10.100.0.0/24 via 10.10.0.1
```
On each receiver `h1`, `h2`, `h3` (adds shared ECMP destination VIP `10.100.0.10/32` and turns off rp_filter):
```bash
sudo ip addr add 10.100.0.10/32 dev lo
sudo sysctl -w net.ipv4.conf.all.rp_filter=0 net.ipv4.conf.default.rp_filter=0
```
On `sonic-sw` (check `show interfaces status` first and export `PORT_H0..PORT_H3` if ports differ):
```bash
bash setup_sonic_ecmp.sh
```

### Step 3: Microbenchmark 1 & 2 — Atomic Pointer-Flip Latency, Zero-Drop, & OOO
1. Sync host clocks with `chrony`/`ptp4l` (or use `h0` tx timestamps + receiver seq gaps).
2. Start receivers simultaneously on `h1` (`--spine-id 0`), `h2` (`--spine-id 1`), `h3` (`--spine-id 2`):
   ```bash
   python3 bench_flip_latency.py --mode rx --spine-id 0 --duration 15 --out rx_s0.csv
   ```
3. Start sender on `h0` (`50k pps` × `4 KiB` = `1.64 Gbps` sustained, `64` hashed flows):
   ```bash
   python3 bench_flip_latency.py --mode tx --dst 10.100.0.10 --flows 64 --pps 50000 --bytes 4096 --duration 12
   ```
4. Start atomic `G_{-s}` flips on `sonic-sw` (test both `--epoch-ms 20` and `--epoch-ms 100`, `--flips 200`):
   ```bash
   python3 bench_flip_latency.py --mode ctrl --epoch-ms 20 --flips 200 --out flips_20ms.csv
   ```
5. Collect `rx_s0.csv`, `rx_s1.csv`, `rx_s2.csv`, `flips_20ms.csv` and run analyzer:
   ```bash
   python3 bench_flip_latency.py --mode analyze --rx-csvs rx_s0.csv rx_s1.csv rx_s2.csv --flips-csv flips_20ms.csv --settle-ms 5.0
   ```

### Step 4: Microbenchmark 3 — `ifOutDiscards` Polling Overhead on SONiC
On `sonic-sw`, record `top -b -n 10` (`swss`/`syncd` CPU) while running:
```bash
python3 bench_mib_polling.py --ports 8 --iters 200 --period-ms 100
python3 bench_mib_polling.py --ports 8 --iters 200 --period-ms 20
```

### Step 5: Microbenchmark 4 — Live End-to-End `0.1%` Gray-Failure Localization on Real SONiC
Inject a real `0.1%` bursty loss on `h1`'s ingress NIC (`s=0`):
```bash
sudo tc qdisc replace dev <data_iface> root netem loss 0.1% 75%
```
Repeat Step 3 (`24` commissioning cycles without netem + `10` monitoring cycles with `0.1%` netem) and score the captured epoch loss rates directly with our `M7` detector (`sim/clos/run_canonical_m7_mask_verify.py`) to obtain real physical-switch `t`-statistics and `p`-values!
