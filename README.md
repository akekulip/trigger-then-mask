# Trigger-then-Mask (`G_{-s}` + `LOO-2` + `M7`)

**Counterfactual Silent-Failure Localization for Packet-Sprayed AI Fabrics (UEC / RoCEv2 / Fixed-Function SONiC)**

Distributed AI training clusters increasingly use per-packet spraying and adaptive load balancing (such as Ultra Ethernet REPS, Bitmap spraying, and switch-based adaptive routing) on fixed-function Ethernet switches (Broadcom Tomahawk/Trident, NVIDIA Spectrum-X). While Ethernet CRC/FCS port counters already expose physical-layer optical bit errors within seconds, *counter-invisible silent gray failures* (silent ASIC, crossbar, pipeline, or TCAM/FIB drops with `ifIn = ifOut` and `ifInErrors = 0`) stall bulk collectives while challenging existing localizers: flow-pinned tools (`007`, passive `Flock`) lose single-path flow identity under spraying, active probing (`NetBouncer`) trades continuous probe bandwidth against sub-second sensitivity and assumes probes see the same silent drops as live traffic, and programmable in-network detectors (`LossRadar`, `NetSeer`, `SpraySense`) require programmable data planes or host collective-library modifications.

**Trigger-then-Mask** localizes silent gray failures on unmodified fixed-function switches using live application traffic, requiring zero P4 modifications, zero wire headers, zero synthetic probes, zero fractional WCMP hardware, and `0.00%` perturbation overhead during healthy operation.

![Trigger-then-Mask Architecture](figures/fig_arch.png)

### Randomized Masking Timeline & Counterfactual Contrast
![Trigger-then-Mask Process Timeline](figures/fig_process.png)

### Four-Way Counterfactual Disambiguation (`G_{-s}`)
![4-Way Disambiguation](figures/fig_disambig.png)

---

## Core Design & Key Findings

1. **Adaptive-Spraying Weight Cancellation (`uet-htsim`):**
   Packet-level measurements in official `ultraethernet/uet-htsim` show that congestion-aware adaptive sprayers actively cancel partial WCMP weight reductions: UEC REPS cancels `52%` of a `-40%` unload (`0.810x` actual share), and Bitmap spraying cancels `90%` (`0.960x` share; even a 1/32 leftover slot carries `0.460x` = `15x` its nominal weight). Removing the spine completely via **zero-slot binary masking (`G_{-s}`)** enforces exact `0.000x` traffic share across Oblivious, REPS, and Bitmap while avoiding hardware Resilient-Hashing vs. WCMP mutual-exclusion limits on fixed-function silicon.
2. **Two-Stage Architecture (`LOO-2` + `G_{-s}` + Host-Only UEC Accounting):**
   - **Stage 1 (Passive, `0.00%` overhead on `G_all`):** `LOO-2` row/column matrix filtering removes up to two orthogonal outlier links per test (eliminating multi-downlink shadow triggers), and a two-sided TX/RX median-host spread gate filters `99.2%` of single-host NIC faults passively without touching any switch. On UEC packet-trimming fabrics, net silent loss `max(0, RTX - NACK_trim)` requires zero switch MIB polling; on non-trimming fabrics, the controller subtracts standard `ifOutDiscards`.
   - **Stage 2 (Triggered, `1.76 s` fast path / `8.80 s` unmodified `100 ms` SONiC):** Suspect ToRs pre-install `S + 1` plain unweighted ECMP groups (`G_all`, `G_{-0}`, ..., `G_{-(S-1)}`) and step through randomized atomic pointer flips (`G_all <-> G_{-s}`) to separate directed uplinks, directed downlinks, silent internal spine drops (`ifOut = ifIn`), and host NIC faults.
3. **`M7` Composite Randomization & Scale-Invariant IUT:**
   Adversarial stress testing of standard Welch and permutation tests exposed finite-sample false-alarm blowups under sparse `1/8` bursts (`97%`--`100%` FAR) and `50%` Rademacher waves (`11%`--`15.4%` FAR). `M7` combines Hsu-Scheffe degrees of freedom (`min(n1-1, n2-1)`), median-peer contrasts, exact `2^{n1}` Studentized sign-flips, Chung-Romano Studentized permutations, and Berger's scale-invariant Intersection-Union Test to hold family-wise false alarms within the `5%` budget across exchangeability, Gaussian heteroskedasticity, bursts, and global `1.9x`--`3.0x` shifts.

![Weight Cancellation Discovery](figures/fig1_cancellation.png)

---

## Verified Simulation Results

All results below are backed by reproducible scripts in [`sim/`](sim/) and CSV datasets in [`results/`](results/).

### 1. Packet-Level Collective, LLM Step, and RoCEv2 Overhead (140 `uet-htsim` runs, 0 RTOs)
| Transport & Workload (`uet-htsim`) | Mode | CCT Delta vs. Static `G_all` | RTOs / Queue Drops |
| :--- | :--- | :---: | :---: |
| UEC REPS / Bitmap+SLEEK (`75%`--`81%` load, `S=8, 16`) | `G_{-s}` (`u0` / `ALL`) | `+0.00%` to `+0.09%` | `0` / `0` |
| 4-Step Interleaved LLM Training (`1,600` flows, REPS / Bitmap) | `G_{-s}` (`u0` / `ALL`) | `+0.18%` to `+0.94%` | `0` / `0` |
| RoCEv2 + DCQCN + Lossless PFC (36 runs, GBN & reorder-tolerant OOO) | `G_{-s}` (`5 ms` churn) | `-1.57%` to `+1.14%` | `0` RTOs (`0` NACKs on OOO) |
| Hard `100%` Bisection Saturation (`S=16`) | `G_{-s}` (`u0`) | `+5.43%` to `+5.64%` (bound `1/15 = 6.67%`) | `0` RTOs |

![Packet-Level Overhead](figures/fig2_overhead.png)

### 2. End-to-End 400G `htsim_uec` Localization (`S=8`, `99.4 ms` trace, Mean-4 Silent Bursts)
| Scenario (`0.1%` silent loss) | UEC REPS (`Host RTX - NACK`, zero switch MIBs) | NoTrim Bitmap+SLEEK (`ifOutDiscards`) |
| :--- | :---: | :---: |
| Healthy monitor (null) | Clean null (`p=0.027`, 8,511 trims) | Clean null (`p=0.031`, 0 QDrp) |
| Global `1.9x` background shift (null) | Clean null (`p=0.287`, 27,009 trims) | Clean null (`p=0.214`, 0 QDrp) |
| Uplink `0 -> 0` (`0.1%`) | Exact (`t=4.82`, `p=0.0039`) | Exact (`t=3.67`, `p=0.0049`) |
| Uplink `0.1%` + simultaneous 16:1 incast | Exact (`t=4.10`, `p=0.0039`, 10,924 trims) | Exact (`t=4.45`, `p=0.0020`) |
| Downlink `0 -> 1` (`0.1%`) | Rank #1 (`p=0.039`; Exact `t=3.76` on LLM steps) | Exact (`t=3.36`, `p=0.0042`) |
| Silent internal Spine 0 (`0.1%`, `ifOut=ifIn`) | Exact (`t=10.40`, `p=0.0010`) | Exact (`t=10.84`, `p=0.0010`) |

### 3. Faithful Head-to-Head Comparison vs. Prior Paradigms (`8x8` 400G Clos, Mean-4 Silent Bursts)
All baselines are calibrated on healthy commissioning runs (`<= 4%` target FAR), and the unknown `5%` dynamic DLB/REPS skew is applied to every system including Trigger-then-Mask. NetBouncer is credited for undirected links (bidirectional bouncing does not separate uplink from downlink direction) and internal spine devices (`DETECTBADDEVICES`). Exact 007 Algorithm 1 achieves `98.0%` exact localization under static ECMP before dropping to `0.0%` under packet spraying.

| System | P4 / Probes | Window | Healthy FAR | `1.9x` Shift FAR | `5%` Skew FAR | Up `0.5%` | Up `0.1%` | Up `0.03%` | Dn `0.1%` | Internal Spine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trigger-then-Mask (`100 ms` SONiC)** | No / No | `8.80 s` | `0.0%` | `1.0%` | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| **Trigger-then-Mask (`20 ms` Fast)** | No / No | `1.76 s` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `100.0%` | `20.0%` | `100.0%` | `100.0%` |
| SpraySense (P4, JSQ(2), path intersect) | Yes / No | `1.76 s` | `6.0%` | `58.0%` | `100.0%` | `94.0%` | `98.0%` | `57.5%` | `96.0%` | `95.0%` |
| NetBouncer (`100k` probes/link, bidir) | No / Yes | `1.76 s` | `2.0%` | `30.5%` | `2.0%` | `97.0%` | `94.5%` | `19.0%` | `94.5%` | `97.5%` |
| NetBouncer (`1k` probes/link, bidir) | No / Yes | `1.76 s` | `3.5%` | `6.0%` | `3.5%` | `13.5%` | `4.0%` | `1.0%` | `2.0%` | `0.0%` |
| 007 Algorithm 1 (Sprayed) | No / Traceroute | `1.76 s` | `2.5%` | `0.0%` | `2.5%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |

![Literature Benchmark](figures/fig3_literature.png)

### 4. Scale, Ablation, 3-Tier Clos, and Parameter Sensitivity
- **2-Tier Canonical Suite (20 scenarios, up to 512-link `16x16` Clos):** `100.0%` exact / `0.0%` FAR across single uplink, downlink, internal spine, two mixed faults, three simultaneous downlinks (`LOO-2` single pass), two same-leaf uplinks (peeling), `93%` congestion (`S=8, 16`), and `100 ms` stock SONiC; `0.0%`--`2.5%` FAR across all eight null and adversarial regimes.
- **Hierarchical 3-Tier Clos (256 links, `1.76 s`):** `0.0%` healthy FAR, `4.0%` `1.9x` shift FAR, `93.0%` ToR->Agg, `81.0%` Agg->ToR, `100.0%` Agg switch, `97.0%` Core switch, and `57.0%`--`66.0%` Agg<->Core (`<= 1.0%` FAR).
- **Sensitivity Sweep:** Down to `0.02%` (`80.0%` recall) and `0.03%` (`100.0%`) on unmodified `100 ms` SONiC, `0.0%` FAR up to burst length `B=32`, spine radix scaling to `S=32` (`92.5%` exact, `0.0%` FAR), and `100.0%` exact under `15 ms` SAI jitter at `100 ms` epochs.

![Parameter Sensitivity Curves](figures/fig4_sensitivity.png)

---

## Repository Structure

```text
├── diagrams/                  # Native LaTeX/TikZ + pgfplots sources (fig_arch, fig_process, fig_disambig) and editable SVG vectors
├── figures/                   # Publication PDF & 300-DPI PNG figures + Matplotlib generator
├── sim/
│   ├── clos/                  # Standalone Python Clos simulator, M7+LOO-2, faithful baselines, 3-tier Clos, & 172 proof stress tests
│   └── htsim/                 # C++ patch for ultraethernet/uet-htsim (+731/-29 lines), topologies, & UEC/RoCEv2 runners
├── hardware/
│   └── cloudlab_sonic/        # Turnkey CloudLab Utah Dell S4048-ON / Mellanox MSN2410 SONiC ECMP flip & MIB benchmark kit
└── results/                   # Machine-readable CSV datasets, verification summary, proof audit, & hardware prior-art audit
```

---

## Quick Start & Reproduction

### Pure-Python Suites (No C++ or Switch Hardware Required)
```bash
pip install -r requirements.txt

# 1. Canonical 20-scenario 2-tier verification (8x8 & 16x16 Clos, 20 ms fast & 100 ms stock SONiC)
python sim/clos/run_canonical_m7_mask_verify.py

# 2. Faithful head-to-head literature benchmark (Ours vs. SpraySense, 007 Alg. 1, NetBouncer)
python sim/clos/run_gate2d_canonical_baselines.py

# 3. Hierarchical 3-tier Clos (256 links) + dynamic/flapping onset stress
python sim/clos/run_suite3c_3tier_dynamic.py

# 4. Step-by-step M7+LOO-2 ablation & 33-point sensitivity sweep
python sim/clos/run_suite3d_ablation_sensitivity.py

# 5. Re-render evaluation figures (TikZ sources in diagrams/ compile via pdflatex)
python figures/generate_paper_figures.py

# 6. Loopback self-test of the SONiC atomic ECMP flip microbenchmark harness
python hardware/cloudlab_sonic/bench_flip_latency.py --mode selftest
```

### Packet-Level `uet-htsim` & Physical CloudLab SONiC Hardware
- **UEC & RoCEv2 Packet Simulator:** See [`sim/htsim/README.md`](sim/htsim/README.md) for patching and compiling `ultraethernet/uet-htsim`.
- **CloudLab SONiC Hardware Kit:** See [`hardware/cloudlab_sonic/README.md`](hardware/cloudlab_sonic/README.md) for instantiating the CloudLab Utah Dell S4048-ON / Mellanox MSN2410 profile and measuring `G_all <-> G_{-s}` pointer-flip latency, packet loss, and `ifOutDiscards` polling overhead on physical fixed-function switches.

---

## License
MIT License -- see [`LICENSE`](LICENSE).
