# Trigger-then-Mask (`G_{-s}` + `LOO-2` + `M7`)

**Zero-P4 Counterfactual Gray-Failure Localization for Packet-Sprayed AI Fabrics (UEC / RoCEv2 / Fixed-Function SONiC)**

Modern AI training clusters deploy per-packet spraying (Ultra Ethernet **REPS**, **Bitmap**, **DLB**) across unmodified *fixed-function* switches (Broadcom Tomahawk 4/5, NVIDIA Spectrum-X). Packet spraying breaks flow-pinned host localizers (`007`, `Flock`), 64 B active probes suffer a **65x optical BER blind spot** against 4 KiB training frames (`NetBouncer`), and custom in-network P4 counters (`SpraySense`, `Hawk`, `FANcY`) require programmable Tofino silicon or suffer 100% false alarms under global loss shifts and weighted spraying.

**Trigger-then-Mask** turns standard fixed-function ECMP group pointers into a counterfactual sensor with **zero P4 modifications**, **zero wire headers**, **zero synthetic probes**, **zero fractional WCMP hardware**, and **0.00% overhead when healthy**.

![Trigger-then-Mask Architecture](figures/fig_arch.png)

### Randomized Masking Timeline & Counterfactual Contrast
![Trigger-then-Mask Process Timeline](figures/fig_process.png)

### 4-Way Counterfactual Disambiguation (`G_{-s}`)
![4-Way Disambiguation](figures/fig_disambig.png)

---

## Key Contributions & Discoveries

1. **Adaptive-Spraying Weight Cancellation Discovery (`uet-htsim`):**
   Packet-level measurements in official `ultraethernet/uet-htsim` reveal that congestion-aware adaptive sprayers actively cancel partial WCMP weight reductions: UEC REPS (freezing mode) cancels **52%** of a `-40%` unload (`0.810x` actual share), and Bitmap spraying cancels **90%** (`0.960x` share; even a 1/32 leftover slot pumps `0.460x` = 15x its slot share). Removing the spine entirely via **zero-slot binary masking (`G_{-s}`)** enforces **exact `0.000x`** across every transport while eliminating hardware Resilient-Hashing vs. WCMP conflicts.
2. **Two-Stage Architecture (`LOO-2` + `G_{-s}` + Host-Only UEC Telemetry):**
   - **Stage 1 (Passive, 0.00% overhead on `G_all`):** `LOO-2` row/column matrix filtering + two-sided TX/RX median-host spread gating passively isolates **99.2%** of single-host NIC faults and eliminates multi-downlink shadow triggers. On UEC trimming fabrics, net silent loss `max(0, RTX - NACK_trim)` requires **zero switch MIB polling**.
   - **Stage 2 (Triggered, 1.76 s fast path / 8.80 s unmodified 100 ms SONiC):** Suspect ToRs pre-install just `S + 1` plain unweighted ECMP groups (`G_all`, `G_{-0}`, ..., `G_{-(S-1)}`, `<0.4%` of Tomahawk's 8,192 ECMP groups) and execute randomized atomic pointer flips (`<2 ms` on Broadcom SONiC) to disambiguate **uplinks**, **downlinks**, **silent internal spine ASIC drops (`ifOut = ifIn`)**, and **host NICs**.
3. **Formal `M7` Randomization & Scale-Invariant IUT Engine:**
   Adversarial stress testing exposed finite-sample failures of standard Welch/permutation tests under left-skew `1/8` burst bombs (`97%` FAR) and `50%` Rademacher waves (`15.4%` FAR). **`M7`** combines **Hsu-Scheffe** `df = min(n1-1, n2-1)`, **Median-Peer** contrasts, **Exact `2^{n1}` Sign-Flips**, **Chung-Romano Studentized permutations**, and **Berger's scale-invariant Intersection-Union Test** to guarantee `<= 5%` FWER across exchangeability, Gaussian Behrens-Fisher heteroskedasticity, bursts, and global `1.9xâ€“3.0x` loss shifts.

![Weight Cancellation Discovery](figures/fig1_cancellation.png)

---

## Headline Verified Results

All results below are backed by reproducible scripts and machine-readable datasets in [`results/`](results/).

### 1. Packet-Level Collective, LLM Step, & RoCEv2 Overhead (140 `uet-htsim` runs, 0 RTOs)
| Transport & Workload (`uet-htsim`) | Mode | CCT Slowdown vs. Static `G_all` | RTOs / Queue Drops |
| :--- | :--- | :---: | :---: |
| **UEC REPS / Bitmap+SLEEK** (75%â€“81% load, `S=8, 16`) | `G_{-s}` (`u0` / `ALL`) | **+0.00% â€“ +0.09%** | **0 / 0** |
| **4-Step Interleaved LLM Training** (1,600 flows, REPS / Bitmap) | `G_{-s}` (`u0` / `ALL`) | **+0.18% â€“ +0.94%** | **0 / 0** |
| **RoCEv2 + DCQCN + Lossless PFC** (36 runs, Go-Back-N & OOO/IRN) | `G_{-s}` (`5 ms` churn) | **-1.57% â€“ +1.14%** | **0 RTOs (0 NACKs on IRN)** |
| **100% Hard Bisection Saturation** (`S=16`) | `G_{-s}` (`u0`) | **+5.43% â€“ +5.64%** (obeys `1/(S-1)` = 6.67%) | **0 / 0** |

![Packet-Level Overhead](figures/fig2_overhead.png)

### 2. End-to-End 400G `htsim_uec` Localization (`S=8`, 99.4 ms trace, Mean-4 Bursts)
| Scenario (`0.1%` silent optical loss) | `UEC REPS` (`Host RTX - NACK`, **0 Switch MIBs**) | `NoTrim Bitmap+SLEEK` (`ifOutDiscards`) |
| :--- | :---: | :---: |
| Healthy monitor (null) | **CLEAN NULL** (`p=0.027`, 8,511 trims) | **CLEAN NULL** (`p=0.031`, 0 QDrp) |
| Global `1.9x` background shift (null) | **CLEAN NULL** (`p=0.287`, 27,009 trims) | **CLEAN NULL** (`p=0.214`, 0 QDrp) |
| Uplink `0 -> 0` (`0.1%`) | **EXACT PASS** (`t=4.82`, `p=0.0039`) | **EXACT PASS** (`t=3.67`, `p=0.0049`) |
| Uplink `0.1%` + **Simultaneous 16:1 Incast** | **EXACT PASS** (`t=4.10`, `p=0.0039`, 10,924 trims) | **EXACT PASS** (`t=4.45`, `p=0.0020`) |
| Downlink `0 -> 1` (`0.1%`) | Rank #1 (`p=0.039`; **EXACT** `t=3.76` on LLM steps) | **EXACT PASS** (`t=3.36`, `p=0.0042`) |
| **Silent Internal Spine 0** (`0.1%`, `ifOut=ifIn`) | **EXACT PASS** (`t=10.40`, `p=0.0010`) | **EXACT PASS** (`t=10.84`, `p=0.0010`) |

### 3. Head-to-Head Comparison vs. Prior Literature (8x8 400G Clos, Mean-4 Bursts)
| System | P4 / Probes | Time | `1.9x` Shift FAR | `5%` Skew FAR | Up `0.1%` | Up `0.03%` | Dn `0.1%` | Internal Spine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trigger-then-Mask (100 ms Stock SONiC)** | **No / No** | **8.80 s** | **1.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Trigger-then-Mask (20 ms Fast Path)** | **No / No** | **1.76 s** | **0.0%** | **0.0%** | **100.0%** | 20.0% | **100.0%** | **100.0%** |
| SpraySense (11-stage Tofino P4) | Yes / No | 20 ms | 100.0% | 100.0% | 99.0% | 99.5% | 96.0% | 99.0% |
| NetBouncer (64 B Optical BER) | No / Yes | 1.60 s | 1.5% | 1.5% | 4.5% | 0.5% | 3.5% | 0.0% |
| NetBouncer (Flat Rate) | No / Yes | 1.60 s | 55.5% | 4.0% | 97.0% | 22.0% | 97.0% | 0.0% |
| 007 (Sprayed; 95.5% on static ECMP) | No / No | 1.60 s | 98.0% | 3.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| gNMI Port Polling (60 s) | No / No | 60.0 s | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 0.0% |

![Literature Benchmark](figures/fig3_literature.png)

### 4. Scale, Ablation, 3-Tier Clos, & Sensitivity Curves
- **20-Gate Canonical 2-Tier Suite (up to 512-link `16x16` Clos):** **100.0%** exact / **0.0%** FAR across single uplink/downlink/spine, 2 mixed faults, 3 simultaneous downlinks (`LOO-2` single pass), 2 same-leaf uplinks (peeling), 93% congestion, and 100 ms SONiC; **0.0%â€“2.5%** FAR across all 8 null/adversarial regimes.
- **Hierarchical 3-Tier Clos (256 links, 1.76 s):** 0% healthy FAR, 4% `1.9x` FAR, **93%** ToR->Agg, **81%** Agg->ToR, **100%** Agg switch, **97%** Core switch, **57%â€“66%** Agg<->Core (`<=1%` FAR).
- **Sensitivity Sweep:** Down to **0.02%** (`80%`) / **0.03%** (`100%`) on unmodified 100 ms SONiC, **0.0% FAR** up to burst length `B=32`, spine radix scaling to **`S=32`** (`92.5%` exact, `0.0%` FAR), and `100%` exact under `15 ms` SAI jitter.

![Parameter Sensitivity Curves](figures/fig4_sensitivity.png)

---

## Repository Structure

```text
â”œâ”€â”€ diagrams/                  # Editable Draw.io XML diagrams (fig_arch, fig_process, fig_disambig) + PDF/PNG renderer
â”œâ”€â”€ figures/                   # Camera-ready PDF & 300-DPI PNG figures + Matplotlib generator
â”œâ”€â”€ sim/
â”‚   â”œâ”€â”€ clos/                  # Standalone Python Clos engine, M7+LOO-2, 5-way benchmarks, 3-tier Clos, & 172 adversarial proof audits
â”‚   â””â”€â”€ htsim/                 # Surgical C++ patch for ultraethernet/uet-htsim (+731/-29 lines), topologies, & UEC/RoCEv2 runners
â”œâ”€â”€ hardware/
â”‚   â””â”€â”€ cloudlab_sonic/        # Turnkey CloudLab Utah Dell S4048-ON / Mellanox MSN2410 SONiC ECMP flip & MIB benchmark kit
â””â”€â”€ results/                   # Machine-readable CSV datasets, verification summary, proof audit, & hardware prior-art audit
```

---

## Quick Start & Reproduction

### Pure-Python Suites (No C++ or Switch Hardware Required)
```bash
pip install -r requirements.txt

# 1. Canonical 20-gate 2-tier verification (8x8 & 16x16 Clos, 20 ms fast & 100 ms stock SONiC)
python sim/clos/run_canonical_m7_mask_verify.py

# 2. 5-way literature benchmark (Ours vs. SpraySense, NetBouncer, 007, gNMI)
python sim/clos/run_gate2d_canonical_baselines.py

# 3. Hierarchical 3-tier Clos (256 links) + dynamic/flapping onset stress
python sim/clos/run_suite3c_3tier_dynamic.py

# 4. Step-by-step M7+LOO-2 ablation & 33-point sensitivity sweep
python sim/clos/run_suite3d_ablation_sensitivity.py

# 5. Re-render editable Draw.io diagrams & publication figures
python diagrams/render_drawio_to_pdf.py
python figures/generate_paper_figures.py

# 6. Loopback self-test of the SONiC atomic ECMP flip microbenchmark harness
python hardware/cloudlab_sonic/bench_flip_latency.py --mode selftest
```

### Packet-Level `uet-htsim` & Physical CloudLab SONiC Hardware
- **UEC & RoCEv2 Packet Simulator:** See [`sim/htsim/README.md`](sim/htsim/README.md) for patching and compiling `ultraethernet/uet-htsim`.
- **CloudLab SONiC Hardware Kit:** See [`hardware/cloudlab_sonic/README.md`](hardware/cloudlab_sonic/README.md) for instantiating the CloudLab Utah Dell S4048-ON / Mellanox MSN2410 profile and measuring sub-2 ms hitless `G_all <-> G_{-s}` pointer flips on real fixed-function silicon.

---

## License
MIT License â€” see [`LICENSE`](LICENSE).
