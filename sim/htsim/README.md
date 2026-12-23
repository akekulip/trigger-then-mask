# Packet-Level `uet-htsim` Patch & Evaluation Harness

This directory contains our surgical C++ patch (`uet-htsim-trigger-then-mask.patch`, 12 files, +731/-29 lines) against official [`ultraethernet/uet-htsim`](https://github.com/ultraethernet/uet-htsim), along with topologies and runners for all 176 packet-level UEC and RoCEv2 experiments.

## What the Patch Adds
- **Bursty Markov Silent Link & Internal Spine Drops (`pipe.h/.cpp`):** Deterministic-seed bursty silent packet drops on uplinks, downlinks, and internal spine switching planes.
- **Atomic `G_{-s}` ECMP Masking & Fractional WCMP Controller (`fat_tree_switch.h/.cpp`):** Per-leaf randomized ECMP group masking (`G_all` / `G_{-s}`) and partial WCMP testing, plus fixing an upstream `LOSSLESS_INPUT` pointer cast in `FatTreeSwitch`.
- **Host Telemetry Export (`uec.h/.cpp`, `roce.h/.cpp`, `main_uec.cpp`, `main_roce.cpp`):** Per-epoch per-leaf-pair `new_pkts`, `RTX`, `NACK_trim`, and queue drop counters.
- **Upstream `htsim_roce` DCQCN Fixes (`dcqcn.cpp`, `roce.cpp`):** Fixes `_last_alpha_update` timer progression and packet-vs-byte completion checks so DCQCN + Lossless PFC collectives finish cleanly.

## Build & Run (Linux / WSL Ubuntu)
```bash
git clone https://github.com/ultraethernet/uet-htsim.git
cd uet-htsim
git apply ../uet-htsim-trigger-then-mask.patch
cd htsim/sim && mkdir -p build && cd build
cmake .. && make -j$(nproc) htsim_uec htsim_roce
cd ../../../..

# Generate traffic matrices & run suites
python3 gen_gate2_workloads.py
python3 run_gate2a_mask_slowdown.py
python3 run_gate2_roce.py
python3 run_suite3a_400g_s8.py
python3 run_suite3b_llm_steps.py
```
