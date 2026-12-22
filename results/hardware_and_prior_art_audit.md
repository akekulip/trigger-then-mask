# Hardware Feasibility & 2000–2026 Prior-Art Audit (Gate 2)

> Audited independently against SONiC/SAI specs, Broadcom Tomahawk/Trident & NVIDIA Spectrum-4 docs, CloudLab/FABRIC testbed inventories, and 2000–2026 SIGCOMM/NSDI/CoNEXT/EuroSys/IEEE TNSM literature.

## 1. Key Hardware Realities & Architecture Upgrades
1. **Use `SAI_NEXT_HOP_GROUP_TYPE_FINE_GRAIN_ECMP` (SONiC `fgnhgorch`) or Double-Buffered Atomic ECMP Group Swap — NOT Hardware Resilient Hashing + WCMP:**
   - Native hardware Resilient Hashing (`BCM_L3_ECMP_RESILIENT`) and hardware WCMP (`BCM_L3_ECMP_WEIGHTED`) are mutually exclusive on Broadcom StrataXGS, Cisco NX-OS, Arista EOS, and NVIDIA Cumulus; NVIDIA Spectrum HW RH updates buckets lazily via `resilient_hash_active_timer`.
   - **Standards-compliant hitless solution on unmodified silicon:** SONiC Fine-Grained ECMP (`SAI_NEXT_HOP_GROUP_TYPE_FINE_GRAIN_ECMP`, $B \in \{128, 256, 512, 1024\}$ slots, explicit software slot ownership via `SAI_NEXT_HOP_GROUP_MEMBER_ATTR_INDEX`) or P-ECMP-style double-buffered atomic ECMP group swap (out of 8,192 groups / 65,536 members on Broadcom Trident 5 / Tomahawk 4–5).
   - **Verified real-hardware benchmark (P-ECMP, USENIX NSDI '25):** `< 2 ms` atomic ECMP group swap per switch on production Broadcom SONiC.
   - **Spectrum-X / Adaptive Routing scope:** Unweighted JSQ per-packet AR ignores static ECMP weights; on NVIDIA Spectrum-X (`arXiv:2605.21187`), Lock-In Spraying targets the **Weighted Adaptive Routing (WAR)** capacity-weight knob (and runs natively on ECMP/FG-ECMP/DLB-weighted RoCE/UEC clusters such as Meta's Broadcom Tomahawk fabrics, Gangidi et al., SIGCOMM '24).
2. **`ifOutDiscards` MIB Polling Floor (`100 ms` stock SONiC vs. `20–50 ms` direct SAI):**
   - Stock SONiC `sonic-flex_counter.yang` enforces a **`100 ms` hard floor** (`range 100..4294967295`, default `1000 ms`); Broadcom SDK counter DMA `stat_interval` defaults to `1000 ms`; full 54-port gNMI takes `64–68 ms` (+11% CPU at 100 ms).
   - **Hardware-grounded operating points:**
     - **Unmodified stock SONiC (`FLEX_COUNTER = 100 ms`):** `100 ms` epochs (`5–10 ms` settle) — accumulates **5× more packets/epoch**, boosting per-epoch SNR and cutting WCMP churn 5× while still localizing in ~4–8 s (matching SkeletonHunter's 8 s cycle and beating SpraySense's multi-iteration Llama-3 latency).
     - **Lightweight on-switch SAI agent (direct `sai_get_port_stats` on ONLY the $S$ uplink ports + tuned `stat_interval`):** `20–50 ms` epochs (`2–5 ms` settle) for sub-2 s localization.
3. **Real Hardware Microbenchmark Testbed Path:**
   - **CloudLab Utah L1 topologies:** User-allocatable ONIE switches — **Dell S4048-ON (Broadcom Trident 2)** and **Mellanox MSN2410 (NVIDIA Spectrum-1)** — bootable with community SONiC to benchmark `fgnhgorch`/double-buffered swap latency, zero packet drops, and `SAI_PORT_STAT_OUT_DISCARDS` polling overhead.
   - **FABRIC Testbed (`Switch.P4`):** Edgecore Wedge100BF-32X (**Intel Tofino-1**) for direct hardware head-to-head against P4 SpraySense.

## 2. Verified 2000–2026 Prior-Art Positioning (Zero Direct Overlap)
- **Polverini et al. (IEEE TNSM '18 & '20):** Deterministic WAN Segment Routing perturbation for *traffic-matrix volume estimation* (2018) and passive SR black-hole flow conservation (2020) — NOT sub-percent gray-failure localization, NOT Clos WCMP, NOT randomization inference.
- **SpraySense / SprayCheck (`arXiv:2605.03702`, USENIX NSDI '27):** Passive per-QP per-spine register tracking; **requires P4₁₆ on Intel Tofino-1 (11 stages)**; evaluated only at **`0.5%–1.5%`** drop rates under uniform spraying; cannot run on unmodified fixed-function Tomahawk/Spectrum silicon.
- **FlowPulse (ACM HotNets '25):** Workshop precursor to SpraySense; requires symmetric recurring collectives at ~1.5% drop rate.
- **P-ECMP (USENIX NSDI '25):** Complementary enabler (`< 2 ms` Broadcom SONiC double-buffered ECMP updates), not fault localization.
- **SWARM (USENIX NSDI '25):** Downstream mitigation ranker assuming faults are already localized.
- **NDB (USENIX NSDI '27), Mycroft (NSDI '25), SkeletonHunter (SIGCOMM '25), R-Pingmesh (SIGCOMM '24), OmniPath Ping (SIGCOMM '26), D-Pingmesh (`arXiv:2610.29787`):** Framework-coupled debuggers or active/in-network-cached probing systems (probe-vs-data differential observability or custom switch SRAM state).
- **007 (NSDI '18), NetBouncer (NSDI '19), Flock (PACMNET/CoNEXT '23, `arXiv:2305.03348`), Everflow (SIGCOMM '15), LossRadar (CoNEXT '16), FANcY (SIGCOMM '22), LinkGuardian (SIGCOMM '23):** Broken by packet-spraying path opacity, probe-vs-data gap, or Tofino P4 hardware dependency.
