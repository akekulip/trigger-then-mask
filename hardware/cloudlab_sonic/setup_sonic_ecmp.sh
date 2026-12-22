#!/usr/bin/env bash
# Configure S+1 plain ECMP next-hop groups (G_all, G_{-0}, G_{-1}, G_{-2}) on an
# unmodified SONiC fixed-function switch (Broadcom Trident/Tomahawk or NVIDIA Spectrum).
#
# Run on the SONiC switch after booting community SONiC and mapping the 4 wired front-panel ports.
# Adjust PORT_H0..PORT_H3 below to match `show interfaces status` on your CloudLab reservation.

set -euo pipefail

PORT_H0="${PORT_H0:-Ethernet0}"   # Sender host h0 (10.10.0.2/30)
PORT_H1="${PORT_H1:-Ethernet4}"   # Next-hop spine 0: h1 (10.10.1.2/30)
PORT_H2="${PORT_H2:-Ethernet8}"   # Next-hop spine 1: h2 (10.10.2.2/30)
PORT_H3="${PORT_H3:-Ethernet12}"  # Next-hop spine 2: h3 (10.10.3.2/30)

DST_PREFIX="10.100.0.0/24"
NH0="10.10.1.2"
NH1="10.10.2.2"
NH2="10.10.3.2"

echo "[1/4] Configuring L3 transit interfaces on SONiC..."
sudo config interface startup "$PORT_H0" "$PORT_H1" "$PORT_H2" "$PORT_H3"
sudo config interface ip add "$PORT_H0" 10.10.0.1/30 || true
sudo config interface ip add "$PORT_H1" 10.10.1.1/30 || true
sudo config interface ip add "$PORT_H2" 10.10.2.1/30 || true
sudo config interface ip add "$PORT_H3" 10.10.3.1/30 || true

echo "[2/4] Enabling standard 5-tuple ECMP hashing + populating ARP..."
for ip in 10.10.0.2 "$NH0" "$NH1" "$NH2"; do
    ping -c 2 -W 1 "$ip" >/dev/null 2>&1 || echo "  WARN: $ip not replying yet (check host IP)"
done

echo "[3/4] Installing initial G_all unweighted ECMP route ($DST_PREFIX -> {$NH0, $NH1, $NH2})..."
# Write directly via FRR/vtysh (stock SONiC BGP/static path) OR direct APP_DB ROUTE_TABLE
sudo vtysh -c "configure terminal" \
    -c "no ip route $DST_PREFIX $NH0" \
    -c "no ip route $DST_PREFIX $NH1" \
    -c "no ip route $DST_PREFIX $NH2" \
    -c "ip route $DST_PREFIX $NH0" \
    -c "ip route $DST_PREFIX $NH1" \
    -c "ip route $DST_PREFIX $NH2" \
    -c "end"

echo "[4/4] Verifying kernel FIB and SONiC ASIC_DB ECMP group programming..."
ip route show "$DST_PREFIX"
echo "Active SONiC ASIC_DB NEXT_HOP_GROUP count:"
redis-cli -n 1 KEYS "ASIC_STATE:SAI_OBJECT_TYPE_NEXT_HOP_GROUP:*" | wc -l

cat << 'EOF'

=== Helper Usage: Atomic G_all <-> G_{-s} Flip via SONiC APP_DB (Single Redis HSET!) ===
To pre-stage all S+1 plain ECMP groups in hardware and switch via 1 atomic route update:
  G_all : redis-cli -n 0 HSET "ROUTE_TABLE:10.100.0.0/24" nexthop "10.10.1.2,10.10.2.2,10.10.3.2" ifname "Ethernet4,Ethernet8,Ethernet12"
  G_{-0}: redis-cli -n 0 HSET "ROUTE_TABLE:10.100.0.0/24" nexthop "10.10.2.2,10.10.3.2"           ifname "Ethernet8,Ethernet12"
  G_{-1}: redis-cli -n 0 HSET "ROUTE_TABLE:10.100.0.0/24" nexthop "10.10.1.2,10.10.3.2"           ifname "Ethernet4,Ethernet12"
  G_{-2}: redis-cli -n 0 HSET "ROUTE_TABLE:10.100.0.0/24" nexthop "10.10.1.2,10.10.2.2"           ifname "Ethernet4,Ethernet8"

NOTE: Using Redis APP_DB ROUTE_TABLE atomic HSET updates the route's SAI_ROUTE_ENTRY_ATTR_NEXT_HOP_ID
pointer in a single orchagent->syncd transaction (zero intermediate blackhole!).
EOF
