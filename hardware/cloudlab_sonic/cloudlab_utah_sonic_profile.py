"""CloudLab Utah L1 Fixed-Function SONiC Switch Profile for Trigger-then-Mask Microbenchmarks.

Instantiates:
  - 1 fixed-function ONIE switch at CloudLab Utah (Dell S4048-ON Broadcom Trident 2
    OR Mellanox MSN2410 NVIDIA Spectrum-1), bootable with community SONiC.
  - 4 bare-metal server hosts (h0 = sender ToR/host emulator; h1, h2, h3 = 3 ECMP next-hop
    "spine" receivers, forming an exact S=3 hardware ECMP fanout for G_all and G_{-0,-1,-2}).
  - Direct L1 links connecting all 4 hosts to the physical switch on private transit subnets.

Upload this file directly at https://www.cloudlab.us/manage_profile.php ("Create Experiment Profile").
"""
import geni.portal as portal
import geni.rspec.pg as pg
import geni.rspec.emulab as emulab

pc = portal.Context()
request = pc.makeRequestRSpec()

pc.defineParameter(
    "switch_type", "Fixed-Function Switch Hardware",
    portal.ParameterType.STRING, "dell-s4048",
    [("dell-s4048", "Dell S4048-ON (Broadcom Trident 2, 10G/40G)"),
     ("mellanox-msn2410", "Mellanox MSN2410 (NVIDIA Spectrum-1, 25G/100G)")]
)
pc.defineParameter(
    "node_type", "Host Hardware Type (Utah)",
    portal.ParameterType.STRING, "xl170",
    [("xl170", "xl170 (10G Mellanox ConnectX-4, pairs with S4048)"),
     ("c6525-25g", "c6525-25g (25G Mellanox ConnectX-5, pairs with MSN2410)"),
     ("m510", "m510 (10G Mellanox ConnectX-3)")]
)
pc.defineParameter(
    "os_image", "Host OS Image",
    portal.ParameterType.STRING,
    "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD"
)
params = pc.bindParameters()

# 1. Fixed-function ONIE/SONiC switch
sw = request.Switch("sonic-sw")
sw.hardware_type = params.switch_type

# 2. Four bare-metal hosts: h0 (sender/controller) + h1, h2, h3 (next-hop spine receivers)
hosts = []
for i in range(4):
    node = request.RawPC("h{}".format(i))
    node.hardware_type = params.node_type
    node.disk_image = params.os_image

    # Direct L1 link between host h_i and physical switch sonic-sw
    host_iface = node.addInterface("eth_data")
    host_iface.addAddress(pg.IPv4Address("10.10.{}.2".format(i), "255.255.255.252"))
    sw_iface = sw.addInterface("sw_p{}".format(i))

    link = request.L1Link("link_h{}".format(i))
    link.addInterface(host_iface)
    link.addInterface(sw_iface)
    hosts.append(node)

pc.printRequestRSpec(request)
