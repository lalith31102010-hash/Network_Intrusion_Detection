# diag_send_v3.py - T-03 sender. Reads router MAC from Windows ARP cache.
#
# Avoids both:
#   - Scapy send() per-packet ARP delay (~2s each)
#   - Scapy getmacbyip() failure on Windows (Npcap misses ARP replies)
#
# Instead reads the router MAC from: arp -a 192.168.1.1
# (Windows OS ARP cache -- populated by normal network activity).
# Uses sendp() with a fully pre-built Ethernet frame.
#
# Requires Administrator privileges (Npcap raw send).
# Run AFTER diag_capture.py has started.

import sys
import time
import subprocess
import re

IFACE   = r'\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}'
SRC_IP  = '192.168.1.5'
DST_IP  = '192.168.1.1'
SPORT   = 45679
DPORT   = 9999
COUNT   = 7
INTER_S = 0.05

try:
    from scapy.all import Ether, IP, TCP, sendp, get_if_hwaddr
except ImportError:
    sys.exit('Scapy not installed: pip install scapy')

# --- Step 1: local MAC from Scapy (direct NIC query, always reliable) ---
print('Resolving local MAC for interface', IFACE, '...')
try:
    my_mac = get_if_hwaddr(IFACE)
except Exception as e:
    sys.exit('Cannot get local MAC: ' + str(e))
print('  Local  MAC :', my_mac)

# --- Step 2: router MAC from Windows ARP cache (no Scapy ARP probe) ---
print('Reading router MAC for', DST_IP, 'from Windows ARP cache ...')
try:
    out = subprocess.run(['arp', '-a', DST_IP], capture_output=True, text=True, timeout=5)
    # Match lines like:  "  192.168.1.1     f0-ed-b8-17-01-38     dynamic"
    match = re.search(
        r'(\d+\.\d+\.\d+\.\d+)\s+([\da-fA-F]{2}[-:][\da-fA-F]{2}[-:][\da-fA-F]{2}'
        r'[-:][\da-fA-F]{2}[-:][\da-fA-F]{2}[-:][\da-fA-F]{2})',
        out.stdout
    )
    if not match:
        print('ARP output:')
        print(out.stdout)
        sys.exit(
            'Router MAC not found in Windows ARP cache for ' + DST_IP + '.\n'
            'Ping the router first to populate the cache: ping -n 1 ' + DST_IP
        )
    # Normalise Windows hyphen-separated MAC to colon-separated
    router_mac = match.group(2).replace('-', ':')
except Exception as e:
    sys.exit('arp -a failed: ' + str(e))
print('  Router MAC :', router_mac)
print()

# --- Step 3: build template packet once (fully specified Ethernet header) ---
pkt = (
    Ether(src=my_mac, dst=router_mac)
    / IP(src=SRC_IP, dst=DST_IP)
    / TCP(sport=SPORT, dport=DPORT, flags='S')
)
print('Packet summary:', pkt.summary())
print()

# --- Step 4: send 7 SYNs and measure actual elapsed time ---
print('Sending', COUNT, 'SYN packets:',
      SRC_IP + ':' + str(SPORT), '->', DST_IP + ':' + str(DPORT))
print('Interface :', IFACE)
print('Interval  :', INTER_S, 's')
print()

t_start = time.perf_counter()
sendp(pkt, iface=IFACE, count=COUNT, inter=INTER_S, verbose=False)
t_end = time.perf_counter()

elapsed = t_end - t_start
print('Done.')
print('Elapsed time      :', round(elapsed, 4), 's')
print('Expected (approx) :', round((COUNT - 1) * INTER_S, 4), 's  (', COUNT - 1, 'intervals x', INTER_S, 's )')
print()
if elapsed < 0.5:
    print('OK: elapsed < 0.5s. Rule condition (Flow Duration < 500000 us) should be satisfied.')
else:
    print('WARNING: elapsed =', round(elapsed, 4), 's >= 0.5s. ARP delay may have recurred.')
