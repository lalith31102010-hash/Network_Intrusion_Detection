#!/usr/bin/env python
# diag_capture.py - Temporary diagnostic for T-03.
# Captures TCP packets on the Wi-Fi interface for 20 seconds.
# No project modules imported. Run as Administrator.
import sys, time
IFACE  = r'\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}'
SPORT  = 45679
DPORT  = 9999
SRC_IP = '192.168.1.5'
DST_IP = '192.168.1.1'
TIMEOUT_S = 20
try:
    from scapy.all import sniff, IP, TCP
except ImportError:
    sys.exit('pip install scapy')
matched = []
print('Diagnostic capture started. Interface:', IFACE)
print('Waiting for TCP packets on port', DPORT, 'or port', SPORT, 'for', TIMEOUT_S, 'seconds...')
print()
HDR = '%3s  %18s  %12s  %21s  %21s  %s'
print(HDR % ('#', 'Npcap_timestamp', 'Offset_from_1st', 'Source', 'Destination', 'Flags'))
print('-' * 100)
def _flag_str(f):
    s = ''
    if f & 0x02: s += 'SYN '
    if f & 0x10: s += 'ACK '
    if f & 0x04: s += 'RST '
    if f & 0x01: s += 'FIN '
    return s.strip() or hex(f)
def _handle(pkt):
    if not (pkt.haslayer(IP) and pkt.haslayer(TCP)):
        return
    ip = pkt[IP]; tcp = pkt[TCP]
    fwd = ip.src==SRC_IP and ip.dst==DST_IP and tcp.sport==SPORT and tcp.dport==DPORT
    rev = ip.src==DST_IP and ip.dst==SRC_IP and tcp.sport==DPORT and tcp.dport==SPORT
    if not (fwd or rev):
        return
    ts = float(pkt.time)
    matched.append(ts)
    off = ts - matched[0] if len(matched) > 1 else 0.0
    ROW = '%3d  %18.6f  %+11.3fs  %21s  %21s  %s'
    print(ROW % (len(matched), ts, off, '%s:%d'%(ip.src,tcp.sport), '%s:%d'%(ip.dst,tcp.dport), _flag_str(int(tcp.flags))))
sniff(iface=IFACE, prn=_handle, store=False, timeout=TIMEOUT_S, filter='tcp and port %d' % DPORT)
print()
print('=== SUMMARY ===')
n = len(matched)
print('Total matching packets:', n)
if n >= 2:
    span = matched[-1] - matched[0]
    print('First ts   :', matched[0])
    print('Last  ts   :', matched[-1])
    print('Span       : %.6fs = %.0f us' % (span, span*1e6))
    print('500000 us threshold: span < 500000 us?', span*1e6 < 500000)
elif n == 1:
    print('Only 1 packet at', matched[0])
else:
    print('No packets captured. Did you run the sender while this was active?')
