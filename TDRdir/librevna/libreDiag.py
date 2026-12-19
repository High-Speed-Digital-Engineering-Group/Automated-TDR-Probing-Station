import socket
import time

HOST = "localhost"
PORT = 19542

def raw_exchange(sock, cmd, wait=2.0):
    print(f"\n>>> SEND: {cmd!r}")
    sock.sendall((cmd + "\n").encode())
    sock.settimeout(wait)
    received = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
    except socket.timeout:
        pass
    print(f"<<< RECV ({len(received)} bytes): {received!r}")
    return received

with socket.create_connection((HOST, PORT), timeout=5) as sock:
    sock.settimeout(2.0)

    raw_exchange(sock, "*IDN?")
    raw_exchange(sock, ":DEV:CONN")
    raw_exchange(sock, ":DEV:CONN?")
    raw_exchange(sock, ":DEV:MODE VNA")
    raw_exchange(sock, ":VNA:SWEEP FREQUENCY")
    raw_exchange(sock, ":VNA:FREQuency:START 1000000")
    raw_exchange(sock, ":VNA:FREQuency:STOP 6000000000")
    raw_exchange(sock, ":VNA:ACQ:POINTS 501")
    raw_exchange(sock, ":VNA:ACQ:IFBW 1000")

    print("\n--- waiting 3s for sweep to settle ---")
    time.sleep(3.0)

    # Try the trace list first to confirm trace names
    raw_exchange(sock, ":VNA:TRAC:LIST?", wait=3.0)

    # Try fetching just S11 trace data (not touchstone)
    raw_exchange(sock, ":VNA:TRACE:DATA? S11", wait=3.0)

    # Now try the touchstone query — extend wait to 5s
    raw_exchange(sock, ":VNA:TRACE:TOUCHSTONE? S11", wait=5.0)

    # Also try the 2-port variant in case S11 alone isn't valid
    raw_exchange(sock, ":VNA:TRACE:TOUCHSTONE? S11 S12 S21 S22", wait=5.0)
