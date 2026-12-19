import os
import socket
import sys
import time

LIBREVNA_HOST = "localhost"
LIBREVNA_PORT = 19542
START_FREQ    = 1e6
STOP_FREQ     = 6e9
NUM_POINTS    = 501
IF_BANDWIDTH  = 1000
FIN_POLL_INTERVAL = 0.05
FIN_TIMEOUT       = 30.0
# Calibration is specific to your VNA. If this
# file exists it is loaded before each sweep.
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.cal")


def send(sock, command: str) -> None:
    sock.sendall((command + "\n").encode())


def query(sock, command: str, timeout: float = 5.0, idle: float = 0.2) -> str:
    """Send a command and collect everything received.

    The protocol gives no end-of-message marker, so completion can only be
    detected by a read timing out. `timeout` bounds the wait for the first
    byte (device may be slow to start responding); once data is flowing,
    `idle` is used instead so we don't sit through the full `timeout` again
    just to confirm no more bytes are coming.
    """
    sock.sendall((command + "\n").encode())
    sock.settimeout(timeout)
    received = b""
    try:
        chunk = sock.recv(4096)
        while chunk:
            received += chunk
            sock.settimeout(idle)
            chunk = sock.recv(4096)
    except socket.timeout:
        pass  # idle/timeout = end of response
    return received.decode().strip()


def wait_for_sweep(sock, timeout: float) -> None:
    """Wait for one full fresh sweep by watching FIN? go FALSE -> TRUE.

    Checking for TRUE alone races with a stale TRUE left over from the
    sweep in progress before this one was configured.
    """
    deadline = time.time() + timeout
    while query(sock, ":VNA:ACQ:FIN?") != "FALSE":
        if time.time() > deadline:
            raise TimeoutError("Timed out waiting for sweep to start")
        time.sleep(FIN_POLL_INTERVAL)
    while query(sock, ":VNA:ACQ:FIN?") != "TRUE":
        if time.time() > deadline:
            raise TimeoutError("Timed out waiting for sweep to finish")
        time.sleep(FIN_POLL_INTERVAL)


def apply_calibration(sock) -> None:
    """Load CAL_FILE if present; otherwise warn when no calibration is active."""
    if os.path.exists(CAL_FILE):
        # SCPI splits arguments on spaces, so such a path can never load.
        if " " in CAL_FILE:
            raise RuntimeError(f"Calibration path must not contain spaces: {CAL_FILE}")
        if query(sock, f":VNA:CAL:LOAD? {CAL_FILE}") != "TRUE":
            raise RuntimeError(f"LibreVNA could not load calibration: {CAL_FILE}")
    active = query(sock, ":VNA:CAL:ACTIVE?")
    if active == "None":
        print("WARNING: no calibration active, results are uncalibrated", file=sys.stderr)
    else:
        print(f"Calibration: {active}")


def run_measurement(output_path: str) -> None:
    with socket.create_connection((LIBREVNA_HOST, LIBREVNA_PORT), timeout=10) as sock:

        idn = query(sock, "*IDN?")
        print(f"Connected: {idn}")

        dev = query(sock, ":DEV:CONN?")
        if dev == "Not connected":
            send(sock, ":DEV:CONN")
            dev = query(sock, ":DEV:CONN?")
            if dev == "Not connected":
                raise RuntimeError("No LibreVNA device found")
        print(f"Device: {dev}")

        send(sock, ":DEV:MODE VNA")
        apply_calibration(sock)
        send(sock, ":VNA:SWEEP FREQUENCY")
        send(sock, f":VNA:FREQuency:START {int(START_FREQ)}")
        send(sock, f":VNA:FREQuency:STOP {int(STOP_FREQ)}")
        send(sock, f":VNA:ACQ:POINTS {NUM_POINTS}")
        send(sock, f":VNA:ACQ:IFBW {int(IF_BANDWIDTH)}")

        print("Waiting for sweep to complete...")
        wait_for_sweep(sock, FIN_TIMEOUT)

        print("Fetching S1P data...")
        touchstone = query(sock, ":VNA:TRACE:TOUCHSTONE? S11", timeout=5.0, idle=0.3)

    if not touchstone:
        raise RuntimeError("Empty Touchstone response")

    # output_path should be a file, e.g. measurement.s1p
    with open(output_path, "w") as f:
        f.write(touchstone)
        if not touchstone.endswith("\n"):
            f.write("\n")

    print(f"S1P saved to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: run_librevna.py <output_path.s1p>", file=sys.stderr)
        sys.exit(1)
    try:
        run_measurement(sys.argv[1])
    except Exception as e:
        print(f"LibreVNA measurement failed: {e}", file=sys.stderr)
        sys.exit(1)
