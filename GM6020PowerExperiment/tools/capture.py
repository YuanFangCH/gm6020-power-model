"""Check the C board serial link or download a frozen LOG segment to CSV."""
import argparse
import csv
from pathlib import Path
import time


def check_link(port, timeout_s=2):
    port.write(b"\r\nPING\r\nSTATUS\r\n")
    deadline = time.monotonic() + timeout_s
    pending = bytearray()
    received = 0
    pong = False
    status = None
    vofa = False
    while time.monotonic() < deadline:
        chunk = port.read_until(b"\n", size=512)
        received += len(chunk)
        pending.extend(chunk)
        if not pending.endswith(b"\n"):
            if len(pending) >= 512:
                pending.clear()
            continue
        line = bytes(pending).rstrip(b"\r\n")
        pending.clear()
        pong |= line == b"PONG"
        if line.startswith(b"state=") and b"time_ms=" in line:
            status = line.decode("ascii", errors="replace")
        vofa |= line.startswith(b"vofa:")
        if pong and status and vofa:
            break

    summary = (f"Received {received} bytes. PONG: {pong}, "
               f"STATUS: {status is not None}, FireWater: {vofa}")
    return pong and status is not None and vofa, summary, status


def read_segment(port, timeout_s=45):
    port.write(b"LOG DUMP\n")
    deadline = time.monotonic() + timeout_s
    pending = bytearray()
    header = None
    rows = []
    while time.monotonic() < deadline:
        pending.extend(port.read_until(b"\n", size=512))
        if not pending.endswith(b"\n"):
            if len(pending) >= 512:
                raise ValueError("serial line exceeds 511 bytes")
            continue
        line = pending.decode("ascii").rstrip("\r\n")
        pending.clear()
        if line.startswith("ERR "):
            raise ValueError(line)
        if line.startswith("LOG CSV,"):
            if header is not None:
                raise ValueError("duplicate log header")
            header = line.split(",")[1:]
            if header[:3] != ["t_ms", "motor_ms", "motor_valid"] or header[-1] != "timing_valid":
                raise ValueError("unrecognized log schema")
        elif line.startswith("LOG,"):
            row = line.split(",")[1:]
            if header is None or len(row) != len(header) or len(rows) >= 1024:
                raise ValueError("malformed log row")
            rows.append(row)
        elif line.startswith("LOG END,"):
            _, count, state = line.split(",")
            if header is None or int(count) != len(rows) or not rows or state not in ("2", "3"):
                raise ValueError("incomplete log or invalid footer")
            return header, rows
    raise TimeoutError(f"LOG END not received ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="e.g. COM5")
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true", help="verify PONG, STATUS and FireWater")
    args = parser.parse_args()

    import serial

    if args.check:
        if args.output is not None:
            parser.error("omit the output path with --check")
        try:
            with serial.Serial(args.port, 115200, timeout=0.2, write_timeout=2) as port:
                port.reset_input_buffer()
                passed, summary, status = check_link(port)
        except OSError as error:
            parser.exit(1, f"{error}\n")
        print(summary)
        if status:
            print(status)
        return 0 if passed else 1

    if args.output is None:
        parser.error("an output path is required to download a log")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        with serial.Serial(args.port, 115200, timeout=0.2, write_timeout=2) as port:
            port.reset_input_buffer()
            header, rows = read_segment(port)
        with args.output.open("x", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {len(rows)} samples to {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())
