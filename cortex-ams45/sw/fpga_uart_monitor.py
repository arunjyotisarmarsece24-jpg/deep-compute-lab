#!/usr/bin/env python3
"""
CORTEX-AMS45 // Cross-Platform FPGA USB-UART 0xA55A Neuromorphic Telemetry Monitor
Works on BOTH Windows (COMx via pyserial) and Linux (/dev/ttyUSB* via pyserial or termios).
Reads 12-byte telemetry packets from Digilent Arty S7 running cortex_ams45_fpga_top.v at 115200 baud:
  [0..1]  0xA5 0x5A sync header
  [2..3]  spike_count (big-endian u16)
  [4..5]  ltp_count   (big-endian u16)
  [6..7]  ltd_count   (big-endian u16)
  [8]     {ana_sleep, 1'b0, ch0_weight[5:0]}
  [9]     neuron_activity_mask
  [10]    0xC4 ("CORTEX-AMS45" tag)
  [11]    XOR checksum
"""
import argparse
import glob
import os
import sys


def decode_frame(frame):
    spk = (frame[2] << 8) | frame[3]
    ltp = (frame[4] << 8) | frame[5]
    ltd = (frame[6] << 8) | frame[7]
    sleep = (frame[8] >> 7) & 1
    w0 = frame[8] & 0x3F
    mask = frame[9]
    chk = frame[3] ^ frame[5] ^ frame[7] ^ (frame[8] & 0x3F) ^ mask
    ok = (frame[10] == 0xC4) and (chk == frame[11])
    return spk, ltp, ltd, sleep, w0, mask, ok


def read_loop(read_fn, close_fn, port_name):
    print(f"[INFO] Listening on {port_name} @ 115200 baud (Ctrl+C to exit)...")
    buf = bytearray()
    try:
        while True:
            chunk = read_fn(64)
            if not chunk:
                continue
            buf.extend(chunk)
            while len(buf) >= 12:
                idx = buf.find(b"\xA5\x5A")
                if idx < 0:
                    buf = buf[-1:]
                    break
                if idx > 0:
                    buf = buf[idx:]
                if len(buf) < 12:
                    break
                frame = bytes(buf[:12])
                buf = buf[12:]
                spk, ltp, ltd, sleep, w0, mask, ok = decode_frame(frame)
                bar = "#" * (w0 // 2)
                print(
                    f"[ARTY-S7] spikes={spk:5d} ltp={ltp:5d} ltd={ltd:5d} "
                    f"ch0_w={w0:2d}/63 [{bar:<31s}] sleep={sleep} act=0x{mask:02X} chk={'OK' if ok else 'ERR'}"
                )
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        close_fn()


def main():
    ap = argparse.ArgumentParser(description="CORTEX-AMS45 Arty S7 UART Telemetry Monitor")
    ap.add_argument("--port", default=None, help="Serial device e.g. COM4 (Windows) or /dev/ttyUSB1 (Linux)")
    args = ap.parse_args()

    try:
        import serial  # type: ignore
        import serial.tools.list_ports  # type: ignore
        has_pyserial = True
    except ImportError:
        has_pyserial = False

    if has_pyserial:
        port = args.port
        if not port:
            ports = [p.device for p in serial.tools.list_ports.comports()]
            port = ports[-1] if ports else None
        if not port:
            print("[INFO] No FPGA serial port found. Pass --port COMx (Windows) or --port /dev/ttyUSB1 (Linux).")
            sys.exit(0)
        ser = serial.Serial(port, 115200, timeout=1.0)
        read_loop(ser.read, ser.close, port)
        return

    if os.name == "nt":
        print("[ERROR] On Windows, install pyserial (`pip install pyserial`) and re-run with `--port COMx`.")
        sys.exit(1)

    import termios
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    port = args.port or (ports[-1] if ports else None)
    if not port:
        print("[INFO] No FPGA USB-UART device detected (/dev/ttyUSB* or /dev/ttyACM*) on this Linux host.")
        sys.exit(0)
    fd = os.open(port, os.O_RDONLY | os.O_NOCTTY)
    attrs = termios.tcgetattr(fd)
    attrs[0] = attrs[1] = attrs[3] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[4] = attrs[5] = termios.B115200
    attrs[6][termios.VMIN] = 1
    attrs[6][termios.VTIME] = 10
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    read_loop(lambda n: os.read(fd, n), lambda: os.close(fd), port)


if __name__ == "__main__":
    main()
