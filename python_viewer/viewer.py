#!/usr/bin/env python3
"""
AD5940 Urine Output Impedance Monitor - Real-Time Serial Viewer

Displays bioimpedance spectroscopy data from the AD5940 in four subplots:
  1. Bode Magnitude  (|Z| vs Frequency, log-log)
  2. Bode Phase      (Phase vs Frequency, semilog-x)
  3. Nyquist          (Real(Z) vs -Imag(Z))
  4. Volume Trend     (|Z| at reference frequency vs sweep number)

Serial data format (CSV over UART):
  URINE,<sweep>,<freq_hz>,<mag_ohm>,<phase_deg>
  SWEEP_DONE,<sweep>,<elapsed_ms>

CSV output columns:
  elapsed_s, sweep, freq_hz, mag_ohm, phase_deg, real_ohm, imag_ohm

Usage:
  python viewer.py [COM_PORT] [--baud BAUD] [--ref-freq FREQ]

Dependencies: pyserial, matplotlib, numpy
"""

import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ---------------------------------------------------------------------------
# Data parsing
# ---------------------------------------------------------------------------

class SweepPoint:
    """A single impedance measurement point within a sweep."""
    __slots__ = ("freq_hz", "mag_ohm", "phase_deg")

    def __init__(self, freq_hz, mag_ohm, phase_deg):
        self.freq_hz = freq_hz
        self.mag_ohm = mag_ohm
        self.phase_deg = phase_deg


def parse_urine_line(line):
    """Parse a URINE CSV line and return a SweepPoint, or None on failure.

    Expected format:
        URINE,<sweep>,<freq_hz>,<mag_ohm>,<phase_deg>[,...]
    Trailing fields (e.g. IMU zeros) are ignored.
    """
    parts = line.strip().split(",")
    if len(parts) < 5 or parts[0] != "URINE":
        return None, None
    try:
        sweep_num = int(parts[1])
        freq_hz = float(parts[2])
        mag_ohm = float(parts[3])
        phase_deg = float(parts[4])
        return sweep_num, SweepPoint(freq_hz, mag_ohm, phase_deg)
    except (ValueError, IndexError):
        return None, None


def parse_sweep_done(line):
    """Parse a SWEEP_DONE line.  Returns (sweep_num, elapsed_ms) or (None, None)."""
    parts = line.strip().split(",")
    if len(parts) < 3 or parts[0] != "SWEEP_DONE":
        return None, None
    try:
        return int(parts[1]), int(parts[2])
    except (ValueError, IndexError):
        return None, None


def find_closest_freq_index(freqs, target_freq):
    """Return the index of the frequency array closest to *target_freq*."""
    if len(freqs) == 0:
        return None
    return int(np.argmin(np.abs(np.array(freqs) - target_freq)))


# ---------------------------------------------------------------------------
# Serial helper
# ---------------------------------------------------------------------------

MAX_BYTES_PER_FRAME = 32000  # cap how much we read per animation tick


def open_serial(port, baud):
    """Open the serial port with non-blocking reads.  Returns the serial
    object or raises on failure."""
    ser = serial.Serial(
        port, baud,
        timeout=0,               # non-blocking
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
    )
    ser.reset_input_buffer()
    return ser


# ---------------------------------------------------------------------------
# Viewer application
# ---------------------------------------------------------------------------

class UrineOutputViewer:
    """Real-time matplotlib viewer for AD5940 BIS sweep data."""

    def __init__(self, port, baud, ref_freq, csv_path=None):
        self.port = port
        self.baud = baud
        self.ref_freq = ref_freq

        # CSV file logging
        self.csv_file = None
        self.csv_writer = None
        self.start_time = time.time()
        if csv_path:
            self.csv_file = open(csv_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "elapsed_s", "sweep", "freq_hz",
                "mag_ohm", "phase_deg", "real_ohm", "imag_ohm"
            ])
            self.csv_file.flush()

        # Serial state
        self.ser = None
        self.serial_buf = ""           # leftover bytes not yet forming a line
        self.serial_error = ""

        # Current sweep being accumulated
        self.current_sweep_num = None
        self.current_sweep_points = []  # list[SweepPoint]
        self.points_received = 0        # count for status display
        self._last_dbg = ""            # last DBG line for status display

        # Completed sweep data (kept for plotting)
        self.prev_freqs = None          # numpy array, previous sweep
        self.prev_mags = None
        self.prev_phases = None

        self.cur_freqs = None           # numpy array, latest completed sweep
        self.cur_mags = None
        self.cur_phases = None

        self.last_sweep_num = -1

        # Volume trend history
        self.trend_sweeps = []          # sweep numbers
        self.trend_z_at_ref = []        # |Z| at reference freq per sweep

        # ---------- Build figure ------------------------------------------
        self.fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        self.fig.canvas.manager.set_window_title(
            "AD5940 Urine Output Impedance Monitor")
        self.fig.subplots_adjust(hspace=0.38, wspace=0.30,
                                 left=0.08, right=0.96,
                                 top=0.94, bottom=0.08)

        self.ax_bode_mag = axes[0, 0]
        self.ax_bode_ph = axes[0, 1]
        self.ax_nyquist = axes[1, 0]
        self.ax_trend = axes[1, 1]

        # -- Bode Magnitude (log-log) --
        self.ax_bode_mag.set_title("Impedance Magnitude")
        self.ax_bode_mag.set_xlabel("Frequency (Hz)")
        self.ax_bode_mag.set_ylabel("|Z| (Ohm)")
        self.ax_bode_mag.set_xscale("log")
        self.ax_bode_mag.set_yscale("log")
        self.ax_bode_mag.grid(True, which="both", linestyle="--", alpha=0.5)
        self.line_mag_prev, = self.ax_bode_mag.plot(
            [], [], color="lightgray", linewidth=1.0, label="Previous")
        self.line_mag_cur, = self.ax_bode_mag.plot(
            [], [], color="tab:blue", linewidth=1.5, label="Current")
        self.ax_bode_mag.legend(loc="upper right", fontsize=8)

        # -- Bode Phase (semilog-x) --
        self.ax_bode_ph.set_title("Impedance Phase")
        self.ax_bode_ph.set_xlabel("Frequency (Hz)")
        self.ax_bode_ph.set_ylabel("Phase (deg)")
        self.ax_bode_ph.set_xscale("log")
        self.ax_bode_ph.grid(True, which="both", linestyle="--", alpha=0.5)
        self.line_ph_prev, = self.ax_bode_ph.plot(
            [], [], color="lightgray", linewidth=1.0, label="Previous")
        self.line_ph_cur, = self.ax_bode_ph.plot(
            [], [], color="tab:orange", linewidth=1.5, label="Current")
        self.ax_bode_ph.legend(loc="upper right", fontsize=8)

        # -- Nyquist --
        self.ax_nyquist.set_title("Nyquist Plot")
        self.ax_nyquist.set_xlabel("Real(Z) (Ohm)")
        self.ax_nyquist.set_ylabel("-Imag(Z) (Ohm)")
        self.ax_nyquist.set_aspect("equal", adjustable="datalim")
        self.ax_nyquist.grid(True, linestyle="--", alpha=0.5)
        self.line_nyquist, = self.ax_nyquist.plot(
            [], [], "o-", color="tab:green", markersize=3, linewidth=1.2)

        # -- Volume Trend --
        self.ax_trend.set_title(
            f"|Z| at Reference Frequency vs Sweep")
        self.ax_trend.set_xlabel("Sweep Number")
        self.ax_trend.set_ylabel(f"|Z| at ~{self.ref_freq/1000:.0f} kHz (Ohm)")
        self.ax_trend.grid(True, linestyle="--", alpha=0.5)
        self.line_trend, = self.ax_trend.plot(
            [], [], "s-", color="tab:red", markersize=5, linewidth=1.2)

        # -- Status bar --
        self.status_text = self.fig.text(
            0.01, 0.01, "Connecting...", fontsize=8,
            family="monospace", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

        # Try initial serial connection
        self._connect_serial()

    # ------------------------------------------------------------------
    # Serial connection management
    # ------------------------------------------------------------------

    def _connect_serial(self):
        """Try to open (or reopen) the serial port."""
        if self.ser is not None and self.ser.is_open:
            return True
        try:
            self.ser = open_serial(self.port, self.baud)
            self.serial_error = ""
            self.serial_buf = ""
            return True
        except serial.SerialException as exc:
            self.serial_error = str(exc)
            self.ser = None
            return False

    def _close_serial(self):
        """Safely close the serial port."""
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    # ------------------------------------------------------------------
    # Non-blocking serial drain
    # ------------------------------------------------------------------

    def drain_serial(self):
        """Read available serial data, parse complete lines, and update
        internal state.  Returns (bytes_read, lines_parsed)."""

        if self.ser is None or not self.ser.is_open:
            # Attempt reconnect every call (rate-limited by animation interval)
            if not self._connect_serial():
                return 0, 0

        try:
            waiting = self.ser.in_waiting
        except (serial.SerialException, OSError):
            self._close_serial()
            self.serial_error = "Lost connection"
            return 0, 0

        if waiting <= 0:
            return 0, 0

        n_read = min(waiting, MAX_BYTES_PER_FRAME)
        try:
            raw = self.ser.read(n_read)
        except (serial.SerialException, OSError) as exc:
            self._close_serial()
            self.serial_error = str(exc)
            return 0, 0

        if not raw:
            return 0, 0

        # Decode and split into lines, keeping a remainder buffer
        self.serial_buf += raw.decode(errors="replace")
        # Safety cap on buffer size to prevent runaway memory
        if len(self.serial_buf) > 200_000:
            self.serial_buf = self.serial_buf[-50_000:]

        lines = self.serial_buf.split("\n")
        # Last element is either empty (line ended with \n) or a partial line
        self.serial_buf = lines[-1]
        complete_lines = lines[:-1]

        parsed = 0
        for line in complete_lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Try SWEEP_DONE first (shorter check)
            sweep_num, elapsed = parse_sweep_done(line)
            if sweep_num is not None:
                self._finalise_sweep(sweep_num, elapsed)
                parsed += 1
                continue

            # DBG diagnostic line — log to file and store last values
            if line.startswith("DBG,"):
                self._last_dbg = line
                if self.csv_writer:
                    elapsed = time.time() - self.start_time
                    self.csv_writer.writerow([f"{elapsed:.3f}", line])
                    self.csv_file.flush()
                continue

            # DFT raw values line — log to file
            if line.startswith("DFT,") or line.startswith("RTIA_CAL,"):
                if self.csv_writer:
                    elapsed = time.time() - self.start_time
                    self.csv_writer.writerow([f"{elapsed:.3f}", line])
                    self.csv_file.flush()
                continue

            # Try URINE data point
            sweep_num, point = parse_urine_line(line)
            if point is not None:
                # If the sweep number changed unexpectedly (without
                # SWEEP_DONE), start fresh for the new sweep.
                if (self.current_sweep_num is not None
                        and sweep_num != self.current_sweep_num):
                    self.current_sweep_points = []
                self.current_sweep_num = sweep_num
                self.current_sweep_points.append(point)
                self.points_received += 1
                parsed += 1

                # Log to CSV file
                if self.csv_writer:
                    elapsed = time.time() - self.start_time
                    phase_rad = math.radians(point.phase_deg)
                    real_z = point.mag_ohm * math.cos(phase_rad)
                    imag_z = point.mag_ohm * math.sin(phase_rad)
                    self.csv_writer.writerow([
                        f"{elapsed:.3f}", sweep_num, f"{point.freq_hz:.2f}",
                        f"{point.mag_ohm:.4f}", f"{point.phase_deg:.3f}",
                        f"{real_z:.4f}", f"{imag_z:.4f}"
                    ])
                    self.csv_file.flush()

        return n_read, parsed

    # ------------------------------------------------------------------
    # Sweep finalisation
    # ------------------------------------------------------------------

    def _finalise_sweep(self, sweep_num, elapsed_ms):
        """Called when SWEEP_DONE is received.  Converts the accumulated
        points into numpy arrays for plotting and computes the volume
        trend value."""
        pts = self.current_sweep_points
        if len(pts) == 0:
            return

        freqs = np.array([p.freq_hz for p in pts])
        mags = np.array([p.mag_ohm for p in pts])
        phases = np.array([p.phase_deg for p in pts])

        # Sort by frequency (should already be sorted, but be safe)
        order = np.argsort(freqs)
        freqs = freqs[order]
        mags = mags[order]
        phases = phases[order]

        # Shift previous sweep and store new current
        self.prev_freqs = self.cur_freqs
        self.prev_mags = self.cur_mags
        self.prev_phases = self.cur_phases

        self.cur_freqs = freqs
        self.cur_mags = mags
        self.cur_phases = phases
        self.last_sweep_num = sweep_num

        # Volume trend: |Z| at the reference frequency
        idx = find_closest_freq_index(freqs, self.ref_freq)
        if idx is not None:
            self.trend_sweeps.append(sweep_num)
            self.trend_z_at_ref.append(mags[idx])

        # Reset for next sweep
        self.current_sweep_points = []
        self.current_sweep_num = None

    # ------------------------------------------------------------------
    # Plot update
    # ------------------------------------------------------------------

    def update_plots(self):
        """Refresh all four subplots with the latest completed sweep."""

        # ---- Bode Magnitude ----
        if self.prev_freqs is not None:
            self.line_mag_prev.set_data(self.prev_freqs, self.prev_mags)
        if self.cur_freqs is not None:
            self.line_mag_cur.set_data(self.cur_freqs, self.cur_mags)
            self.ax_bode_mag.relim()
            self.ax_bode_mag.autoscale_view()

        # ---- Bode Phase ----
        if self.prev_freqs is not None:
            self.line_ph_prev.set_data(self.prev_freqs, self.prev_phases)
        if self.cur_freqs is not None:
            self.line_ph_cur.set_data(self.cur_freqs, self.cur_phases)
            self.ax_bode_ph.relim()
            self.ax_bode_ph.autoscale_view()

        # ---- Nyquist ----
        if self.cur_freqs is not None:
            phase_rad = np.deg2rad(self.cur_phases)
            real_z = self.cur_mags * np.cos(phase_rad)
            neg_imag_z = self.cur_mags * np.sin(phase_rad)  # -(-Im) = +sin for convention
            # Convention: -Imag(Z) on Y axis.  For capacitive loads phase < 0,
            # so Imag(Z) = |Z|*sin(phase) < 0, and -Imag(Z) > 0.
            # We negate here so the conventional semicircle appears in upper half-plane.
            self.line_nyquist.set_data(real_z, -neg_imag_z)
            self.ax_nyquist.relim()
            self.ax_nyquist.autoscale_view()

        # ---- Volume Trend ----
        if len(self.trend_sweeps) > 0:
            self.line_trend.set_data(self.trend_sweeps, self.trend_z_at_ref)
            self.ax_trend.relim()
            self.ax_trend.autoscale_view()

    def update_status(self, bytes_read, lines_parsed):
        """Update the status bar text at the bottom of the figure."""
        if self.serial_error:
            state = f"ERROR: {self.serial_error}"
        elif self.ser is not None and self.ser.is_open:
            try:
                buf_waiting = self.ser.in_waiting
            except Exception:
                buf_waiting = "?"
            state = f"Connected on {self.port}"
            state += f"  |  buf={buf_waiting}"
        else:
            state = "Disconnected"

        sweep_display = self.last_sweep_num if self.last_sweep_num >= 0 else "-"
        in_progress = len(self.current_sweep_points)

        # Parse last DBG line for status display
        dbg_str = ""
        if self._last_dbg:
            try:
                dp = self._last_dbg.split(",")
                dbg_str = (f"  fifo={dp[1]} res={dp[2]} "
                           f"rcal=({dp[3]},{dp[4]}) "
                           f"rsync={dp[6]} ovf={dp[7]}")
            except (IndexError, ValueError):
                dbg_str = ""

        self.status_text.set_text(
            f"Sweep: {sweep_display}  |  "
            f"Points (this sweep): {in_progress}  |  "
            f"Total pts recv: {self.points_received}  |  "
            f"Trends: {len(self.trend_sweeps)}  |  "
            f"{state}{dbg_str}"
        )

    # ------------------------------------------------------------------
    # Animation callback
    # ------------------------------------------------------------------

    def animate(self, _frame):
        """Called by FuncAnimation on every tick."""
        bytes_read, lines_parsed = self.drain_serial()
        self.update_plots()
        self.update_status(bytes_read, lines_parsed)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self):
        """Start the viewer (blocking -- opens the matplotlib window)."""
        self._anim = FuncAnimation(
            self.fig, self.animate,
            interval=200,          # milliseconds between frames
            blit=False,
            cache_frame_data=False,
        )
        plt.show()

        # Cleanup on window close
        self._close_serial()
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_parser():
    """Build the argparse ArgumentParser."""
    parser = argparse.ArgumentParser(
        description="Real-time viewer for AD5940 Urine Output BIS data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python viewer.py COM5\n"
            "  python viewer.py /dev/ttyUSB0 --baud 115200\n"
            "  python viewer.py COM3 --ref-freq 10000\n"
        ),
    )
    parser.add_argument(
        "port", nargs="?", default="COM5",
        help="Serial port (default: COM5)")
    parser.add_argument(
        "--baud", type=int, default=230400,
        help="Baud rate (default: 230400)")
    parser.add_argument(
        "--ref-freq", type=float, default=50000.0, dest="ref_freq",
        help="Reference frequency in Hz for volume trend plot (default: 50000)")
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="CSV output file path. If omitted, auto-generates timestamped filename.")
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Disable CSV file logging entirely.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Determine CSV output path
    if args.no_csv:
        csv_path = None
    elif args.output:
        csv_path = args.output
    else:
        csv_path = f"urine_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    print(f"AD5940 Urine Output Viewer")
    print(f"  Port      : {args.port}")
    print(f"  Baud      : {args.baud}")
    print(f"  Ref Freq  : {args.ref_freq} Hz")
    print(f"  CSV File  : {csv_path or 'disabled'}")
    print()

    viewer = UrineOutputViewer(
        port=args.port,
        baud=args.baud,
        ref_freq=args.ref_freq,
        csv_path=csv_path,
    )
    viewer.run()


if __name__ == "__main__":
    main()
