#!/usr/bin/env python3
"""
AD5940 Urine Output Impedance Monitor - Web UI Viewer

Real-time bioimpedance spectroscopy dashboard with:
  - Bode magnitude & phase plots
  - Nyquist plot
  - Delta-Z (baseline subtraction) magnitude & phase
  - BIS frequency ratio trend (Z_low / Z_high)
  - RCAL-normalized impedance trend
  - Re(Z) and Im(Z) decomposition trends
  - dZ/dt rate-of-change detection
  - Sweep-averaged impedance (N-sweep moving average with outlier rejection)
  - Cole-Cole parameter fitting (R0, Rinf, tau, alpha) per sweep

All computed values are logged to CSV. The web UI shows the most
important panels with a sweep window selector (last 100/200/500/all).

Usage:
  python webviewer.py [COM_PORT] [--baud BAUD] [--ref-freq FREQ]
  Then open http://localhost:5000 in a browser.

Dependencies: pyserial, flask, numpy, scipy
"""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
from scipy.optimize import curve_fit
import serial

from flask import Flask, render_template_string, jsonify

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASELINE_SWEEPS = 10       # Number of initial sweeps to average as baseline
AVG_WINDOW = 5             # Moving average window for sweep averaging
OUTLIER_SIGMA = 3.0        # Outlier rejection threshold in sigma
DZ_DT_WINDOW = 10          # Window for dZ/dt computation (sweeps)

# ---------------------------------------------------------------------------
# Cole-Cole model
# ---------------------------------------------------------------------------

def cole_cole_model(f, R0, Rinf, tau, alpha):
    """Cole-Cole impedance model: Z(f) = Rinf + (R0 - Rinf) / (1 + (j*2*pi*f*tau)^alpha)"""
    omega = 2.0 * np.pi * f
    denom = 1.0 + (1j * omega * tau) ** alpha
    Z = Rinf + (R0 - Rinf) / denom
    return Z

def cole_cole_mag_phase(f, R0, Rinf, tau, alpha):
    """Return (magnitude, phase_deg) arrays for Cole-Cole model."""
    Z = cole_cole_model(f, R0, Rinf, tau, alpha)
    return np.abs(Z), np.degrees(np.angle(Z))

def fit_cole_cole(freqs, mags, phases):
    """Fit Cole-Cole model to measured data. Returns (R0, Rinf, tau, alpha) or None."""
    if len(freqs) < 5:
        return None

    phase_rad = np.radians(phases)
    Z_real = mags * np.cos(phase_rad)
    Z_imag = mags * np.sin(phase_rad)
    Z_meas = Z_real + 1j * Z_imag

    def residuals(params):
        R0, Rinf, tau, alpha = params
        Z_model = cole_cole_model(freqs, R0, Rinf, tau, alpha)
        diff = Z_meas - Z_model
        return np.concatenate([diff.real, diff.imag])

    # Initial guesses from data
    R0_guess = mags[0]      # low-freq impedance
    Rinf_guess = mags[-1]   # high-freq impedance
    tau_guess = 1.0 / (2.0 * np.pi * freqs[len(freqs)//2])
    alpha_guess = 0.7

    try:
        from scipy.optimize import least_squares
        result = least_squares(
            residuals,
            [R0_guess, Rinf_guess, tau_guess, alpha_guess],
            bounds=([0, 0, 1e-9, 0.1], [1e6, 1e6, 1.0, 1.0]),
            max_nfev=200
        )
        if result.success or result.cost < 1e6:
            return tuple(result.x)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class SweepData:
    """Stores one complete sweep's data and all derived quantities."""
    __slots__ = (
        "sweep_num", "freqs", "mags", "phases",
        "real_z", "imag_z",
        # Delta-Z (baseline subtracted)
        "delta_mag", "delta_phase", "delta_real", "delta_imag",
        # RCAL normalized
        "rcal_norm_mags",
        # Cole-Cole fit
        "cole_R0", "cole_Rinf", "cole_tau", "cole_alpha",
        # Per-frequency-point BIS ratio
        "bis_ratio",
        # Averaged values
        "avg_mags", "avg_phases",
        # Timestamp
        "timestamp",
    )

    def __init__(self, sweep_num, freqs, mags, phases):
        self.sweep_num = sweep_num
        self.freqs = np.array(freqs)
        self.mags = np.array(mags)
        self.phases = np.array(phases)

        phase_rad = np.radians(self.phases)
        self.real_z = self.mags * np.cos(phase_rad)
        self.imag_z = self.mags * np.sin(phase_rad)

        # Placeholders — computed after baseline is available
        self.delta_mag = None
        self.delta_phase = None
        self.delta_real = None
        self.delta_imag = None
        self.rcal_norm_mags = None
        self.cole_R0 = None
        self.cole_Rinf = None
        self.cole_tau = None
        self.cole_alpha = None
        self.bis_ratio = None
        self.avg_mags = None
        self.avg_phases = None
        self.timestamp = time.time()


class AnalyticsEngine:
    """Computes all derived impedance analytics."""

    def __init__(self, ref_freq_low=10000.0, ref_freq_high=100000.0):
        self.ref_freq_low = ref_freq_low
        self.ref_freq_high = ref_freq_high
        self.sweeps = []           # list[SweepData]
        self.baseline_mag = None   # averaged baseline magnitude
        self.baseline_phase = None
        self.baseline_real = None
        self.baseline_imag = None
        self.baseline_set = False
        self.lock = threading.Lock()

        # Trend data (one value per sweep for time-series plots)
        self.trend_sweep_nums = []
        self.trend_z_ref_low = []    # |Z| at low ref freq
        self.trend_z_ref_high = []   # |Z| at high ref freq
        self.trend_bis_ratio = []    # Z_low / Z_high
        self.trend_delta_z_low = []  # ΔZ at low freq
        self.trend_delta_z_high = [] # ΔZ at high freq
        self.trend_dz_dt_low = []    # dZ/dt at low freq
        self.trend_dz_dt_high = []   # dZ/dt at high freq
        self.trend_real_low = []     # Re(Z) at low freq
        self.trend_imag_low = []     # Im(Z) at low freq
        self.trend_real_high = []
        self.trend_imag_high = []
        self.trend_cole_R0 = []
        self.trend_cole_Rinf = []
        self.trend_cole_tau = []
        self.trend_cole_alpha = []
        self.trend_rcal_mag = []     # RCAL magnitude from DBG line
        self.trend_timestamps = []

        # RCAL tracking from DBG lines
        self.last_rcal_mag = None

    def _find_freq_idx(self, freqs, target):
        """Find closest frequency index."""
        return int(np.argmin(np.abs(freqs - target)))

    def _compute_baseline(self):
        """Compute baseline from first N sweeps."""
        if len(self.sweeps) < BASELINE_SWEEPS:
            return
        if self.baseline_set:
            return

        mag_stack = np.array([s.mags for s in self.sweeps[:BASELINE_SWEEPS]])
        phase_stack = np.array([s.phases for s in self.sweeps[:BASELINE_SWEEPS]])
        real_stack = np.array([s.real_z for s in self.sweeps[:BASELINE_SWEEPS]])
        imag_stack = np.array([s.imag_z for s in self.sweeps[:BASELINE_SWEEPS]])

        self.baseline_mag = np.mean(mag_stack, axis=0)
        self.baseline_phase = np.mean(phase_stack, axis=0)
        self.baseline_real = np.mean(real_stack, axis=0)
        self.baseline_imag = np.mean(imag_stack, axis=0)
        self.baseline_set = True

        # Retroactively compute delta-Z for baseline sweeps
        for s in self.sweeps[:BASELINE_SWEEPS]:
            s.delta_mag = s.mags - self.baseline_mag
            s.delta_phase = s.phases - self.baseline_phase
            s.delta_real = s.real_z - self.baseline_real
            s.delta_imag = s.imag_z - self.baseline_imag

    def _compute_sweep_average(self, sweep_data):
        """Compute moving average with outlier rejection for last N sweeps."""
        n = min(AVG_WINDOW, len(self.sweeps))
        if n < 2:
            sweep_data.avg_mags = sweep_data.mags.copy()
            sweep_data.avg_phases = sweep_data.phases.copy()
            return

        recent = self.sweeps[-n:]
        mag_stack = np.array([s.mags for s in recent])
        phase_stack = np.array([s.phases for s in recent])

        # Outlier rejection per frequency point
        mag_mean = np.mean(mag_stack, axis=0)
        mag_std = np.std(mag_stack, axis=0)
        phase_mean = np.mean(phase_stack, axis=0)
        phase_std = np.std(phase_stack, axis=0)

        # Mask outliers
        mag_std[mag_std == 0] = 1.0  # avoid div by zero
        phase_std[phase_std == 0] = 1.0

        avg_mags = np.zeros(len(sweep_data.freqs))
        avg_phases = np.zeros(len(sweep_data.freqs))

        for fi in range(len(sweep_data.freqs)):
            m_vals = mag_stack[:, fi]
            p_vals = phase_stack[:, fi]
            m_mask = np.abs(m_vals - mag_mean[fi]) < OUTLIER_SIGMA * mag_std[fi]
            p_mask = np.abs(p_vals - phase_mean[fi]) < OUTLIER_SIGMA * phase_std[fi]
            mask = m_mask & p_mask
            if np.sum(mask) > 0:
                avg_mags[fi] = np.mean(m_vals[mask])
                avg_phases[fi] = np.mean(p_vals[mask])
            else:
                avg_mags[fi] = m_vals[-1]
                avg_phases[fi] = p_vals[-1]

        sweep_data.avg_mags = avg_mags
        sweep_data.avg_phases = avg_phases

    def add_sweep(self, sweep_num, freqs, mags, phases):
        """Process a completed sweep and compute all analytics."""
        if len(freqs) < 2:
            return None

        # Enforce consistent sweep size — skip partial sweeps
        if self.sweeps and len(freqs) != len(self.sweeps[0].freqs):
            if not self.sweeps:
                pass  # first sweep sets the size
            else:
                return None  # skip mismatched sweep

        sd = SweepData(sweep_num, freqs, mags, phases)

        with self.lock:
            self.sweeps.append(sd)

            # Baseline
            self._compute_baseline()
            if self.baseline_set:
                sd.delta_mag = sd.mags - self.baseline_mag
                sd.delta_phase = sd.phases - self.baseline_phase
                sd.delta_real = sd.real_z - self.baseline_real
                sd.delta_imag = sd.imag_z - self.baseline_imag

            # BIS ratio
            idx_low = self._find_freq_idx(sd.freqs, self.ref_freq_low)
            idx_high = self._find_freq_idx(sd.freqs, self.ref_freq_high)
            if sd.mags[idx_high] > 0:
                sd.bis_ratio = sd.mags[idx_low] / sd.mags[idx_high]
            else:
                sd.bis_ratio = 0

            # RCAL normalization (if we have RCAL data)
            if self.last_rcal_mag is not None and self.last_rcal_mag > 0:
                # Just store raw RCAL for now — full normalization needs
                # the nominal RCAL from calibration
                sd.rcal_norm_mags = sd.mags.copy()

            # Sweep averaging
            self._compute_sweep_average(sd)

            # Cole-Cole fit (every 10th sweep to save CPU)
            if len(self.sweeps) % 10 == 0 or len(self.sweeps) <= BASELINE_SWEEPS:
                try:
                    result = fit_cole_cole(sd.freqs, sd.mags, sd.phases)
                    if result is not None:
                        sd.cole_R0, sd.cole_Rinf, sd.cole_tau, sd.cole_alpha = result
                except Exception:
                    pass
            else:
                # Copy from previous sweep
                if len(self.sweeps) >= 2:
                    prev = self.sweeps[-2]
                    sd.cole_R0 = prev.cole_R0
                    sd.cole_Rinf = prev.cole_Rinf
                    sd.cole_tau = prev.cole_tau
                    sd.cole_alpha = prev.cole_alpha

            # Update trend arrays
            self.trend_sweep_nums.append(sweep_num)
            self.trend_timestamps.append(sd.timestamp)
            self.trend_z_ref_low.append(float(sd.mags[idx_low]))
            self.trend_z_ref_high.append(float(sd.mags[idx_high]))
            self.trend_bis_ratio.append(float(sd.bis_ratio) if sd.bis_ratio else 0)
            self.trend_real_low.append(float(sd.real_z[idx_low]))
            self.trend_imag_low.append(float(sd.imag_z[idx_low]))
            self.trend_real_high.append(float(sd.real_z[idx_high]))
            self.trend_imag_high.append(float(sd.imag_z[idx_high]))

            if sd.delta_mag is not None:
                self.trend_delta_z_low.append(float(sd.delta_mag[idx_low]))
                self.trend_delta_z_high.append(float(sd.delta_mag[idx_high]))
            else:
                self.trend_delta_z_low.append(0)
                self.trend_delta_z_high.append(0)

            # dZ/dt: rate of change over window
            if len(self.trend_z_ref_low) >= 2:
                w = min(DZ_DT_WINDOW, len(self.trend_z_ref_low))
                dz_low = (self.trend_z_ref_low[-1] - self.trend_z_ref_low[-w]) / w
                dz_high = (self.trend_z_ref_high[-1] - self.trend_z_ref_high[-w]) / w
                self.trend_dz_dt_low.append(dz_low)
                self.trend_dz_dt_high.append(dz_high)
            else:
                self.trend_dz_dt_low.append(0)
                self.trend_dz_dt_high.append(0)

            if self.last_rcal_mag is not None:
                self.trend_rcal_mag.append(self.last_rcal_mag)
            else:
                self.trend_rcal_mag.append(0)

            # Cole-Cole trends
            self.trend_cole_R0.append(sd.cole_R0 if sd.cole_R0 is not None else float('nan'))
            self.trend_cole_Rinf.append(sd.cole_Rinf if sd.cole_Rinf is not None else float('nan'))
            self.trend_cole_tau.append(sd.cole_tau if sd.cole_tau is not None else float('nan'))
            self.trend_cole_alpha.append(sd.cole_alpha if sd.cole_alpha is not None else float('nan'))

        return sd

    def update_rcal(self, rcal_mag):
        """Update RCAL magnitude from DBG line."""
        self.last_rcal_mag = rcal_mag

    def get_snapshot(self, window=None):
        """Get data snapshot for the web UI. window=None means all."""
        with self.lock:
            n = len(self.trend_sweep_nums)
            if n == 0:
                return {"sweeps": 0}

            if window is not None and window < n:
                sl = slice(-window, None)
            else:
                sl = slice(None)

            # Latest sweep spectral data
            latest = self.sweeps[-1] if self.sweeps else None

            def safe_list(arr, s=sl):
                """Convert array slice to JSON-safe list."""
                chunk = arr[s] if isinstance(arr, list) else list(arr[s])
                return [x if not (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else None for x in chunk]

            data = {
                "sweeps": n,
                "sweep_nums": safe_list(self.trend_sweep_nums),
                # Trend lines
                "z_ref_low": safe_list(self.trend_z_ref_low),
                "z_ref_high": safe_list(self.trend_z_ref_high),
                "bis_ratio": safe_list(self.trend_bis_ratio),
                "delta_z_low": safe_list(self.trend_delta_z_low),
                "delta_z_high": safe_list(self.trend_delta_z_high),
                "dz_dt_low": safe_list(self.trend_dz_dt_low),
                "dz_dt_high": safe_list(self.trend_dz_dt_high),
                "real_low": safe_list(self.trend_real_low),
                "imag_low": safe_list(self.trend_imag_low),
                "real_high": safe_list(self.trend_real_high),
                "imag_high": safe_list(self.trend_imag_high),
                "cole_R0": safe_list(self.trend_cole_R0),
                "cole_Rinf": safe_list(self.trend_cole_Rinf),
                "cole_tau": safe_list(self.trend_cole_tau),
                "cole_alpha": safe_list(self.trend_cole_alpha),
                "rcal_mag": safe_list(self.trend_rcal_mag),
                # Frequencies for labels
                "ref_freq_low": self.ref_freq_low,
                "ref_freq_high": self.ref_freq_high,
            }

            # Latest sweep spectral data
            if latest is not None:
                data["latest"] = {
                    "sweep_num": latest.sweep_num,
                    "freqs": latest.freqs.tolist(),
                    "mags": latest.mags.tolist(),
                    "phases": latest.phases.tolist(),
                    "real_z": latest.real_z.tolist(),
                    "imag_z": latest.imag_z.tolist(),
                }
                if latest.avg_mags is not None:
                    data["latest"]["avg_mags"] = latest.avg_mags.tolist()
                    data["latest"]["avg_phases"] = latest.avg_phases.tolist()
                if latest.delta_mag is not None:
                    data["latest"]["delta_mag"] = latest.delta_mag.tolist()
                    data["latest"]["delta_phase"] = latest.delta_phase.tolist()
                if latest.cole_R0 is not None:
                    data["latest"]["cole"] = {
                        "R0": latest.cole_R0,
                        "Rinf": latest.cole_Rinf,
                        "tau": latest.cole_tau,
                        "alpha": latest.cole_alpha,
                    }

            return data


# ---------------------------------------------------------------------------
# Serial reader thread
# ---------------------------------------------------------------------------

class SerialReader:
    """Background thread reading serial data and feeding AnalyticsEngine."""

    def __init__(self, port, baud, engine, csv_path=None):
        self.port = port
        self.baud = baud
        self.engine = engine
        self.csv_path = csv_path
        self.csv_file = None
        self.csv_writer = None
        self.start_time = time.time()

        self.running = False
        self.thread = None
        self.status = "Disconnected"
        self.points_received = 0

        # Current sweep accumulation
        self.current_sweep_num = None
        self.current_freqs = []
        self.current_mags = []
        self.current_phases = []

    def start(self):
        if self.csv_path:
            self.csv_file = open(self.csv_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "elapsed_s", "sweep", "freq_hz", "mag_ohm", "phase_deg",
                "real_ohm", "imag_ohm",
                "delta_mag", "delta_phase", "delta_real", "delta_imag",
                "bis_ratio", "avg_mag", "avg_phase",
                "cole_R0", "cole_Rinf", "cole_tau", "cole_alpha",
                "rcal_mag", "dz_dt_low", "dz_dt_high",
            ])
            self.csv_file.flush()

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None

    def _run(self):
        ser = None
        buf = ""

        while self.running:
            # Connect
            if ser is None:
                try:
                    ser = serial.Serial(
                        self.port, self.baud, timeout=0.1,
                        bytesize=serial.EIGHTBITS,
                        parity=serial.PARITY_NONE,
                        stopbits=serial.STOPBITS_ONE,
                    )
                    ser.reset_input_buffer()
                    self.status = f"Connected on {self.port}"
                except serial.SerialException as e:
                    self.status = f"Error: {e}"
                    time.sleep(1)
                    continue

            # Read
            try:
                raw = ser.read(min(ser.in_waiting or 1, 32000))
                if not raw:
                    continue
            except (serial.SerialException, OSError) as e:
                self.status = f"Lost: {e}"
                ser = None
                time.sleep(1)
                continue

            buf += raw.decode(errors="replace")
            if len(buf) > 200_000:
                buf = buf[-50_000:]

            lines = buf.split("\n")
            buf = lines[-1]

            for line in lines[:-1]:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                self._process_line(line)

    def _process_line(self, line):
        """Process one serial line."""

        # SWEEP_DONE
        if line.startswith("SWEEP_DONE,"):
            parts = line.split(",")
            if len(parts) >= 2:
                self._finalize_sweep()
            # Log raw line
            self._log_raw(line)
            return

        # DBG line — extract RCAL magnitude
        if line.startswith("DBG,"):
            try:
                parts = line.split(",")
                rcal_mag = float(parts[5])
                self.engine.update_rcal(rcal_mag)
            except (IndexError, ValueError):
                pass
            self._log_raw(line)
            return

        # DFT / RTIA_CAL — just log
        if line.startswith("DFT,") or line.startswith("RTIA_CAL,"):
            self._log_raw(line)
            return

        # URINE data line
        if line.startswith("URINE,"):
            parts = line.split(",")
            if len(parts) < 5:
                return
            try:
                sweep_num = int(parts[1])
                freq_hz = float(parts[2])
                mag_ohm = float(parts[3])
                phase_deg = float(parts[4])
            except (ValueError, IndexError):
                return

            # New sweep started?
            if self.current_sweep_num is not None and sweep_num != self.current_sweep_num:
                self._finalize_sweep()

            self.current_sweep_num = sweep_num
            self.current_freqs.append(freq_hz)
            self.current_mags.append(mag_ohm)
            self.current_phases.append(phase_deg)
            self.points_received += 1

    def _finalize_sweep(self):
        """Complete current sweep and push to analytics."""
        if not self.current_freqs:
            self.current_sweep_num = None
            return

        sweep_num = self.current_sweep_num
        freqs = self.current_freqs[:]
        mags = self.current_mags[:]
        phases = self.current_phases[:]

        # Sort by frequency
        order = np.argsort(freqs)
        freqs = [freqs[i] for i in order]
        mags = [mags[i] for i in order]
        phases = [phases[i] for i in order]

        sd = self.engine.add_sweep(sweep_num, freqs, mags, phases)

        # Write to CSV — one row per frequency point with all analytics
        if self.csv_writer and sd is not None:
            elapsed = time.time() - self.start_time
            for fi in range(len(sd.freqs)):
                phase_rad = math.radians(sd.phases[fi])
                real_z = sd.mags[fi] * math.cos(phase_rad)
                imag_z = sd.mags[fi] * math.sin(phase_rad)

                row = [
                    f"{elapsed:.3f}",
                    sweep_num,
                    f"{sd.freqs[fi]:.2f}",
                    f"{sd.mags[fi]:.4f}",
                    f"{sd.phases[fi]:.3f}",
                    f"{real_z:.4f}",
                    f"{imag_z:.4f}",
                    # Delta-Z
                    f"{sd.delta_mag[fi]:.4f}" if sd.delta_mag is not None else "",
                    f"{sd.delta_phase[fi]:.3f}" if sd.delta_phase is not None else "",
                    f"{sd.delta_real[fi]:.4f}" if sd.delta_real is not None else "",
                    f"{sd.delta_imag[fi]:.4f}" if sd.delta_imag is not None else "",
                    # BIS ratio (same for all freq in sweep)
                    f"{sd.bis_ratio:.4f}" if sd.bis_ratio else "",
                    # Averaged
                    f"{sd.avg_mags[fi]:.4f}" if sd.avg_mags is not None else "",
                    f"{sd.avg_phases[fi]:.3f}" if sd.avg_phases is not None else "",
                    # Cole-Cole (same for all freq in sweep)
                    f"{sd.cole_R0:.4f}" if sd.cole_R0 is not None else "",
                    f"{sd.cole_Rinf:.4f}" if sd.cole_Rinf is not None else "",
                    f"{sd.cole_tau:.6e}" if sd.cole_tau is not None else "",
                    f"{sd.cole_alpha:.4f}" if sd.cole_alpha is not None else "",
                    # RCAL
                    f"{self.engine.last_rcal_mag:.2f}" if self.engine.last_rcal_mag else "",
                    # dZ/dt (same for all freq)
                    f"{self.engine.trend_dz_dt_low[-1]:.6f}" if self.engine.trend_dz_dt_low else "",
                    f"{self.engine.trend_dz_dt_high[-1]:.6f}" if self.engine.trend_dz_dt_high else "",
                ]
                self.csv_writer.writerow(row)
            self.csv_file.flush()

        # Reset
        self.current_sweep_num = None
        self.current_freqs = []
        self.current_mags = []
        self.current_phases = []

    def _log_raw(self, line):
        """Log a raw diagnostic line to CSV."""
        if self.csv_writer:
            elapsed = time.time() - self.start_time
            self.csv_writer.writerow([f"{elapsed:.3f}", line])
            self.csv_file.flush()


# ---------------------------------------------------------------------------
# CSV Replay reader (for offline analysis of existing CSV files)
# ---------------------------------------------------------------------------

class CsvReplayReader:
    """Replays an existing CSV file through the AnalyticsEngine."""

    def __init__(self, csv_path, engine, speed=0):
        """speed=0 means load all at once. speed>0 means sweeps/second."""
        self.csv_path = csv_path
        self.engine = engine
        self.speed = speed
        self.status = "Replaying"
        self.points_received = 0
        self.thread = None
        self.running = False

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _run(self):
        """Parse the CSV and feed sweeps to the engine."""
        import csv as csv_mod

        current_sweep = None
        freqs, mags, phases = [], [], []
        last_rcal_mag = None

        with open(self.csv_path, "r") as f:
            reader = csv_mod.reader(f)
            header = next(reader, None)

            for row in reader:
                if not self.running:
                    break
                if len(row) < 2:
                    continue

                # Check for embedded DBG/DFT lines (old format: elapsed, "DBG,...")
                if len(row) >= 2 and isinstance(row[1], str):
                    cell = row[1].strip()
                    if cell.startswith("DBG,"):
                        try:
                            parts = cell.split(",")
                            rcal_mag = float(parts[5])
                            self.engine.update_rcal(rcal_mag)
                            last_rcal_mag = rcal_mag
                        except (IndexError, ValueError):
                            pass
                        continue
                    if cell.startswith("DFT,") or cell.startswith("RTIA_CAL,") or cell.startswith("SWEEP_DONE,"):
                        continue

                # Normal data row: elapsed_s, sweep, freq_hz, mag_ohm, phase_deg, ...
                if len(row) < 5:
                    continue
                try:
                    sweep_num = int(row[1])
                    freq_hz = float(row[2])
                    mag_ohm = float(row[3])
                    phase_deg = float(row[4])
                except (ValueError, IndexError):
                    continue

                # New sweep?
                if current_sweep is not None and sweep_num != current_sweep:
                    if freqs:
                        self.engine.add_sweep(current_sweep, freqs, mags, phases)
                        n = len(self.engine.trend_sweep_nums)
                        if n % 500 == 0:
                            print(f"  Loaded {n} sweeps...")
                        if self.speed > 0:
                            time.sleep(1.0 / self.speed)
                    freqs, mags, phases = [], [], []

                current_sweep = sweep_num
                freqs.append(freq_hz)
                mags.append(mag_ohm)
                phases.append(phase_deg)
                self.points_received += 1

            # Final sweep
            if freqs:
                self.engine.add_sweep(current_sweep, freqs, mags, phases)

        self.status = f"Replay complete ({self.engine.trend_sweep_nums[-1] if self.engine.trend_sweep_nums else 0} sweeps)"


# ---------------------------------------------------------------------------
# Flask web app
# ---------------------------------------------------------------------------

app = Flask(__name__)
engine = None   # set in main()
reader = None   # set in main()

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AD5940 Urine Output Monitor</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #0f1117;
    color: #e0e0e0;
    overflow-x: hidden;
  }
  .header {
    background: #1a1d27;
    border-bottom: 1px solid #2a2d3a;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
  }
  .header h1 {
    font-size: 16px;
    font-weight: 600;
    color: #7eb8ff;
  }
  .header .controls {
    display: flex;
    gap: 12px;
    align-items: center;
  }
  .header .controls label {
    font-size: 12px;
    color: #888;
  }
  .header .controls select, .header .controls button {
    background: #2a2d3a;
    border: 1px solid #3a3d4a;
    color: #e0e0e0;
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
  }
  .header .controls select:hover, .header .controls button:hover {
    border-color: #7eb8ff;
  }
  .status-bar {
    background: #1a1d27;
    border-bottom: 1px solid #2a2d3a;
    padding: 6px 24px;
    font-size: 11px;
    font-family: 'SF Mono', Consolas, monospace;
    color: #888;
    display: flex;
    gap: 24px;
  }
  .status-bar .stat {
    display: flex;
    gap: 6px;
  }
  .status-bar .stat .label { color: #666; }
  .status-bar .stat .value { color: #aaa; }
  .status-bar .stat .value.good { color: #4ade80; }
  .status-bar .stat .value.warn { color: #fbbf24; }

  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 2px;
    padding: 2px;
  }
  .grid.three-col {
    grid-template-columns: 1fr 1fr 1fr;
  }
  .panel {
    background: #1a1d27;
    border: 1px solid #2a2d3a;
    border-radius: 4px;
    overflow: hidden;
  }
  .panel-title {
    padding: 8px 12px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #7eb8ff;
    border-bottom: 1px solid #2a2d3a;
    background: #161821;
  }
  .panel .plot {
    width: 100%;
    height: 280px;
  }
  .section-label {
    padding: 10px 24px 4px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #555;
  }

  /* Cole-Cole params card */
  .cole-card {
    background: #1a1d27;
    border: 1px solid #2a2d3a;
    border-radius: 4px;
    padding: 12px 16px;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 2px;
  }
  .cole-card .param {
    text-align: center;
  }
  .cole-card .param .label {
    font-size: 10px;
    color: #666;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .cole-card .param .value {
    font-size: 20px;
    font-weight: 600;
    color: #7eb8ff;
    font-family: 'SF Mono', Consolas, monospace;
  }

  .tab-group {
    display: flex;
    gap: 0;
    padding: 0 2px;
    margin-top: 2px;
  }
  .tab-btn {
    background: #1a1d27;
    border: 1px solid #2a2d3a;
    color: #666;
    padding: 6px 16px;
    font-size: 11px;
    cursor: pointer;
    border-bottom: 2px solid transparent;
  }
  .tab-btn.active {
    color: #7eb8ff;
    border-bottom-color: #7eb8ff;
  }
  .tab-btn:hover { color: #aaa; }
</style>
</head>
<body>

<div class="header">
  <h1>AD5940 Urine Output Impedance Monitor</h1>
  <div class="controls">
    <label>Window:</label>
    <select id="windowSelect">
      <option value="100">Last 100</option>
      <option value="200">Last 200</option>
      <option value="500" selected>Last 500</option>
      <option value="1000">Last 1000</option>
      <option value="2000">Last 2000</option>
      <option value="0">All</option>
    </select>
    <label>Refresh:</label>
    <select id="refreshSelect">
      <option value="500">0.5s</option>
      <option value="1000" selected>1s</option>
      <option value="2000">2s</option>
      <option value="5000">5s</option>
    </select>
    <button id="pauseBtn" onclick="togglePause()">Pause</button>
  </div>
</div>

<div class="status-bar" id="statusBar">
  <div class="stat"><span class="label">Status:</span> <span class="value" id="statConn">Connecting...</span></div>
  <div class="stat"><span class="label">Sweeps:</span> <span class="value" id="statSweeps">0</span></div>
  <div class="stat"><span class="label">BIS Ratio:</span> <span class="value" id="statBIS">-</span></div>
  <div class="stat"><span class="label">Cole R0:</span> <span class="value" id="statR0">-</span></div>
  <div class="stat"><span class="label">Cole R∞:</span> <span class="value" id="statRinf">-</span></div>
  <div class="stat"><span class="label">dZ/dt (low):</span> <span class="value" id="statDzDt">-</span></div>
</div>

<!-- Row 1: Spectral plots (current sweep) -->
<div class="section-label">Current Sweep Spectrum</div>
<div class="grid three-col">
  <div class="panel">
    <div class="panel-title">Bode Magnitude</div>
    <div class="plot" id="plotBodeMag"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Bode Phase</div>
    <div class="plot" id="plotBodePhase"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Nyquist</div>
    <div class="plot" id="plotNyquist"></div>
  </div>
</div>

<!-- Row 2: Impedance trends -->
<div class="section-label">Impedance Trends</div>
<div class="grid">
  <div class="panel">
    <div class="panel-title">|Z| at Reference Frequencies</div>
    <div class="plot" id="plotZTrend"></div>
  </div>
  <div class="panel">
    <div class="panel-title">BIS Frequency Ratio (Z_low / Z_high)</div>
    <div class="plot" id="plotBIS"></div>
  </div>
</div>

<!-- Row 3: Delta-Z and rate of change -->
<div class="section-label">Change Detection</div>
<div class="grid">
  <div class="panel">
    <div class="panel-title">ΔZ from Baseline</div>
    <div class="plot" id="plotDeltaZ"></div>
  </div>
  <div class="panel">
    <div class="panel-title">dZ/dt Rate of Change</div>
    <div class="plot" id="plotDzDt"></div>
  </div>
</div>

<!-- Row 4: Re/Im decomposition -->
<div class="section-label">Impedance Decomposition</div>
<div class="grid">
  <div class="panel">
    <div class="panel-title">Re(Z) — Resistive Component</div>
    <div class="plot" id="plotReZ"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Im(Z) — Reactive Component</div>
    <div class="plot" id="plotImZ"></div>
  </div>
</div>

<!-- Row 5: Cole-Cole parameters -->
<div class="section-label">Cole-Cole Model Parameters</div>
<div class="cole-card" id="coleCard">
  <div class="param"><div class="label">R₀ (Ω)</div><div class="value" id="coleR0">—</div></div>
  <div class="param"><div class="label">R∞ (Ω)</div><div class="value" id="coleRinf">—</div></div>
  <div class="param"><div class="label">τ (s)</div><div class="value" id="coleTau">—</div></div>
  <div class="param"><div class="label">α</div><div class="value" id="coleAlpha">—</div></div>
</div>
<div class="grid">
  <div class="panel">
    <div class="panel-title">Cole-Cole: R₀ and R∞ Trends</div>
    <div class="plot" id="plotColeR"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Cole-Cole: τ and α Trends</div>
    <div class="plot" id="plotColeTau"></div>
  </div>
</div>

<!-- Row 6: RCAL and diagnostics -->
<div class="section-label">Diagnostics</div>
<div class="grid">
  <div class="panel">
    <div class="panel-title">RCAL Magnitude (Drift Monitor)</div>
    <div class="plot" id="plotRcal"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Averaged |Z| vs Raw (Latest Sweep)</div>
    <div class="plot" id="plotAvg"></div>
  </div>
</div>

<script>
const PLOT_BG = '#1a1d27';
const GRID_COLOR = '#2a2d3a';
const FONT_COLOR = '#888';
const layout_base = {
  paper_bgcolor: PLOT_BG,
  plot_bgcolor: PLOT_BG,
  font: { color: FONT_COLOR, size: 10 },
  margin: { l: 50, r: 20, t: 10, b: 40 },
  xaxis: { gridcolor: GRID_COLOR, zerolinecolor: GRID_COLOR },
  yaxis: { gridcolor: GRID_COLOR, zerolinecolor: GRID_COLOR },
  showlegend: true,
  legend: { x: 0.01, y: 0.99, bgcolor: 'rgba(0,0,0,0)', font: { size: 9 } },
};
const config = { responsive: true, displayModeBar: false };

function mkLayout(extra) {
  return Object.assign({}, JSON.parse(JSON.stringify(layout_base)), extra || {});
}

// Init all plots empty
Plotly.newPlot('plotBodeMag', [], mkLayout({xaxis: {type:'log', gridcolor:GRID_COLOR, title:'Freq (Hz)'}, yaxis: {type:'log', gridcolor:GRID_COLOR, title:'|Z| (Ω)'}}), config);
Plotly.newPlot('plotBodePhase', [], mkLayout({xaxis: {type:'log', gridcolor:GRID_COLOR, title:'Freq (Hz)'}, yaxis: {gridcolor:GRID_COLOR, title:'Phase (°)'}}), config);
Plotly.newPlot('plotNyquist', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Re(Z) (Ω)'}, yaxis: {gridcolor:GRID_COLOR, title:'-Im(Z) (Ω)'}}), config);
Plotly.newPlot('plotZTrend', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'|Z| (Ω)'}}), config);
Plotly.newPlot('plotBIS', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'Z_low / Z_high'}}), config);
Plotly.newPlot('plotDeltaZ', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'ΔZ (Ω)'}}), config);
Plotly.newPlot('plotDzDt', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'dZ/dt (Ω/sweep)'}}), config);
Plotly.newPlot('plotReZ', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'Re(Z) (Ω)'}}), config);
Plotly.newPlot('plotImZ', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'Im(Z) (Ω)'}}), config);
Plotly.newPlot('plotColeR', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'Resistance (Ω)'}}), config);
Plotly.newPlot('plotColeTau', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'Value'}}), config);
Plotly.newPlot('plotRcal', [], mkLayout({xaxis: {gridcolor:GRID_COLOR, title:'Sweep'}, yaxis: {gridcolor:GRID_COLOR, title:'RCAL Mag'}}), config);
Plotly.newPlot('plotAvg', [], mkLayout({xaxis: {type:'log', gridcolor:GRID_COLOR, title:'Freq (Hz)'}, yaxis: {type:'log', gridcolor:GRID_COLOR, title:'|Z| (Ω)'}}), config);

let paused = false;
let timer = null;

function togglePause() {
  paused = !paused;
  document.getElementById('pauseBtn').textContent = paused ? 'Resume' : 'Pause';
  if (!paused) scheduleUpdate();
}

function getWindow() {
  const v = parseInt(document.getElementById('windowSelect').value);
  return v === 0 ? null : v;
}

function getRefresh() {
  return parseInt(document.getElementById('refreshSelect').value);
}

function scheduleUpdate() {
  if (timer) clearTimeout(timer);
  if (paused) return;
  timer = setTimeout(fetchAndUpdate, getRefresh());
}

document.getElementById('refreshSelect').addEventListener('change', scheduleUpdate);
document.getElementById('windowSelect').addEventListener('change', () => { if (!paused) fetchAndUpdate(); });

async function fetchAndUpdate() {
  if (paused) return;
  try {
    const w = getWindow();
    const url = w ? `/api/data?window=${w}` : '/api/data';
    const resp = await fetch(url);
    const d = await resp.json();
    updateUI(d);
  } catch(e) {
    document.getElementById('statConn').textContent = 'Fetch error';
  }
  scheduleUpdate();
}

function updateUI(d) {
  if (!d || d.sweeps === 0) {
    document.getElementById('statConn').textContent = 'Waiting for data...';
    document.getElementById('statSweeps').textContent = '0';
    return;
  }

  const sn = d.sweep_nums;
  const n = sn.length;

  // Status bar
  document.getElementById('statConn').textContent = 'Receiving';
  document.getElementById('statConn').className = 'value good';
  document.getElementById('statSweeps').textContent = d.sweeps;
  if (n > 0) {
    document.getElementById('statBIS').textContent = d.bis_ratio[n-1] ? d.bis_ratio[n-1].toFixed(3) : '-';
    document.getElementById('statR0').textContent = d.cole_R0[n-1] != null ? d.cole_R0[n-1].toFixed(2) : '-';
    document.getElementById('statRinf').textContent = d.cole_Rinf[n-1] != null ? d.cole_Rinf[n-1].toFixed(2) : '-';
    document.getElementById('statDzDt').textContent = d.dz_dt_low[n-1] != null ? d.dz_dt_low[n-1].toFixed(4) : '-';
  }

  // --- Spectral plots (latest sweep) ---
  if (d.latest) {
    const L = d.latest;
    Plotly.react('plotBodeMag', [
      { x: L.freqs, y: L.mags, type:'scatter', mode:'lines+markers', name:'Raw', marker:{size:4}, line:{color:'#7eb8ff'} },
      ...(L.avg_mags ? [{ x: L.freqs, y: L.avg_mags, type:'scatter', mode:'lines', name:'Avg', line:{color:'#4ade80', dash:'dot'} }] : []),
    ], mkLayout({xaxis:{type:'log',gridcolor:GRID_COLOR,title:'Freq (Hz)'},yaxis:{type:'log',gridcolor:GRID_COLOR,title:'|Z| (Ω)'}}), config);

    Plotly.react('plotBodePhase', [
      { x: L.freqs, y: L.phases, type:'scatter', mode:'lines+markers', name:'Raw', marker:{size:4}, line:{color:'#fb923c'} },
      ...(L.avg_phases ? [{ x: L.freqs, y: L.avg_phases, type:'scatter', mode:'lines', name:'Avg', line:{color:'#4ade80', dash:'dot'} }] : []),
    ], mkLayout({xaxis:{type:'log',gridcolor:GRID_COLOR,title:'Freq (Hz)'},yaxis:{gridcolor:GRID_COLOR,title:'Phase (°)'}}), config);

    const neg_imag = L.imag_z.map(v => -v);
    Plotly.react('plotNyquist', [
      { x: L.real_z, y: neg_imag, type:'scatter', mode:'lines+markers', name:'Z', marker:{size:4}, line:{color:'#4ade80'} },
    ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Re(Z) (Ω)'},yaxis:{gridcolor:GRID_COLOR,title:'-Im(Z) (Ω)'}}), config);

    // Averaged vs raw
    Plotly.react('plotAvg', [
      { x: L.freqs, y: L.mags, type:'scatter', mode:'lines+markers', name:'Raw', marker:{size:4}, line:{color:'#7eb8ff'} },
      ...(L.avg_mags ? [{ x: L.freqs, y: L.avg_mags, type:'scatter', mode:'lines+markers', name:`Avg (${5} sweeps)`, marker:{size:4}, line:{color:'#4ade80', width:2} }] : []),
    ], mkLayout({xaxis:{type:'log',gridcolor:GRID_COLOR,title:'Freq (Hz)'},yaxis:{type:'log',gridcolor:GRID_COLOR,title:'|Z| (Ω)'}}), config);

    // Cole-Cole card
    if (L.cole) {
      document.getElementById('coleR0').textContent = L.cole.R0.toFixed(2);
      document.getElementById('coleRinf').textContent = L.cole.Rinf.toFixed(2);
      document.getElementById('coleTau').textContent = L.cole.tau.toExponential(2);
      document.getElementById('coleAlpha').textContent = L.cole.alpha.toFixed(3);
    }
  }

  // --- Trend plots ---
  const fLow = (d.ref_freq_low/1000).toFixed(0) + 'k';
  const fHigh = (d.ref_freq_high/1000).toFixed(0) + 'k';

  Plotly.react('plotZTrend', [
    { x: sn, y: d.z_ref_low, type:'scatter', mode:'lines', name:`|Z| @ ${fLow}Hz`, line:{color:'#7eb8ff'} },
    { x: sn, y: d.z_ref_high, type:'scatter', mode:'lines', name:`|Z| @ ${fHigh}Hz`, line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'|Z| (Ω)'}}), config);

  Plotly.react('plotBIS', [
    { x: sn, y: d.bis_ratio, type:'scatter', mode:'lines', name:'Z_low/Z_high', line:{color:'#c084fc'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'Z_low / Z_high'}}), config);

  Plotly.react('plotDeltaZ', [
    { x: sn, y: d.delta_z_low, type:'scatter', mode:'lines', name:`ΔZ @ ${fLow}Hz`, line:{color:'#7eb8ff'} },
    { x: sn, y: d.delta_z_high, type:'scatter', mode:'lines', name:`ΔZ @ ${fHigh}Hz`, line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'ΔZ (Ω)'}}), config);

  Plotly.react('plotDzDt', [
    { x: sn, y: d.dz_dt_low, type:'scatter', mode:'lines', name:`dZ/dt @ ${fLow}Hz`, line:{color:'#7eb8ff'} },
    { x: sn, y: d.dz_dt_high, type:'scatter', mode:'lines', name:`dZ/dt @ ${fHigh}Hz`, line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'dZ/dt (Ω/sweep)'}}), config);

  Plotly.react('plotReZ', [
    { x: sn, y: d.real_low, type:'scatter', mode:'lines', name:`Re(Z) @ ${fLow}Hz`, line:{color:'#7eb8ff'} },
    { x: sn, y: d.real_high, type:'scatter', mode:'lines', name:`Re(Z) @ ${fHigh}Hz`, line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'Re(Z) (Ω)'}}), config);

  Plotly.react('plotImZ', [
    { x: sn, y: d.imag_low, type:'scatter', mode:'lines', name:`Im(Z) @ ${fLow}Hz`, line:{color:'#7eb8ff'} },
    { x: sn, y: d.imag_high, type:'scatter', mode:'lines', name:`Im(Z) @ ${fHigh}Hz`, line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'Im(Z) (Ω)'}}), config);

  Plotly.react('plotColeR', [
    { x: sn, y: d.cole_R0, type:'scatter', mode:'lines', name:'R₀', line:{color:'#7eb8ff'} },
    { x: sn, y: d.cole_Rinf, type:'scatter', mode:'lines', name:'R∞', line:{color:'#fb923c'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'Resistance (Ω)'}}), config);

  Plotly.react('plotColeTau', [
    { x: sn, y: d.cole_tau, type:'scatter', mode:'lines', name:'τ', line:{color:'#c084fc'}, yaxis:'y' },
    { x: sn, y: d.cole_alpha, type:'scatter', mode:'lines', name:'α', line:{color:'#4ade80'}, yaxis:'y2' },
  ], mkLayout({
    xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},
    yaxis:{gridcolor:GRID_COLOR,title:'τ (s)', side:'left'},
    yaxis2:{gridcolor:GRID_COLOR,title:'α', side:'right', overlaying:'y'},
  }), config);

  Plotly.react('plotRcal', [
    { x: sn, y: d.rcal_mag, type:'scatter', mode:'lines', name:'RCAL Mag', line:{color:'#f87171'} },
  ], mkLayout({xaxis:{gridcolor:GRID_COLOR,title:'Sweep'},yaxis:{gridcolor:GRID_COLOR,title:'RCAL Magnitude'}}), config);
}

// Start polling
fetchAndUpdate();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/data")
def api_data():
    from flask import request
    window = request.args.get("window", None, type=int)
    if window == 0:
        window = None
    data = engine.get_snapshot(window=window)
    return jsonify(data)


@app.route("/api/status")
def api_status():
    return jsonify({
        "status": reader.status if reader else "Not started",
        "points_received": reader.points_received if reader else 0,
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Web UI viewer for AD5940 Urine Output BIS data.",
    )
    parser.add_argument("port", nargs="?", default="COM5",
                        help="Serial port (default: COM5)")
    parser.add_argument("--baud", type=int, default=230400)
    parser.add_argument("--ref-freq-low", type=float, default=10000.0,
                        help="Low reference frequency (Hz)")
    parser.add_argument("--ref-freq-high", type=float, default=100000.0,
                        help="High reference frequency (Hz)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="CSV output file path")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=5000,
                        help="Web server port (default: 5000)")
    parser.add_argument("--replay", type=str, default=None,
                        help="Replay an existing CSV file instead of reading serial. "
                             "Example: --replay urine_output_20260309_200126.csv")
    parser.add_argument("--replay-speed", type=float, default=0,
                        help="Replay speed in sweeps/sec (0 = load all at once)")
    return parser


def main():
    global engine, reader

    parser = build_parser()
    args = parser.parse_args()

    engine = AnalyticsEngine(
        ref_freq_low=args.ref_freq_low,
        ref_freq_high=args.ref_freq_high,
    )

    if args.replay:
        # Replay mode — load existing CSV
        print(f"AD5940 Urine Output Web Viewer (REPLAY MODE)")
        print(f"  CSV File  : {args.replay}")
        print(f"  Speed     : {'instant' if args.replay_speed == 0 else f'{args.replay_speed} sweeps/sec'}")
        print(f"  Web UI    : http://localhost:{args.web_port}")
        print()

        reader = CsvReplayReader(
            csv_path=args.replay,
            engine=engine,
            speed=args.replay_speed,
        )
        reader.start()
    else:
        # Live serial mode
        if args.no_csv:
            csv_path = None
        elif args.output:
            csv_path = args.output
        else:
            csv_path = f"urine_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        print(f"AD5940 Urine Output Web Viewer")
        print(f"  Serial    : {args.port} @ {args.baud}")
        print(f"  Ref Freq  : {args.ref_freq_low/1000:.0f} kHz (low), {args.ref_freq_high/1000:.0f} kHz (high)")
        print(f"  CSV File  : {csv_path or 'disabled'}")
        print(f"  Web UI    : http://localhost:{args.web_port}")
        print()

        reader = SerialReader(
            port=args.port,
            baud=args.baud,
            engine=engine,
            csv_path=csv_path,
        )
        reader.start()

    app.run(host=args.host, port=args.web_port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
