#!/usr/bin/env python3
"""
Thorough analysis of AD5940 Urine Output BIS data.
Handles session restarts (duplicate sweep numbers) and artifacts.
"""

import csv
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_csv(filepath):
    """Load a BIS CSV, skipping DBG lines. Handles session restarts by
    making sweep numbers globally unique."""
    rows = []
    prev_sweep = -1
    offset = 0
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for line in reader:
            if len(line) < 5:
                continue
            if 'DBG' in ','.join(line):
                continue
            try:
                sweep = int(line[1])
                # Detect session restart: sweep number decreased significantly
                if sweep < prev_sweep - 5:
                    offset = prev_sweep + 1
                global_sweep = sweep + offset
                prev_sweep = global_sweep
                rows.append({
                    'elapsed_s': float(line[0]),
                    'sweep': global_sweep,
                    'freq_hz': float(line[2]),
                    'mag_ohm': float(line[3]),
                    'phase_deg': float(line[4]),
                    'real_ohm': float(line[5]),
                    'imag_ohm': float(line[6]),
                })
            except (ValueError, IndexError):
                continue
    return rows


def group_by_sweep(rows):
    """Group rows into {sweep_num: sorted array of points}."""
    sweeps = {}
    for r in rows:
        s = r['sweep']
        if s not in sweeps:
            sweeps[s] = []
        sweeps[s].append(r)
    for s in sweeps:
        sweeps[s].sort(key=lambda x: x['freq_hz'])
    return sweeps


def sweep_to_arrays(points):
    """Convert list of dicts to numpy arrays."""
    freq = np.array([p['freq_hz'] for p in points])
    mag = np.array([p['mag_ohm'] for p in points])
    phase = np.array([p['phase_deg'] for p in points])
    real_z = mag * np.cos(np.deg2rad(phase))
    imag_z = mag * np.sin(np.deg2rad(phase))
    return freq, mag, phase, real_z, imag_z


# ---------------------------------------------------------------------------
# Cole model fitting
# ---------------------------------------------------------------------------

def cole_impedance(freq, R0, Rinf, tau, alpha):
    """Cole model: Z(f) = Rinf + (R0 - Rinf) / (1 + (j*2*pi*f*tau)^alpha)"""
    omega = 2.0 * np.pi * freq
    jwtau_alpha = (1j * omega * tau) ** alpha
    Z = Rinf + (R0 - Rinf) / (1.0 + jwtau_alpha)
    return Z


def cole_residuals(params, freq, z_measured):
    """Residuals for least_squares fitting."""
    R0, Rinf, tau, alpha = params
    z_model = cole_impedance(freq, R0, Rinf, tau, alpha)
    res_real = np.real(z_model) - np.real(z_measured)
    res_imag = np.imag(z_model) - np.imag(z_measured)
    return np.concatenate([res_real, res_imag])


def fit_cole(freq, real_z, imag_z):
    """Fit Cole model with multiple initial guesses. Returns (R0, Rinf, tau, alpha, residual)."""
    z_meas = real_z + 1j * imag_z

    R0_guess = real_z[0]  # Low-freq real part ~ R0
    Rinf_guess = real_z[-1]  # High-freq real part ~ Rinf
    if Rinf_guess >= R0_guess:
        # Swap if high-freq is larger
        R0_guess, Rinf_guess = max(real_z) * 1.1, min(real_z) * 0.9
    if R0_guess <= 0:
        R0_guess = 1.0
    if Rinf_guess <= 0:
        Rinf_guess = 0.1

    # Multiple initial guesses for alpha and tau
    best_result = None
    best_cost = np.inf

    for alpha_init in [0.5, 0.65, 0.8, 0.95]:
        for tau_mult in [0.5, 1.0, 2.0]:
            tau_guess = tau_mult / (2 * np.pi * np.sqrt(freq[0] * freq[-1]))
            x0 = [R0_guess, Rinf_guess, tau_guess, alpha_init]

            lb = [Rinf_guess * 0.5, 0.1, 1e-8, 0.3]
            ub = [R0_guess * 3.0, R0_guess * 1.5, 1e-1, 1.0]

            # Ensure x0 is within bounds
            for k in range(4):
                x0[k] = max(lb[k] * 1.001, min(ub[k] * 0.999, x0[k]))

            try:
                result = least_squares(cole_residuals, x0, args=(freq, z_meas),
                                       bounds=(lb, ub), method='trf',
                                       max_nfev=5000, ftol=1e-12, xtol=1e-12)
                if result.cost < best_cost:
                    best_cost = result.cost
                    best_result = result
            except Exception:
                continue

    if best_result is not None and best_cost < 1e8:
        p = best_result.x
        return p[0], p[1], p[2], p[3], best_cost
    return np.nan, np.nan, np.nan, np.nan, np.inf


# ---------------------------------------------------------------------------
# Artifact detection
# ---------------------------------------------------------------------------

def detect_artifacts(sweeps, expected_points=20, mag_range=(0.5, 5000)):
    """Detect corrupted sweeps. Returns set of good sweep numbers."""
    good = set()
    for s, points in sweeps.items():
        if len(points) < expected_points - 2:
            continue
        freq, mag, phase, real_z, imag_z = sweep_to_arrays(points)
        if np.any(mag < mag_range[0]) or np.any(mag > mag_range[1]):
            continue
        if np.any(np.abs(phase) > 90):
            continue
        # Check for monotonicity breaks > 3x in magnitude
        mag_ratio = mag[1:] / np.maximum(mag[:-1], 0.01)
        if np.any(mag_ratio > 3) or np.any(mag_ratio < 0.33):
            continue
        good.add(s)
    return good


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_file(filepath, label, water_sweep=None):
    """Full analysis of one CSV file."""
    print(f"\n{'='*70}")
    print(f"Analyzing: {label} ({os.path.basename(filepath)})")
    print(f"{'='*70}")

    rows = load_csv(filepath)
    sweeps = group_by_sweep(rows)
    all_sweep_nums = sorted(sweeps.keys())
    print(f"  Total data points: {len(rows)}")
    print(f"  Sweep range: {all_sweep_nums[0]} - {all_sweep_nums[-1]}")
    print(f"  Total sweeps: {len(all_sweep_nums)}")

    good_sweeps = detect_artifacts(sweeps)
    bad_sweeps = set(all_sweep_nums) - good_sweeps
    good_sorted = sorted(good_sweeps)
    print(f"  Good sweeps: {len(good_sorted)}")
    print(f"  Artifact sweeps: {len(bad_sweeps)}")

    if bad_sweeps:
        bad_sorted = sorted(bad_sweeps)
        # Find corruption onset
        if good_sorted:
            last_good = max(good_sorted)
            first_bad_after = [b for b in bad_sorted if b > last_good - 50]
            if first_bad_after:
                print(f"  Corruption onset: ~sweep {first_bad_after[0]}")

    # Fit Cole model
    fit_results = []
    for s in good_sorted:
        freq, mag, phase, real_z, imag_z = sweep_to_arrays(sweeps[s])
        R0, Rinf, tau, alpha, cost = fit_cole(freq, real_z, imag_z)
        elapsed = sweeps[s][0]['elapsed_s']

        # Find specific frequency magnitudes
        def mag_at(target):
            idx = np.argmin(np.abs(freq - target))
            return mag[idx] if abs(freq[idx] - target) / target < 0.2 else np.nan

        def phase_at(target):
            idx = np.argmin(np.abs(freq - target))
            return phase[idx] if abs(freq[idx] - target) / target < 0.2 else np.nan

        fit_results.append({
            'sweep': s,
            'elapsed_s': elapsed,
            'R0': R0,
            'Rinf': Rinf,
            'tau': tau,
            'alpha': alpha,
            'cost': cost,
            'success': not np.isnan(R0),
            'mag_at_10k': mag_at(10000),
            'mag_at_50k': mag_at(50000),
            'mag_at_100k': mag_at(100000),
            'phase_at_10k': phase_at(10000),
            'phase_at_50k': phase_at(50000),
        })

    successful_fits = [f for f in fit_results if f['success']]
    print(f"  Successful Cole fits: {len(successful_fits)} / {len(fit_results)}")

    if successful_fits:
        R0s = np.array([f['R0'] for f in successful_fits])
        Rinfs = np.array([f['Rinf'] for f in successful_fits])
        alphas = np.array([f['alpha'] for f in successful_fits])
        taus = np.array([f['tau'] for f in successful_fits])
        print(f"  R0:    mean={np.nanmean(R0s):.2f}, std={np.nanstd(R0s):.2f}, "
              f"range=[{np.nanmin(R0s):.2f}, {np.nanmax(R0s):.2f}]")
        print(f"  Rinf:  mean={np.nanmean(Rinfs):.2f}, std={np.nanstd(Rinfs):.2f}, "
              f"range=[{np.nanmin(Rinfs):.2f}, {np.nanmax(Rinfs):.2f}]")
        print(f"  Alpha: mean={np.nanmean(alphas):.3f}, std={np.nanstd(alphas):.3f}, "
              f"range=[{np.nanmin(alphas):.3f}, {np.nanmax(alphas):.3f}]")
        print(f"  Tau:   mean={np.nanmean(taus)*1e6:.2f} us, std={np.nanstd(taus)*1e6:.2f} us")
        print(f"  R0-Rinf: mean={np.nanmean(R0s-Rinfs):.2f}, std={np.nanstd(R0s-Rinfs):.2f}")

    return sweeps, good_sorted, fit_results


def plot_cole_cole(sweeps, good_sorted, fit_results, title,
                   water_sweep=None, n_display=8, savepath=None):
    """Cole-Cole (Nyquist) plot with fitted curves."""
    if len(good_sorted) < 2:
        return

    indices = np.linspace(0, len(good_sorted) - 1, min(n_display, len(good_sorted)), dtype=int)
    selected = [good_sorted[i] for i in indices]

    if water_sweep is not None:
        # Add sweeps just before and after water
        extras = []
        for delta in [-10, -1, 0, 1, 10, 50]:
            candidate = water_sweep + delta
            if candidate in good_sorted:
                extras.append(candidate)
        selected = sorted(set(selected) | set(extras[:3]))

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.viridis(np.linspace(0, 1, len(selected)))

    for idx, s in enumerate(selected):
        freq, mag, phase, real_z, imag_z = sweep_to_arrays(sweeps[s])
        lbl = f"Sweep {s}"
        if water_sweep is not None and abs(s - water_sweep) <= 1:
            lbl += " *WATER*"
        ax.plot(real_z, -imag_z, 'o-', color=cmap[idx], markersize=4,
                linewidth=1.2, label=lbl, alpha=0.8, zorder=2)

        # Fitted curve
        fit = next((f for f in fit_results if f['sweep'] == s and f['success']), None)
        if fit:
            f_fine = np.logspace(np.log10(freq.min()), np.log10(freq.max()), 200)
            z_fit = cole_impedance(f_fine, fit['R0'], fit['Rinf'], fit['tau'], fit['alpha'])
            ax.plot(np.real(z_fit), -np.imag(z_fit), '--', color=cmap[idx],
                    linewidth=1.0, alpha=0.4, zorder=1)
            # Mark R0 and Rinf
            ax.plot(fit['R0'], 0, 'x', color=cmap[idx], markersize=8, zorder=3)
            ax.plot(fit['Rinf'], 0, '+', color=cmap[idx], markersize=8, zorder=3)

    ax.axhline(y=0, color='k', linewidth=0.5, alpha=0.3)
    ax.set_xlabel('Real(Z) (Ohm)', fontsize=12)
    ax.set_ylabel('-Imag(Z) (Ohm)', fontsize=12)
    ax.set_title(f'Cole-Cole Plot -- {title}\n(dashed=fitted, x=R0, +=Rinf)', fontsize=13)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='datalim')
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig


def plot_bode(sweeps, good_sorted, title, n_display=8, savepath=None):
    """Bode magnitude and phase."""
    if len(good_sorted) < 2:
        return

    indices = np.linspace(0, len(good_sorted) - 1, min(n_display, len(good_sorted)), dtype=int)
    selected = [good_sorted[i] for i in indices]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    cmap = plt.cm.viridis(np.linspace(0, 1, len(selected)))

    for idx, s in enumerate(selected):
        freq, mag, phase, real_z, imag_z = sweep_to_arrays(sweeps[s])
        ax1.semilogx(freq, mag, 'o-', color=cmap[idx], markersize=3,
                     linewidth=1.0, label=f"Sweep {s}", alpha=0.8)
        ax2.semilogx(freq, phase, 'o-', color=cmap[idx], markersize=3,
                     linewidth=1.0, alpha=0.8)

    ax1.set_ylabel('|Z| (Ohm)', fontsize=12)
    ax1.set_title(f'Bode Plot -- {title}', fontsize=14)
    ax1.legend(fontsize=7, loc='best', ncol=2)
    ax1.grid(True, alpha=0.3, which='both')
    ax2.set_xlabel('Frequency (Hz)', fontsize=12)
    ax2.set_ylabel('Phase (deg)', fontsize=12)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.axhline(y=0, color='k', linewidth=0.5)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig


def plot_trends(fit_results, title, water_sweep=None, savepath=None):
    """Time-series of fitted parameters."""
    successful = [f for f in fit_results if f['success']]
    if len(successful) < 5:
        print(f"  Skipping trend plot: only {len(successful)} successful fits")
        return

    s_arr = np.array([f['sweep'] for f in successful])
    t_arr = np.array([f['elapsed_s'] for f in successful]) / 60.0
    R0 = np.array([f['R0'] for f in successful])
    Rinf = np.array([f['Rinf'] for f in successful])
    alpha = np.array([f['alpha'] for f in successful])
    tau = np.array([f['tau'] for f in successful]) * 1e6  # to microseconds
    delta = R0 - Rinf
    mag10 = np.array([f['mag_at_10k'] for f in successful])
    mag50 = np.array([f['mag_at_50k'] for f in successful])
    ph10 = np.array([f['phase_at_10k'] for f in successful])

    # Water intake time
    w_t = None
    if water_sweep is not None:
        wf = [f for f in successful if f['sweep'] == water_sweep]
        if wf:
            w_t = wf[0]['elapsed_s'] / 60.0

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    def add_water_line(ax):
        if w_t is not None:
            ax.axvline(x=w_t, color='cyan', linewidth=2, linestyle='--',
                       alpha=0.7, label='Water intake')

    axes[0, 0].plot(t_arr, R0, 'b.', markersize=1.5, alpha=0.6)
    axes[0, 0].plot(t_arr, Rinf, 'r.', markersize=1.5, alpha=0.6)
    axes[0, 0].set_ylabel('Ohm')
    axes[0, 0].set_title('R0 (blue) and Rinf (red)')
    add_water_line(axes[0, 0])
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_arr, delta, 'g.', markersize=1.5, alpha=0.6)
    axes[0, 1].set_ylabel('Ohm')
    axes[0, 1].set_title('R0 - Rinf (dispersion)')
    add_water_line(axes[0, 1])
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t_arr, alpha, 'm.', markersize=1.5, alpha=0.6)
    axes[1, 0].set_ylabel('Alpha')
    axes[1, 0].set_title('Cole Alpha')
    axes[1, 0].set_ylim([0.2, 1.05])
    add_water_line(axes[1, 0])
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_arr, tau, 'k.', markersize=1.5, alpha=0.6)
    axes[1, 1].set_ylabel('Tau (us)')
    axes[1, 1].set_title('Cole Tau')
    add_water_line(axes[1, 1])
    axes[1, 1].grid(True, alpha=0.3)

    axes[2, 0].plot(t_arr, mag10, 'b.', markersize=1.5, alpha=0.6, label='10 kHz')
    axes[2, 0].plot(t_arr, mag50, 'r.', markersize=1.5, alpha=0.6, label='50 kHz')
    axes[2, 0].set_xlabel('Time (min)')
    axes[2, 0].set_ylabel('|Z| (Ohm)')
    axes[2, 0].set_title('|Z| at reference freqs')
    axes[2, 0].legend(fontsize=8)
    add_water_line(axes[2, 0])
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].plot(t_arr, ph10, 'b.', markersize=1.5, alpha=0.6)
    axes[2, 1].set_xlabel('Time (min)')
    axes[2, 1].set_ylabel('Phase (deg)')
    axes[2, 1].set_title('Phase at 10 kHz')
    add_water_line(axes[2, 1])
    axes[2, 1].grid(True, alpha=0.3)

    fig.suptitle(f'Parameter Trends -- {title}', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig


def plot_waterfall(sweeps, good_sorted, title, water_sweep=None, step=50, savepath=None):
    """Waterfall of Cole-Cole plots over time."""
    if len(good_sorted) < 20:
        return

    selected = good_sorted[::step]
    if len(selected) > 40:
        idx = np.linspace(0, len(selected) - 1, 40, dtype=int)
        selected = [selected[i] for i in idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    n = len(selected)
    cmap = plt.cm.coolwarm(np.linspace(0, 1, n))

    for idx, s in enumerate(selected):
        freq, mag, phase, real_z, imag_z = sweep_to_arrays(sweeps[s])
        offset = idx * 0.5
        lw = 2.5 if (water_sweep and abs(s - water_sweep) < step) else 0.8
        ax.plot(real_z, -imag_z + offset, '-', color=cmap[idx], linewidth=lw, alpha=0.7)

    ax.set_xlabel('Real(Z) (Ohm)', fontsize=12)
    ax.set_ylabel('-Imag(Z) + offset (Ohm)', fontsize=12)
    ax.set_title(f'Cole-Cole Waterfall -- {title}\n(blue=early, red=late)', fontsize=12)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig


def plot_comparison(all_results, labels, savepath=None):
    """Compare all sessions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = ['tab:blue', 'tab:orange', 'tab:green']

    for i, (results, label) in enumerate(zip(all_results, labels)):
        s = [f for f in results if f['success']]
        if len(s) < 5:
            continue
        t = np.array([f['elapsed_s'] for f in s]) / 60.0
        R0 = np.array([f['R0'] for f in s])
        Rinf = np.array([f['Rinf'] for f in s])

        axes[0, 0].plot(t, R0, '.', color=colors[i], markersize=1, alpha=0.5, label=label)
        axes[0, 1].plot(t, Rinf, '.', color=colors[i], markersize=1, alpha=0.5, label=label)
        axes[1, 0].plot(t, R0 - Rinf, '.', color=colors[i], markersize=1, alpha=0.5, label=label)
        axes[1, 1].plot(t, np.array([f['alpha'] for f in s]), '.', color=colors[i],
                        markersize=1, alpha=0.5, label=label)

    titles = ['R0', 'Rinf', 'R0 - Rinf', 'Alpha']
    ylabels = ['Ohm', 'Ohm', 'Ohm', 'Alpha']
    for ax, t, yl in zip(axes.flat, titles, ylabels):
        ax.set_title(t)
        ax.set_ylabel(yl)
        ax.set_xlabel('Time (min)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Cross-Session Comparison', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    base = Path(__file__).parent
    outdir = base / 'analysis_output'
    outdir.mkdir(exist_ok=True)

    files = [
        (base / 'urine_output_20260306_184219.csv', 'Session 1 (short)', None),
        (base / 'urine_output_20260306_184251.csv', 'Session 2 (water@590)', 590),
        (base / 'urine_output_20260306_185645.csv', 'Session 3', None),
    ]

    all_sweeps = []
    all_good = []
    all_results = []
    all_labels = []

    for filepath, label, water_sweep in files:
        if not filepath.exists():
            print(f"WARNING: {filepath} not found")
            continue

        sweeps, good_sorted, fit_results = analyze_file(filepath, label, water_sweep)
        all_sweeps.append(sweeps)
        all_good.append(good_sorted)
        all_results.append(fit_results)
        all_labels.append(label)

        tag = filepath.stem.split('_')[-1]

        plot_cole_cole(sweeps, good_sorted, fit_results, label,
                       water_sweep=water_sweep, n_display=8,
                       savepath=outdir / f'cole_cole_{tag}.png')

        plot_bode(sweeps, good_sorted, label, n_display=8,
                  savepath=outdir / f'bode_{tag}.png')

        plot_trends(fit_results, label, water_sweep=water_sweep,
                    savepath=outdir / f'trends_{tag}.png')

        if len(good_sorted) > 50:
            step = max(1, len(good_sorted) // 25)
            plot_waterfall(sweeps, good_sorted, label,
                           water_sweep=water_sweep, step=step,
                           savepath=outdir / f'waterfall_{tag}.png')

    if len(all_results) > 1:
        plot_comparison(all_results, all_labels,
                        savepath=outdir / 'comparison.png')

    # Detailed water intake analysis for Session 2
    if len(all_results) >= 2:
        results2 = all_results[1]
        successful = [f for f in results2 if f['success']]
        if successful:
            print(f"\n{'='*70}")
            print("DETAILED: Session 2 water intake analysis")
            print(f"{'='*70}")

            segments = [
                ('Baseline (100-200)', 100, 200),
                ('Pre-water (500-580)', 500, 580),
                ('Post-water (600-700)', 600, 700),
                ('Late (800-875)', 800, 875),
            ]
            seg_data = {}
            for name, lo, hi in segments:
                seg = [f for f in successful if lo <= f['sweep'] <= hi]
                if len(seg) < 3:
                    print(f"\n  {name}: insufficient data ({len(seg)} sweeps)")
                    continue
                R0s = np.array([f['R0'] for f in seg])
                Rinfs = np.array([f['Rinf'] for f in seg])
                deltas = R0s - Rinfs
                alphas = np.array([f['alpha'] for f in seg])
                m10 = np.array([f['mag_at_10k'] for f in seg])
                m50 = np.array([f['mag_at_50k'] for f in seg])
                seg_data[name] = {'R0': R0s, 'Rinf': Rinfs, 'delta': deltas}
                print(f"\n  {name} (n={len(seg)}):")
                print(f"    R0:        {np.mean(R0s):.3f} +/- {np.std(R0s):.3f} Ohm")
                print(f"    Rinf:      {np.mean(Rinfs):.3f} +/- {np.std(Rinfs):.3f} Ohm")
                print(f"    R0-Rinf:   {np.mean(deltas):.3f} +/- {np.std(deltas):.3f} Ohm")
                print(f"    Alpha:     {np.mean(alphas):.4f} +/- {np.std(alphas):.4f}")
                print(f"    |Z|@10kHz: {np.mean(m10):.3f} +/- {np.std(m10):.3f} Ohm")
                print(f"    |Z|@50kHz: {np.mean(m50):.3f} +/- {np.std(m50):.3f} Ohm")

            # Changes
            if 'Pre-water (500-580)' in seg_data and 'Post-water (600-700)' in seg_data:
                pre = seg_data['Pre-water (500-580)']
                post = seg_data['Post-water (600-700)']
                print(f"\n  Changes (post-water vs pre-water):")
                for key in ['R0', 'Rinf', 'delta']:
                    change = np.mean(post[key]) - np.mean(pre[key])
                    pct = change / np.mean(pre[key]) * 100
                    print(f"    {key:8s}: {change:+.3f} Ohm ({pct:+.2f}%)")

    # Artifact summary
    print(f"\n{'='*70}")
    print("ARTIFACT SUMMARY")
    print(f"{'='*70}")
    for label, sweeps, good in zip(all_labels, all_sweeps, all_good):
        all_s = sorted(sweeps.keys())
        bad = sorted(set(all_s) - set(good))
        n_total = len(all_s)
        n_good = len(good)
        pct = n_good / n_total * 100 if n_total > 0 else 0
        print(f"\n  {label}:")
        print(f"    {n_good}/{n_total} sweeps good ({pct:.1f}%)")
        if bad and good:
            last_good = max(good)
            print(f"    Last good sweep: {last_good}")
            if bad:
                consecutive_bad_start = None
                for b in sorted(bad):
                    if b > last_good:
                        consecutive_bad_start = b
                        break
                if consecutive_bad_start is not None:
                    print(f"    Corruption onset: sweep {consecutive_bad_start}")

    print(f"\nPlots saved to: {outdir}")
    plt.show()


if __name__ == '__main__':
    main()
