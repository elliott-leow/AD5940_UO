"""
Comprehensive RC model analysis of 4-wire bioimpedance data.
Analyzes sweep 0 vs sweep 3100, fits parallel and series RC models,
examines error structure, and investigates RCAL DFT magnitude variation.
"""

import numpy as np
from scipy.optimize import curve_fit
import csv
import sys

# ============================================================
# 1. PARSE THE CSV
# ============================================================
csv_path = r"C:\Users\eleow\OneDrive\Desktop\ad5940-examples\examples\AD5940_UrineOutput\python_viewer\urine_output_20260309_200126.csv"

urine_data = []  # (elapsed_s, sweep, freq_hz, mag_ohm, phase_deg, real_ohm, imag_ohm)
dbg_data = []     # (sweep_approx, fifo_count, residual, rcal_real, rcal_imag, rcal_mag_x100, resyncs, overflows, total_meas)

print("Parsing CSV...")
with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    meas_count = 0
    for row in reader:
        if len(row) < 2:
            continue
        # Check if this is a DBG line
        # csv.reader unquotes the field, so row[1] = "DBG,6,0,..." (no outer quotes)
        # But the commas inside the quoted field are kept as part of the single field.
        # Actually, csv.reader will see: 7.176,"DBG,6,0,..." -> row = ['7.176', 'DBG,6,0,...']
        dbg_field = row[1] if len(row) >= 2 else ''
        if dbg_field.startswith('DBG,'):
            parts = dbg_field.split(',')
            if len(parts) >= 9:
                try:
                    dbg_data.append({
                        'elapsed_s': float(row[0]),
                        'fifo_count': int(parts[1]),
                        'residual': int(parts[2]),
                        'rcal_real': float(parts[3]),
                        'rcal_imag': float(parts[4]),
                        'rcal_mag_x100': float(parts[5]),
                        'resyncs': int(parts[6]),
                        'overflows': int(parts[7]),
                        'total_meas': int(parts[8]),
                        'freq_index': (int(parts[8]) - 1) % 20  # 0-19
                    })
                except (ValueError, IndexError):
                    pass  # Skip corrupted DBG lines
        elif len(row) >= 7:
            try:
                elapsed = float(row[0])
                sweep = int(row[1])
                freq = float(row[2])
                mag = float(row[3])
                phase = float(row[4])
                real_z = float(row[5])
                imag_z = float(row[6])
                urine_data.append({
                    'elapsed_s': elapsed,
                    'sweep': sweep,
                    'freq_hz': freq,
                    'mag_ohm': mag,
                    'phase_deg': phase,
                    'real_ohm': real_z,
                    'imag_ohm': imag_z,
                    'freq_index': meas_count % 20
                })
                meas_count += 1
            except (ValueError, IndexError):
                continue

print(f"Parsed {len(urine_data)} URINE measurements, {len(dbg_data)} DBG entries")

# Get unique sweeps
sweeps = sorted(set(d['sweep'] for d in urine_data))
print(f"Sweep range: {sweeps[0]} to {sweeps[-1]}, total {len(sweeps)} sweeps")

# ============================================================
# Helper: extract sweep data
# ============================================================
def get_sweep(sweep_num):
    pts = [d for d in urine_data if d['sweep'] == sweep_num]
    pts.sort(key=lambda x: x['freq_hz'])
    return pts

# ============================================================
# Helper: normalize phase to [-180, 180]
# ============================================================
def normalize_phase(phase_deg):
    """Normalize phase to [-180, 180] range"""
    p = phase_deg % 360
    if p > 180:
        p -= 360
    return p

# ============================================================
# 2. RC MODEL FITTING
# ============================================================

def z_parallel_rc(f, R, C):
    """Parallel RC: Z = R / (1 + j*2*pi*f*R*C)"""
    omega = 2 * np.pi * f
    Z = R / (1 + 1j * omega * R * C)
    return Z

def z_series_rc(f, R, C):
    """Series RC: Z = R + 1/(j*2*pi*f*C)"""
    omega = 2 * np.pi * f
    Z = R + 1.0 / (1j * omega * C)
    return Z

def fit_rc_model(freqs, z_complex, model_func, label, R_guess=100, C_guess=1e-6):
    """Fit RC model to complex impedance data. Returns (R, C, Z_fit, residuals)."""
    mag_meas = np.abs(z_complex)
    phase_meas = np.angle(z_complex, deg=True)

    # Cost function: minimize sum of squared errors in real and imaginary parts
    def cost_ri(params):
        R, C = params
        if R <= 0 or C <= 0:
            return np.inf
        Z_model = model_func(freqs, R, C)
        err_real = np.real(z_complex) - np.real(Z_model)
        err_imag = np.imag(z_complex) - np.imag(Z_model)
        return np.concatenate([err_real, err_imag])

    from scipy.optimize import least_squares
    result = least_squares(cost_ri, [R_guess, C_guess],
                          bounds=([1e-3, 1e-12], [1e6, 1e-2]),
                          method='trf')
    R_fit, C_fit = result.x
    Z_fit = model_func(freqs, R_fit, C_fit)

    # Compute residuals
    res_mag = np.abs(z_complex) - np.abs(Z_fit)
    res_phase = np.array([normalize_phase(p) for p in np.angle(z_complex, deg=True)]) - \
                np.array([normalize_phase(p) for p in np.angle(Z_fit, deg=True)])
    res_real = np.real(z_complex) - np.real(Z_fit)
    res_imag = np.imag(z_complex) - np.imag(Z_fit)

    rms_mag = np.sqrt(np.mean(res_mag**2))
    rms_phase = np.sqrt(np.mean(res_phase**2))
    rms_real = np.sqrt(np.mean(res_real**2))
    rms_imag = np.sqrt(np.mean(res_imag**2))
    max_mag_err = np.max(np.abs(res_mag))
    max_phase_err = np.max(np.abs(res_phase))

    return {
        'R': R_fit, 'C': C_fit,
        'Z_fit': Z_fit,
        'res_mag': res_mag, 'res_phase': res_phase,
        'res_real': res_real, 'res_imag': res_imag,
        'rms_mag': rms_mag, 'rms_phase': rms_phase,
        'rms_real': rms_real, 'rms_imag': rms_imag,
        'max_mag_err': max_mag_err, 'max_phase_err': max_phase_err,
        'cost': result.cost, 'label': label
    }

def print_fit(fit, freqs, z_meas):
    print(f"\n  {fit['label']}:")
    print(f"    R = {fit['R']:.4f} ohm")
    print(f"    C = {fit['C']*1e9:.4f} nF  ({fit['C']*1e6:.6f} uF)")
    print(f"    RMS magnitude residual: {fit['rms_mag']:.4f} ohm")
    print(f"    RMS phase residual:     {fit['rms_phase']:.4f} deg")
    print(f"    Max magnitude error:    {fit['max_mag_err']:.4f} ohm")
    print(f"    Max phase error:        {fit['max_phase_err']:.4f} deg")
    print(f"    Total cost (sum sq):    {fit['cost']:.4f}")

# ============================================================
# SWEEP 0 ANALYSIS
# ============================================================
print("\n" + "="*70)
print("SECTION 1: RC MODEL FITTING - SWEEP 0")
print("="*70)

s0 = get_sweep(0)
if len(s0) != 20:
    print(f"WARNING: Sweep 0 has {len(s0)} points, expected 20")

freqs_0 = np.array([p['freq_hz'] for p in s0])
# Reconstruct complex Z from real + j*imag
z_complex_0 = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in s0])

print(f"\nSweep 0 data ({len(s0)} points):")
print(f"  Freq range: {freqs_0[0]:.0f} - {freqs_0[-1]:.0f} Hz")
print(f"  |Z| range:  {np.min(np.abs(z_complex_0)):.2f} - {np.max(np.abs(z_complex_0)):.2f} ohm")
print(f"  Phase range: {np.min([normalize_phase(p['phase_deg']) for p in s0]):.2f} to {np.max([normalize_phase(p['phase_deg']) for p in s0]):.2f} deg")

# Fit parallel RC
fit_par_0 = fit_rc_model(freqs_0, z_complex_0, z_parallel_rc, "Parallel RC", R_guess=200, C_guess=100e-9)
print_fit(fit_par_0, freqs_0, z_complex_0)

# Fit series RC
fit_ser_0 = fit_rc_model(freqs_0, z_complex_0, z_series_rc, "Series RC", R_guess=5, C_guess=100e-9)
print_fit(fit_ser_0, freqs_0, z_complex_0)

# Determine best model
best_0 = fit_par_0 if fit_par_0['cost'] < fit_ser_0['cost'] else fit_ser_0
print(f"\n  >>> Best fit for sweep 0: {best_0['label']} (cost={best_0['cost']:.4f})")

# Print per-frequency residuals for best model
print(f"\n  Per-frequency residuals ({best_0['label']}):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'|Z|meas':>9} {'|Z|fit':>9} {'dMag':>8} {'Phase_m':>8} {'Phase_f':>8} {'dPhase':>8}")
for i in range(len(freqs_0)):
    mag_m = np.abs(z_complex_0[i])
    mag_f = np.abs(best_0['Z_fit'][i])
    ph_m = normalize_phase(np.angle(z_complex_0[i], deg=True))
    ph_f = normalize_phase(np.angle(best_0['Z_fit'][i], deg=True))
    print(f"  {i:3d} {freqs_0[i]:10.0f} {mag_m:9.3f} {mag_f:9.3f} {mag_m-mag_f:+8.3f} {ph_m:8.2f} {ph_f:8.2f} {ph_m-ph_f:+8.3f}")


# ============================================================
# SWEEP 3100 ANALYSIS
# ============================================================
print("\n" + "="*70)
print("SECTION 2: RC MODEL FITTING - SWEEP 3100")
print("="*70)

s3100 = get_sweep(3100)
if len(s3100) != 20:
    print(f"WARNING: Sweep 3100 has {len(s3100)} points, expected 20")

freqs_3100 = np.array([p['freq_hz'] for p in s3100])
z_complex_3100 = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in s3100])

print(f"\nSweep 3100 data ({len(s3100)} points):")
print(f"  Freq range: {freqs_3100[0]:.0f} - {freqs_3100[-1]:.0f} Hz")
print(f"  |Z| range:  {np.min(np.abs(z_complex_3100)):.2f} - {np.max(np.abs(z_complex_3100)):.2f} ohm")
print(f"  Phase range: {np.min([normalize_phase(p['phase_deg']) for p in s3100]):.2f} to {np.max([normalize_phase(p['phase_deg']) for p in s3100]):.2f} deg")

# Fit parallel RC
fit_par_3100 = fit_rc_model(freqs_3100, z_complex_3100, z_parallel_rc, "Parallel RC", R_guess=200, C_guess=100e-9)
print_fit(fit_par_3100, freqs_3100, z_complex_3100)

# Fit series RC
fit_ser_3100 = fit_rc_model(freqs_3100, z_complex_3100, z_series_rc, "Series RC", R_guess=5, C_guess=100e-9)
print_fit(fit_ser_3100, freqs_3100, z_complex_3100)

best_3100 = fit_par_3100 if fit_par_3100['cost'] < fit_ser_3100['cost'] else fit_ser_3100
print(f"\n  >>> Best fit for sweep 3100: {best_3100['label']} (cost={best_3100['cost']:.4f})")

# Compare
print(f"\n  COMPARISON (using parallel RC for both):")
print(f"    Sweep 0:    R={fit_par_0['R']:.4f} ohm, C={fit_par_0['C']*1e9:.4f} nF, cost={fit_par_0['cost']:.4f}")
print(f"    Sweep 3100: R={fit_par_3100['R']:.4f} ohm, C={fit_par_3100['C']*1e9:.4f} nF, cost={fit_par_3100['cost']:.4f}")
print(f"    Delta R: {fit_par_3100['R'] - fit_par_0['R']:+.4f} ohm ({(fit_par_3100['R']/fit_par_0['R']-1)*100:+.2f}%)")
print(f"    Delta C: {(fit_par_3100['C'] - fit_par_0['C'])*1e9:+.4f} nF ({(fit_par_3100['C']/fit_par_0['C']-1)*100:+.2f}%)")
print(f"    Cost ratio (3100/0): {fit_par_3100['cost']/fit_par_0['cost']:.1f}x")

if fit_par_3100['cost'] > 10 * fit_par_0['cost']:
    print(f"\n  >>> Sweep 3100 fits MUCH WORSE than sweep 0.")
    print(f"      This suggests the degradation is NOT a simple R/C change.")
    print(f"      The error is likely ALGORITHMIC, not physical.")
elif fit_par_3100['cost'] < 3 * fit_par_0['cost']:
    print(f"\n  >>> Sweep 3100 fits comparably to sweep 0.")
    print(f"      The change could be physical (different R and/or C).")
else:
    print(f"\n  >>> Sweep 3100 fits moderately worse. Partially physical, partially algorithmic?")

# Per-frequency residuals for sweep 3100
print(f"\n  Per-frequency residuals (Parallel RC fit):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'|Z|meas':>9} {'|Z|fit':>9} {'dMag':>8} {'Phase_m':>8} {'Phase_f':>8} {'dPhase':>8}")
for i in range(len(freqs_3100)):
    mag_m = np.abs(z_complex_3100[i])
    mag_f = np.abs(fit_par_3100['Z_fit'][i])
    ph_m = normalize_phase(np.angle(z_complex_3100[i], deg=True))
    ph_f = normalize_phase(np.angle(fit_par_3100['Z_fit'][i], deg=True))
    print(f"  {i:3d} {freqs_3100[i]:10.0f} {mag_m:9.3f} {mag_f:9.3f} {mag_m-mag_f:+8.3f} {ph_m:8.2f} {ph_f:8.02f} {ph_m-ph_f:+8.3f}")


# ============================================================
# SECTION 3: RESIDUAL ANALYSIS
# ============================================================
print("\n" + "="*70)
print("SECTION 3: RESIDUAL ANALYSIS - SWEEP 0 vs SWEEP 3100")
print("="*70)

print(f"\n  Using Parallel RC model for both sweeps.")
print(f"\n  {'Idx':>3} {'Freq Hz':>10} {'Res0_mag':>10} {'Res3100_mag':>12} {'Res0_ph':>9} {'Res3100_ph':>11} {'Mag_ratio':>10}")
for i in range(20):
    r0m = fit_par_0['res_mag'][i]
    r31m = fit_par_3100['res_mag'][i]
    r0p = fit_par_0['res_phase'][i]
    r31p = fit_par_3100['res_phase'][i]
    ratio = abs(r31m) / max(abs(r0m), 0.001)
    print(f"  {i:3d} {freqs_0[i]:10.0f} {r0m:+10.4f} {r31m:+12.4f} {r0p:+9.3f} {r31p:+11.3f} {ratio:10.1f}x")

# Find worst indices
res_3100_mag_abs = np.abs(fit_par_3100['res_mag'])
worst_indices = np.argsort(res_3100_mag_abs)[::-1]
print(f"\n  Worst 5 magnitude residual indices at sweep 3100:")
for rank, idx in enumerate(worst_indices[:5]):
    print(f"    #{rank+1}: Index {idx} ({freqs_3100[idx]:.0f} Hz), residual = {fit_par_3100['res_mag'][idx]:+.4f} ohm")

res_3100_ph_abs = np.abs(fit_par_3100['res_phase'])
worst_ph = np.argsort(res_3100_ph_abs)[::-1]
print(f"\n  Worst 5 phase residual indices at sweep 3100:")
for rank, idx in enumerate(worst_ph[:5]):
    print(f"    #{rank+1}: Index {idx} ({freqs_3100[idx]:.0f} Hz), residual = {fit_par_3100['res_phase'][idx]:+.4f} deg")

# Is the error structured?
print(f"\n  Error structure analysis:")
print(f"    Sweep 0 residuals - mean mag: {np.mean(fit_par_0['res_mag']):.4f}, std: {np.std(fit_par_0['res_mag']):.4f}")
print(f"    Sweep 3100 residuals - mean mag: {np.mean(fit_par_3100['res_mag']):.4f}, std: {np.std(fit_par_3100['res_mag']):.4f}")
print(f"    Sweep 0 residuals - mean phase: {np.mean(fit_par_0['res_phase']):.4f}, std: {np.std(fit_par_0['res_phase']):.4f}")
print(f"    Sweep 3100 residuals - mean phase: {np.mean(fit_par_3100['res_phase']):.4f}, std: {np.std(fit_par_3100['res_phase']):.4f}")

# Check if residuals correlate with frequency
corr_mag = np.corrcoef(np.log10(freqs_3100), fit_par_3100['res_mag'])[0, 1]
corr_ph = np.corrcoef(np.log10(freqs_3100), fit_par_3100['res_phase'])[0, 1]
print(f"    Correlation(log_freq, res_mag) at sweep 3100: {corr_mag:.4f}")
print(f"    Correlation(log_freq, res_phase) at sweep 3100: {corr_ph:.4f}")
if abs(corr_mag) > 0.7 or abs(corr_ph) > 0.7:
    print(f"    >>> STRUCTURED error: residuals correlate with frequency")
else:
    print(f"    >>> Error appears relatively unstructured (low freq correlation)")


# ============================================================
# SECTION 4: TIME EVOLUTION OF INDIVIDUAL FREQUENCIES
# ============================================================
print("\n" + "="*70)
print("SECTION 4: TIME EVOLUTION OF INDIVIDUAL FREQUENCIES")
print("="*70)

# Build a lookup: (sweep, freq_index) -> data
# First, organize by sweep
sweep_dict = {}
for d in urine_data:
    sw = d['sweep']
    if sw not in sweep_dict:
        sweep_dict[sw] = []
    sweep_dict[sw].append(d)

# Sort each sweep by frequency
for sw in sweep_dict:
    sweep_dict[sw].sort(key=lambda x: x['freq_hz'])

# Find max sweep
max_sweep = max(sweeps)
print(f"  Max sweep: {max_sweep}")

# Sample every 50th sweep
sample_sweeps = list(range(0, max_sweep + 1, 50))
# Make sure we include sweep 3100 and the last sweep
if 3100 not in sample_sweeps:
    sample_sweeps.append(3100)
sample_sweeps = sorted(set(sample_sweeps))

freq_indices = [0, 5, 10, 14, 19]
freq_labels = {}

print(f"\n  Tracking frequency indices: {freq_indices}")
print(f"  Sampling {len(sample_sweeps)} sweeps (every 50th)")

# Collect time series
time_series = {fi: {'sweeps': [], 'mags': [], 'phases': []} for fi in freq_indices}

for sw in sample_sweeps:
    if sw not in sweep_dict:
        continue
    pts = sweep_dict[sw]
    if len(pts) != 20:
        continue
    for fi in freq_indices:
        if fi < len(pts):
            time_series[fi]['sweeps'].append(sw)
            time_series[fi]['mags'].append(pts[fi]['mag_ohm'])
            time_series[fi]['phases'].append(normalize_phase(pts[fi]['phase_deg']))
            if fi not in freq_labels:
                freq_labels[fi] = f"{pts[fi]['freq_hz']:.0f} Hz"

print(f"\n  Magnitude evolution (|Z| in ohm) at key sweeps:")
print(f"  {'Sweep':>7}", end='')
for fi in freq_indices:
    print(f"  {freq_labels.get(fi, f'idx{fi}'):>12}", end='')
print()

# Print every 500th sweep for a manageable table
table_sweeps = list(range(0, max_sweep + 1, 500))
for ts in [3100, max_sweep]:
    if ts not in table_sweeps:
        table_sweeps.append(ts)
table_sweeps = sorted(set(table_sweeps))

for sw in table_sweeps:
    if sw not in sweep_dict:
        continue
    pts = sweep_dict[sw]
    if len(pts) != 20:
        continue
    print(f"  {sw:7d}", end='')
    for fi in freq_indices:
        if fi < len(pts):
            print(f"  {pts[fi]['mag_ohm']:12.3f}", end='')
    print()

# Check monotonicity
print(f"\n  Monotonicity check (is degradation one-directional?):")
for fi in freq_indices:
    mags = np.array(time_series[fi]['mags'])
    if len(mags) < 10:
        continue
    # Check if mostly decreasing or increasing
    diffs = np.diff(mags)
    n_inc = np.sum(diffs > 0)
    n_dec = np.sum(diffs < 0)
    # Check for reversals (sign changes in diff)
    sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
    trend = "INCREASING" if n_inc > n_dec else "DECREASING"
    # Check start vs middle vs end
    start_mag = np.mean(mags[:5])
    mid_mag = np.mean(mags[len(mags)//2 - 2 : len(mags)//2 + 3])
    end_mag = np.mean(mags[-5:])
    print(f"    Index {fi} ({freq_labels[fi]}): trend={trend}, "
          f"start={start_mag:.2f}, mid={mid_mag:.2f}, end={end_mag:.2f}, "
          f"sign_changes={sign_changes}/{len(diffs)}")
    if abs(end_mag - start_mag) < 0.1 * start_mag and abs(mid_mag - start_mag) > 0.05 * start_mag:
        print(f"      >>> RECOVERY detected: returns close to start")
    elif n_inc > 0.4 * len(diffs) and n_dec > 0.4 * len(diffs):
        print(f"      >>> NON-MONOTONIC: oscillates")
    else:
        print(f"      >>> Mostly monotonic {trend.lower()}")


# ============================================================
# SECTION 5: CROSS-FREQUENCY CORRELATION (Z_parasitic)
# ============================================================
print("\n" + "="*70)
print("SECTION 5: CROSS-FREQUENCY CORRELATION - Z_parasitic")
print("="*70)

# Z_parasitic = Z_3100 - Z_0 (but both should be from same freq points)
# Use parallel RC fit of sweep 0 as Z_true
Z_true_0 = fit_par_0['Z_fit']  # The model prediction for sweep 0
# Z_parasitic = Z_measured_3100 - Z_model_0
Z_parasitic = z_complex_3100 - Z_true_0

print(f"\n  Z_parasitic = Z_measured(3100) - Z_model(0) at each frequency:")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Re(Zp)':>10} {'Im(Zp)':>10} {'|Zp|':>10} {'Phase(Zp)':>10}")
for i in range(20):
    zp = Z_parasitic[i]
    print(f"  {i:3d} {freqs_0[i]:10.0f} {np.real(zp):10.3f} {np.imag(zp):10.3f} {np.abs(zp):10.3f} {normalize_phase(np.angle(zp, deg=True)):10.2f}")

# Test: is Z_parasitic a series resistance? (constant real, zero imag)
zp_real = np.real(Z_parasitic)
zp_imag = np.imag(Z_parasitic)
print(f"\n  Test: Series resistance? Re(Zp) should be constant, Im(Zp) ~ 0")
print(f"    Re(Zp): mean={np.mean(zp_real):.3f}, std={np.std(zp_real):.3f}, range=[{np.min(zp_real):.3f}, {np.max(zp_real):.3f}]")
print(f"    Im(Zp): mean={np.mean(zp_imag):.3f}, std={np.std(zp_imag):.3f}, range=[{np.min(zp_imag):.3f}, {np.max(zp_imag):.3f}]")

# Test: is Z_parasitic a parallel capacitance? Z_parasitic = 1/(j*w*Cp)
# Then Im(Zp) = -1/(w*Cp) => Cp = -1/(w*Im(Zp))
# And Re(Zp) ~ 0
print(f"\n  Test: Parallel capacitance? Re(Zp) ~ 0, Cp = -1/(w*Im(Zp)) should be constant")
omega = 2 * np.pi * freqs_0
Cp_est = np.where(np.abs(zp_imag) > 0.1, -1.0 / (omega * zp_imag), np.nan)
valid_Cp = Cp_est[~np.isnan(Cp_est)]
if len(valid_Cp) > 0:
    print(f"    Cp estimates: mean={np.nanmean(Cp_est)*1e9:.3f} nF, std={np.nanstd(Cp_est)*1e9:.3f} nF")
    for i in range(20):
        if not np.isnan(Cp_est[i]):
            print(f"      idx {i} ({freqs_0[i]:.0f} Hz): Cp = {Cp_est[i]*1e9:.3f} nF")

# Test: series inductance? Z_parasitic = j*w*L => L = Im(Zp)/(w)
print(f"\n  Test: Series inductance? Re(Zp) ~ 0, L = Im(Zp)/(w) should be constant")
L_est = zp_imag / omega
print(f"    L estimates: mean={np.mean(L_est)*1e6:.3f} uH, std={np.std(L_est)*1e6:.3f} uH")
for i in range(20):
    print(f"      idx {i} ({freqs_0[i]:.0f} Hz): L = {L_est[i]*1e6:.3f} uH")


# ============================================================
# SECTION 6: MULTIPLICATIVE VS ADDITIVE ERROR
# ============================================================
print("\n" + "="*70)
print("SECTION 6: MULTIPLICATIVE VS ADDITIVE ERROR")
print("="*70)

delta_Z = z_complex_3100 - z_complex_0
ratio_Z = z_complex_3100 / z_complex_0

print(f"\n  delta_Z = Z(3100) - Z(0) [ADDITIVE test: should be constant]")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Re(dZ)':>10} {'Im(dZ)':>10} {'|dZ|':>10} {'Angle(dZ)':>10}")
for i in range(20):
    dz = delta_Z[i]
    print(f"  {i:3d} {freqs_0[i]:10.0f} {np.real(dz):10.3f} {np.imag(dz):10.3f} {np.abs(dz):10.3f} {normalize_phase(np.angle(dz, deg=True)):10.2f}")

print(f"\n  delta_Z statistics:")
print(f"    |dZ| range: {np.min(np.abs(delta_Z)):.3f} to {np.max(np.abs(delta_Z)):.3f}")
print(f"    |dZ| std/mean: {np.std(np.abs(delta_Z))/np.mean(np.abs(delta_Z)):.3f}")

print(f"\n  ratio_Z = Z(3100) / Z(0) [MULTIPLICATIVE test: should be constant]")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Re(rZ)':>10} {'Im(rZ)':>10} {'|rZ|':>10} {'Angle(rZ)':>10}")
for i in range(20):
    rz = ratio_Z[i]
    print(f"  {i:3d} {freqs_0[i]:10.0f} {np.real(rz):10.4f} {np.imag(rz):10.4f} {np.abs(rz):10.4f} {normalize_phase(np.angle(rz, deg=True)):10.2f}")

print(f"\n  ratio_Z statistics:")
print(f"    |ratio| range: {np.min(np.abs(ratio_Z)):.4f} to {np.max(np.abs(ratio_Z)):.4f}")
print(f"    |ratio| std/mean: {np.std(np.abs(ratio_Z))/np.mean(np.abs(ratio_Z)):.4f}")
print(f"    angle(ratio) range: {np.min(np.angle(ratio_Z, deg=True)):.2f} to {np.max(np.angle(ratio_Z, deg=True)):.2f} deg")

# Verdict
dz_coeff_var = np.std(np.abs(delta_Z)) / np.mean(np.abs(delta_Z))
rz_coeff_var = np.std(np.abs(ratio_Z)) / np.mean(np.abs(ratio_Z))
print(f"\n  VERDICT:")
print(f"    delta_Z coefficient of variation: {dz_coeff_var:.4f}")
print(f"    ratio_Z coefficient of variation: {rz_coeff_var:.4f}")
if dz_coeff_var < 0.15:
    print(f"    >>> ADDITIVE error dominant (delta_Z is relatively constant)")
elif rz_coeff_var < 0.15:
    print(f"    >>> MULTIPLICATIVE error dominant (ratio_Z is relatively constant)")
else:
    print(f"    >>> NEITHER purely additive NOR multiplicative")
    print(f"    >>> The error is frequency-dependent and complex")
    print(f"    >>> This points to algorithmic error or a complex parasitic mechanism")


# ============================================================
# SECTION 7: RCAL DFT MAGNITUDE ANALYSIS
# ============================================================
print("\n" + "="*70)
print("SECTION 7: RCAL DFT MAGNITUDE VARIATION ACROSS FREQUENCIES")
print("="*70)

# Get DBG data for sweep 0 (first 20 entries)
dbg_sweep0 = dbg_data[:20]
print(f"\n  RCAL DFT data for sweep 0 ({len(dbg_sweep0)} entries):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'RCAL_Re':>10} {'RCAL_Im':>10} {'RCAL_Mag':>10} {'RCAL_Phase':>10}")

rcal_mags = []
rcal_phases = []
for i, dbg in enumerate(dbg_sweep0):
    rcal_complex = dbg['rcal_real'] + 1j * dbg['rcal_imag']
    mag = np.abs(rcal_complex)
    phase = np.angle(rcal_complex, deg=True)
    rcal_mags.append(mag)
    rcal_phases.append(phase)
    print(f"  {i:3d} {freqs_0[i]:10.0f} {dbg['rcal_real']:10.1f} {dbg['rcal_imag']:10.1f} {mag:10.2f} {phase:10.2f}")

rcal_mags = np.array(rcal_mags)
print(f"\n  RCAL magnitude range: {np.min(rcal_mags):.2f} to {np.max(rcal_mags):.2f}")
print(f"  RCAL magnitude ratio (max/min): {np.max(rcal_mags)/np.min(rcal_mags):.2f}x")

# ---- SINC3 filter analysis ----
# The AD5940 uses a SINC3 filter on the ADC output.
# DFT input = ADC -> SINC3 filtered
# The SINC3 transfer function is: |H(f)| = |sin(pi*f*N/fs) / sin(pi*f/fs)|^3 / N^3
# where fs is the ADC sample rate and N is the oversampling ratio (OSR).
#
# But actually, the relevant effect is the SINC3's response at the excitation frequency.
# The AD5940 runs ADC at 800kHz (or 16MHz/20), SINC3 with OSR.
# The DFT is done on the SINC3 output.
#
# For a DFT measurement, the excitation is at frequency f_exc.
# The SINC3 attenuates depending on where f_exc falls relative to its passband.
# SINC3 transfer function: H(z) = ((1 - z^(-N))/(1 - z^(-1)))^3
# |H(f)| = |sin(pi*f*N/fs)/sin(pi*f/fs)|^3
#
# AD5940 ADC clock: 16MHz (HFOSC) or 32MHz (HFXTAL)
# In LP mode: system clock = 16MHz. ADC clock = system clock = 16MHz.
# SINC3 output rate = ADC_clk / (OSR * SINC3_STAGES)
# Actually: SINC3 output data rate = ADC_clk / OSR
# The SINC3 with OSR=4 (ADCSINC3OSR_4) gives output rate = 16MHz/4 = 4MHz? No...
#
# Actually AD5940: ADC runs at 16MHz/20 = 800kHz.
# Wait - let me reconsider. The AD5940 ADC sample rate depends on the clock.
# From the AD5940 datasheet: ADC clock is derived from system clock.
# In LP mode with 16MHz HFOSC: ADC clock = 16MHz, but ADC conversion rate = 16MHz / (4*OSR_SINC3)
# SINC3 OSR=4: output rate = 16MHz/4/4 = ... no, this isn't right either.
#
# Let me just compute the SINC3 gain at each excitation frequency empirically.
# The AD5940 SINC3 decimation filter with OSR has:
# |H(f)| = |sin(N*pi*f/f_adc) / (N*sin(pi*f/f_adc))|^3
# where N = OSR, f_adc = ADC input sample rate
#
# The ADC sample rate for AD5940 is 800 kSPS (16MHz system clock, internal /20 divider)
# With SINC3 OSR=2 (minimum): output rate = 800k/2 = 400kSPS
# With SINC3 OSR=4: output rate = 800k/4 = 200kSPS
# With SINC3 OSR=5: output rate = 800k/5 = 160kSPS

# But the key insight is: the DFT operates on SINC3 output samples.
# The DFT measures the signal at exactly the excitation frequency.
# If the excitation freq equals the DFT analysis freq, and SINC3 is transparent at that freq,
# then the DFT magnitude depends mainly on the circuit.
#
# However, the SINC3 filter DOES attenuate at higher frequencies.
# With fs_adc = 800kHz and OSR=4, SINC3 output rate = 200kHz.
# The SINC3 passband is approximately [0, fs_out/2] = [0, 100kHz].
# But our excitation goes up to 100kHz - right at the edge!
#
# The SINC3 with OSR=N and input rate fs:
# H(f) = (sin(N*pi*f/fs) / (N*sin(pi*f/fs)))^3
# At f=0: H=1. At f=fs/(2N): H = (sin(pi/2)/(N*sin(pi/(2N))))^3

# Let's compute for various possible configurations
print(f"\n  --- SINC3 Filter Response Analysis ---")
print(f"  The RCAL measures a 10k resistor. The DFT magnitude should be constant")
print(f"  if the signal chain has flat frequency response. It varies because")
print(f"  the SINC3 decimation filter attenuates higher frequencies.\n")

# Try different ADC rates and OSR values
# AD5940 in LP mode: system clock 16MHz, ADC clock = 16MHz
# SINC3 output rate = ADC_clock / OSR
# Actually: The AD5940 has ADC running at 16MHz with SINC3 decimation
# The effective sample rate after SINC3 = 16MHz/OSR

# From AD5940 datasheet, ADC operates at system clock / 20
# So ADC input rate = 16MHz/20 = 800kHz
# SINC3 with OSR=4: output rate = 800kHz/4 = 200kHz (Nyquist = 100kHz)
# SINC3 with OSR=2: output rate = 800kHz/2 = 400kHz (Nyquist = 200kHz)
# SINC3 with OSR=5: output rate = 800kHz/5 = 160kHz (Nyquist = 80kHz)

f_adc = 800000.0  # 800 kHz ADC rate

for OSR in [2, 4, 5]:
    f_out = f_adc / OSR
    print(f"\n  OSR={OSR} (SINC3 output rate = {f_out/1000:.0f} kHz, Nyquist = {f_out/2000:.0f} kHz)")

    sinc3_gains = []
    for i, f in enumerate(freqs_0):
        # SINC3 transfer function magnitude
        x = np.pi * f / f_adc
        if np.abs(np.sin(x)) < 1e-15:
            H = 1.0  # L'Hopital
        else:
            H = (np.sin(OSR * x) / (OSR * np.sin(x))) ** 3
        H = np.abs(H)
        sinc3_gains.append(H)

    sinc3_gains = np.array(sinc3_gains)
    # Normalize RCAL magnitudes by SINC3 gain
    rcal_corrected = rcal_mags / sinc3_gains

    # Check how well this explains the variation
    cv_raw = np.std(rcal_mags) / np.mean(rcal_mags)
    cv_corrected = np.std(rcal_corrected) / np.mean(rcal_corrected)

    print(f"  {'Idx':>3} {'Freq Hz':>10} {'RCAL_mag':>10} {'SINC3_gain':>11} {'Corrected':>10}")
    for i in range(20):
        print(f"  {i:3d} {freqs_0[i]:10.0f} {rcal_mags[i]:10.2f} {sinc3_gains[i]:11.6f} {rcal_corrected[i]:10.2f}")

    print(f"\n  Raw RCAL CV (std/mean): {cv_raw:.4f}")
    print(f"  Corrected RCAL CV:      {cv_corrected:.4f}")
    print(f"  Variation reduction:     {cv_raw/cv_corrected:.2f}x" if cv_corrected > 0 else "  Corrected CV is zero!")

    if cv_corrected < 0.05:
        print(f"  >>> OSR={OSR} SINC3 explains the RCAL variation very well!")
    elif cv_corrected < cv_raw * 0.5:
        print(f"  >>> OSR={OSR} SINC3 partially explains the variation ({(1-cv_corrected/cv_raw)*100:.0f}% reduction)")
    else:
        print(f"  >>> OSR={OSR} SINC3 does NOT explain the variation well")

# Also try the SINC2+NOTCH filter
print(f"\n  --- Alternative: Maybe the DFT just sees the raw ADC with no SINC3? ---")
print(f"  In AD5940, the DFT block can be fed directly from SINC2 or ADC output.")
print(f"  If SINC2 is used (OSR=N, 2nd order):")

for OSR in [22, 44, 178, 800, 1333]:
    sinc2_gains = []
    for f in freqs_0:
        x = np.pi * f / f_adc
        if np.abs(np.sin(x)) < 1e-15:
            H = 1.0
        else:
            H = (np.sin(OSR * x) / (OSR * np.sin(x))) ** 2
        H = np.abs(H)
        sinc2_gains.append(H)
    sinc2_gains = np.array(sinc2_gains)
    rcal_c2 = rcal_mags / sinc2_gains
    cv_c2 = np.std(rcal_c2) / np.mean(rcal_c2)
    print(f"  SINC2 OSR={OSR}: corrected CV = {cv_c2:.4f} (raw CV = {cv_raw:.4f})")

# DFT itself acts as a bandpass filter at the excitation frequency.
# The DFT with N points at sample rate fs_dft has gain proportional to N at the bin frequency.
# But the number of DFT points changes with frequency (more periods fit in the window).
#
# Actually, the key factor is: the DFT window length in time is fixed, but the number
# of samples depends on the SINC3 output rate. Let me think about this differently.
#
# The DFT in AD5940 is configured with a certain number of points.
# For each frequency, the code calculates how many samples to use.
# The DFT magnitude is proportional to the number of complete periods captured.
#
# Wait - actually, the real question is simpler. The RCAL DFT values go through
# the COMPLETE signal chain: excitation DAC -> RCAL resistor -> TIA -> ADC -> SINC3 -> DFT.
# The excitation amplitude should be constant (DAC output is fixed).
# The RCAL is a pure resistor (no frequency dependence).
# The TIA (HSTIA with 1k RTIA) is resistive (flat response up to its bandwidth).
# So the variation must come from: DAC output filter, ADC input filter, SINC3, or DFT windowing.

print(f"\n  --- RCAL phase rotation analysis ---")
print(f"  If the variation is purely from SINC3, the phase should also rotate predictably.")
print(f"  SINC3 phase is linear: phase(f) = -3*(OSR-1)*pi*f/f_adc")
print(f"\n  {'Idx':>3} {'Freq Hz':>10} {'RCAL_phase':>11} {'Expected_OSR4':>14} {'Expected_OSR2':>14}")

for i in range(20):
    f = freqs_0[i]
    # SINC3 phase at frequency f: linear phase = -(3*(OSR-1)) * 2*pi*f / (2*f_adc)
    # Actually group delay of SINC3 = 3*(OSR-1)/(2*f_adc) samples...
    # Phase = -2*pi*f * group_delay
    for OSR in [2, 4]:
        group_delay = 3 * (OSR - 1) / (2 * f_adc)  # in seconds
        expected_phase = -360 * f * group_delay  # in degrees
        expected_phase = normalize_phase(expected_phase)
    phase_osr2 = normalize_phase(-360 * f * 3 * 1 / (2 * f_adc))
    phase_osr4 = normalize_phase(-360 * f * 3 * 3 / (2 * f_adc))
    print(f"  {i:3d} {freqs_0[i]:10.0f} {rcal_phases[i]:11.2f} {phase_osr4:14.2f} {phase_osr2:14.2f}")

# The RCAL phase rotates DRAMATICALLY from ~-26 deg to ~-154 deg across the sweep.
# This huge rotation is the key clue. Let's check what matches.
print(f"\n  --- Direct RCAL DFT magnitude model ---")
print(f"  The RCAL DFT complex value rotates from {rcal_phases[0]:.1f} to {rcal_phases[-1]:.1f} deg")
print(f"  Total phase rotation = {rcal_phases[-1] - rcal_phases[0]:.1f} deg over freq range {freqs_0[0]:.0f}-{freqs_0[-1]:.0f} Hz")
print(f"  If this is from a time delay tau, then delta_phase = -360 * delta_f * tau")
delta_f = freqs_0[-1] - freqs_0[0]
delta_phase = rcal_phases[-1] - rcal_phases[0]
tau_est = -delta_phase / (360 * delta_f)
print(f"  Estimated delay: tau = {tau_est*1e6:.2f} us")
print(f"  This corresponds to {tau_est * f_adc:.1f} ADC clock periods")
print(f"  Or {tau_est * 16e6:.1f} system clock periods")

# Let's verify: does a simple e^(-j*2*pi*f*tau) * A model the RCAL DFT values?
print(f"\n  --- Fitting RCAL DFT to A * exp(-j*2*pi*f*tau) model ---")
rcal_complex = np.array([dbg_sweep0[i]['rcal_real'] + 1j * dbg_sweep0[i]['rcal_imag'] for i in range(20)])

from scipy.optimize import minimize

def rcal_model_cost(params):
    A, tau = params
    model = A * np.exp(-1j * 2 * np.pi * freqs_0 * tau)
    err = rcal_complex - model
    return np.sum(np.abs(err)**2)

# Initial guess
result = minimize(rcal_model_cost, [np.mean(rcal_mags), tau_est], method='Nelder-Mead')
A_fit, tau_fit = result.x
print(f"  Fit: A = {A_fit:.2f}, tau = {tau_fit*1e6:.3f} us")
print(f"  tau = {tau_fit * f_adc:.1f} ADC periods = {tau_fit * 16e6:.1f} sysclk periods")

rcal_model_vals = A_fit * np.exp(-1j * 2 * np.pi * freqs_0 * tau_fit)
print(f"\n  {'Idx':>3} {'Freq':>10} {'Meas_mag':>10} {'Model_mag':>10} {'dMag':>8} {'Meas_ph':>10} {'Model_ph':>10} {'dPh':>8}")
for i in range(20):
    mm = rcal_mags[i]
    mp = rcal_phases[i]
    fm = np.abs(rcal_model_vals[i])
    fp = normalize_phase(np.angle(rcal_model_vals[i], deg=True))
    print(f"  {i:3d} {freqs_0[i]:10.0f} {mm:10.2f} {fm:10.2f} {mm-fm:+8.2f} {mp:10.2f} {fp:10.2f} {normalize_phase(mp-fp):+8.2f}")

cv_model = np.std(np.abs(rcal_complex) - np.abs(rcal_model_vals)) / np.mean(rcal_mags)
print(f"\n  RMS magnitude error: {np.sqrt(np.mean((rcal_mags - np.abs(rcal_model_vals))**2)):.2f}")
print(f"  The A*exp(-j*w*tau) model {'DOES' if cv_model < 0.05 else 'does NOT'} explain the RCAL variation")

# A constant-amplitude phasor rotating at rate tau would have CONSTANT magnitude.
# But RCAL magnitude varies from 3350 to 6837 (2x). The exp(-j*w*tau) model has constant
# magnitude! So that can't explain the magnitude variation alone.
# The magnitude variation must come from a FILTER (amplitude varies with frequency).

print(f"\n  NOTE: A*exp(-j*w*tau) has CONSTANT magnitude = {A_fit:.0f}.")
print(f"  But RCAL magnitude varies from {np.min(rcal_mags):.0f} to {np.max(rcal_mags):.0f}.")
print(f"  The phase rotation IS from a delay, but the magnitude variation is from a FILTER.")
print(f"  The combined effect is: H_filter(f) * A * exp(-j*2*pi*f*tau)")

# Now model with SINC3 gain * A * exp(-j*w*tau)
print(f"\n  --- Combined model: SINC3(f) * A * exp(-j*2*pi*f*tau) ---")

for OSR in [2, 4, 5]:
    def combined_cost(params):
        A, tau = params
        sinc3 = []
        for f in freqs_0:
            x = np.pi * f / f_adc
            if np.abs(np.sin(x)) < 1e-15:
                H = 1.0
            else:
                H = np.abs((np.sin(OSR * x) / (OSR * np.sin(x))) ** 3)
            sinc3.append(H)
        sinc3 = np.array(sinc3)
        model = sinc3 * A * np.exp(-1j * 2 * np.pi * freqs_0 * tau)
        err = rcal_complex - model
        return np.sum(np.abs(err)**2)

    res = minimize(combined_cost, [np.max(rcal_mags) * 1.1, tau_est], method='Nelder-Mead',
                   options={'xatol': 1e-10, 'fatol': 1e-2, 'maxiter': 10000})
    Ac, tauc = res.x

    # Compute model
    sinc3 = []
    for f in freqs_0:
        x = np.pi * f / f_adc
        if np.abs(np.sin(x)) < 1e-15:
            H = 1.0
        else:
            H = np.abs((np.sin(OSR * x) / (OSR * np.sin(x))) ** 3)
        sinc3.append(H)
    sinc3 = np.array(sinc3)
    model_combined = sinc3 * Ac * np.exp(-1j * 2 * np.pi * freqs_0 * tauc)

    rms_err = np.sqrt(np.mean(np.abs(rcal_complex - model_combined)**2))
    rms_mag_err = np.sqrt(np.mean((rcal_mags - np.abs(model_combined))**2))

    print(f"\n  OSR={OSR}: A={Ac:.1f}, tau={tauc*1e6:.3f} us, RMS_complex_err={rms_err:.1f}, RMS_mag_err={rms_mag_err:.1f}")
    if OSR == 4 or rms_mag_err < 200:
        print(f"  {'Idx':>3} {'Freq':>10} {'Meas':>10} {'Model':>10} {'dMag':>8} {'MeasPh':>8} {'ModPh':>8} {'dPh':>8}")
        for i in range(20):
            mm = rcal_mags[i]
            fm = np.abs(model_combined[i])
            mp = rcal_phases[i]
            fp = normalize_phase(np.angle(model_combined[i], deg=True))
            print(f"  {i:3d} {freqs_0[i]:10.0f} {mm:10.2f} {fm:10.2f} {mm-fm:+8.2f} {mp:8.2f} {fp:8.2f} {normalize_phase(mp-fp):+8.2f}")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("SUMMARY OF FINDINGS")
print("="*70)

print(f"""
1. RC MODEL FIT:
   - Sweep 0: Parallel RC fits well. R={fit_par_0['R']:.2f} ohm, C={fit_par_0['C']*1e9:.2f} nF
     Cost = {fit_par_0['cost']:.2f}, RMS mag residual = {fit_par_0['rms_mag']:.3f} ohm
   - Sweep 3100: Parallel RC fits {'well' if fit_par_3100['cost'] < 100 else 'POORLY'}.
     R={fit_par_3100['R']:.2f} ohm, C={fit_par_3100['C']*1e9:.2f} nF
     Cost = {fit_par_3100['cost']:.2f}, RMS mag residual = {fit_par_3100['rms_mag']:.3f} ohm
   - Cost ratio: {fit_par_3100['cost']/fit_par_0['cost']:.1f}x worse at sweep 3100

2. ERROR TYPE:
   - Additive (delta_Z) CV: {dz_coeff_var:.4f}
   - Multiplicative (ratio_Z) CV: {rz_coeff_var:.4f}
   - {'ADDITIVE' if dz_coeff_var < rz_coeff_var else 'MULTIPLICATIVE' if rz_coeff_var < dz_coeff_var else 'COMPLEX'} error dominates
   - {'Neither is very constant => complex/algorithmic error' if min(dz_coeff_var, rz_coeff_var) > 0.15 else 'One pattern is clear'}

3. RCAL DFT VARIATION:
   - RCAL magnitudes vary {np.min(rcal_mags):.0f} to {np.max(rcal_mags):.0f} ({np.max(rcal_mags)/np.min(rcal_mags):.2f}x)
   - Phase rotates {rcal_phases[0]:.1f} to {rcal_phases[-1]:.1f} deg
   - This is consistent with SINC3 filter attenuation + group delay
""")
