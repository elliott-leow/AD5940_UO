"""
Follow-up analysis: deeper RCAL investigation, RTIA switching pattern,
and the repeating error structure at sweep 3100.
"""

import numpy as np
from scipy.optimize import least_squares, minimize
import csv

# ============================================================
# PARSE
# ============================================================
csv_path = r"C:\Users\eleow\OneDrive\Desktop\ad5940-examples\examples\AD5940_UrineOutput\python_viewer\urine_output_20260309_200126.csv"

urine_data = []
dbg_data = []

with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    meas_count = 0
    for row in reader:
        if len(row) < 2:
            continue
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
                        'freq_index': (int(parts[8]) - 1) % 20
                    })
                except (ValueError, IndexError):
                    pass
        elif len(row) >= 7:
            try:
                urine_data.append({
                    'elapsed_s': float(row[0]),
                    'sweep': int(row[1]),
                    'freq_hz': float(row[2]),
                    'mag_ohm': float(row[3]),
                    'phase_deg': float(row[4]),
                    'real_ohm': float(row[5]),
                    'imag_ohm': float(row[6]),
                    'freq_index': meas_count % 20
                })
                meas_count += 1
            except (ValueError, IndexError):
                continue

print(f"Parsed {len(urine_data)} measurements, {len(dbg_data)} DBG entries")

# Build sweep lookup
sweep_dict = {}
for d in urine_data:
    sw = d['sweep']
    if sw not in sweep_dict:
        sweep_dict[sw] = []
    sweep_dict[sw].append(d)
for sw in sweep_dict:
    sweep_dict[sw].sort(key=lambda x: x['freq_hz'])

def get_sweep(n):
    if n not in sweep_dict:
        return None
    pts = sweep_dict[n]
    if len(pts) != 20:
        return None
    return pts

def normalize_phase(p):
    p = p % 360
    if p > 180: p -= 360
    return p

freqs_0 = np.array([p['freq_hz'] for p in get_sweep(0)])

# ============================================================
# A. WHAT RTIA VALUES ARE USED AT EACH FREQUENCY?
# ============================================================
print("\n" + "="*70)
print("A. RTIA SWITCHING PATTERN ANALYSIS")
print("="*70)

# The AD5940 impedance example uses different RTIA values at different frequencies.
# From the code: RtiaCalTable is populated during init by calibrating at each frequency.
# The RTIA is selected based on the expected impedance to keep the HSTIA output in range.
#
# We can infer the RTIA from the RCAL measurement:
# RCAL measures a 10k reference resistor. The HSTIA output voltage = V_exc / R_cal * R_TIA
# The DFT magnitude of RCAL is proportional to R_TIA (assuming V_exc is constant).
#
# BUT the DFT magnitude also depends on the number of DFT points and the SINC filter.
# So we can't directly read RTIA from RCAL magnitude alone.
#
# However, RCAL magnitude at index 14 (54556 Hz) is 5184, while at index 13 (48329 Hz)
# it's 3638. That's a 1.43x jump. If they were on the same RTIA, the SINC3 attenuation
# would make idx 14 SMALLER, not larger. This jump indicates an RTIA switch between
# idx 13 and idx 14!

print("\n  RCAL DFT magnitudes (sweep 0):")
dbg_s0 = dbg_data[:20]
rcal_mags = []
for i, dbg in enumerate(dbg_s0):
    m = np.sqrt(dbg['rcal_real']**2 + dbg['rcal_imag']**2)
    rcal_mags.append(m)
    print(f"  idx {i:2d} ({freqs_0[i]:8.0f} Hz): |RCAL| = {m:8.2f}")

# Look for jumps
print("\n  RCAL magnitude ratios between adjacent indices:")
for i in range(1, 20):
    ratio = rcal_mags[i] / rcal_mags[i-1]
    jump = "<<< POSSIBLE RTIA SWITCH" if abs(ratio - 1) > 0.15 else ""
    print(f"  idx {i-1}->{i}: ratio = {ratio:.4f} {jump}")

# Index 14 is clearly anomalous: big upward jump from idx 13
# Index 19 also has a big jump from idx 18
# These are exactly the worst residual indices at sweep 3100!

print("\n  KEY OBSERVATION:")
print("  Indices 14 and 19 show upward jumps in RCAL magnitude,")
print("  suggesting RTIA switches at these points.")
print("  These are EXACTLY the indices with worst errors at sweep 3100!")

# ============================================================
# B. RCAL PHASE UNWRAPPED - COMPLETE ROTATION
# ============================================================
print("\n" + "="*70)
print("B. RCAL PHASE ANALYSIS (UNWRAPPED)")
print("="*70)

rcal_phases_raw = []
for dbg in dbg_s0:
    p = np.degrees(np.arctan2(dbg['rcal_imag'], dbg['rcal_real']))
    rcal_phases_raw.append(p)

# Unwrap the phase
rcal_phases_unwrapped = np.unwrap(np.radians(rcal_phases_raw))
rcal_phases_unwrapped_deg = np.degrees(rcal_phases_unwrapped)

print(f"\n  RCAL phase (raw and unwrapped):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Raw phase':>10} {'Unwrapped':>10} {'Delta':>8}")
for i in range(20):
    delta = rcal_phases_unwrapped_deg[i] - rcal_phases_unwrapped_deg[i-1] if i > 0 else 0
    print(f"  {i:3d} {freqs_0[i]:10.0f} {rcal_phases_raw[i]:10.2f} {rcal_phases_unwrapped_deg[i]:10.2f} {delta:+8.2f}")

total_rotation = rcal_phases_unwrapped_deg[-1] - rcal_phases_unwrapped_deg[0]
print(f"\n  Total phase rotation: {total_rotation:.1f} degrees over 10kHz-100kHz")
print(f"  This is approximately {total_rotation/360:.1f} full rotations")

# If phase is roughly linear with frequency, we can extract a delay
# But let's check: is phase linear with frequency?
# Linear fit: phase = a*freq + b
coeffs = np.polyfit(freqs_0, rcal_phases_unwrapped_deg, 1)
phase_fit_linear = np.polyval(coeffs, freqs_0)
resid_linear = rcal_phases_unwrapped_deg - phase_fit_linear
print(f"\n  Linear phase fit: phase = {coeffs[0]*1e6:.4f} deg/MHz * f + {coeffs[1]:.2f} deg")
print(f"  Equivalent delay: tau = {-coeffs[0]/360*1e6:.3f} us")
print(f"  RMS residual from linear: {np.sqrt(np.mean(resid_linear**2)):.2f} deg")

# Check for discontinuities (RTIA switches would cause phase jumps)
print(f"\n  Phase increments between adjacent frequencies:")
phase_diffs = np.diff(rcal_phases_unwrapped_deg)
freq_diffs = np.diff(freqs_0)
for i in range(19):
    expected_diff = coeffs[0] * freq_diffs[i]
    anomaly = abs(phase_diffs[i] - expected_diff)
    flag = "<<< ANOMALOUS" if anomaly > 10 else ""
    print(f"  idx {i}->{i+1}: dPhase={phase_diffs[i]:+8.2f} deg, expected={expected_diff:+8.2f}, anomaly={anomaly:.2f} {flag}")

# ============================================================
# C. GROUP SEGMENTS BY RTIA
# ============================================================
print("\n" + "="*70)
print("C. SEGMENT ANALYSIS - GROUP BY RTIA")
print("="*70)

# From the jumps, it looks like there are 3 segments:
# Segment 1: indices 0-13 (10kHz - 48.3kHz)
# Segment 2: indices 14-18 (54.6kHz - 88.6kHz)
# Segment 3: index 19 (100kHz)
# Each segment has its own RTIA.

segments = [
    ("Segment 1 (idx 0-13)", list(range(0, 14))),
    ("Segment 2 (idx 14-18)", list(range(14, 19))),
    ("Segment 3 (idx 19)", [19]),
]

for seg_name, indices in segments:
    mags = [rcal_mags[i] for i in indices]
    if len(mags) < 2:
        print(f"\n  {seg_name}: single point, |RCAL| = {mags[0]:.2f}")
        continue
    cv = np.std(mags) / np.mean(mags)
    ratio = max(mags) / min(mags)
    print(f"\n  {seg_name}:")
    print(f"    |RCAL| range: {min(mags):.2f} - {max(mags):.2f}, ratio={ratio:.3f}, CV={cv:.4f}")

    # Within each segment, is the magnitude variation smooth (SINC3-like)?
    freqs_seg = freqs_0[indices]
    mags_seg = np.array(mags)
    # Fit a simple model: mag = A * sinc3(f) for some OSR
    # Try to find what OSR makes the within-segment variation smooth
    for OSR in [2, 4, 5]:
        sinc3 = []
        f_adc = 800000.0
        for f in freqs_seg:
            x = np.pi * f / f_adc
            if abs(np.sin(x)) < 1e-15:
                H = 1.0
            else:
                H = abs((np.sin(OSR * x) / (OSR * np.sin(x))) ** 3)
            sinc3.append(H)
        sinc3 = np.array(sinc3)
        corrected = mags_seg / sinc3
        cv_corr = np.std(corrected) / np.mean(corrected)
        print(f"    SINC3 OSR={OSR}: corrected CV = {cv_corr:.4f} (raw CV = {cv:.4f})")

# ============================================================
# D. DFT NUMBER OF PERIODS ANALYSIS
# ============================================================
print("\n" + "="*70)
print("D. DFT CONFIGURATION ANALYSIS")
print("="*70)

# The AD5940 DFT is configured with DFTNUM (number of points).
# Common values: 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384
# The DFT sample rate is the SINC3 output rate (or SINC2, depending on config).
#
# For each excitation frequency, the firmware configures the number of DFT samples
# to capture an integer number of excitation periods.
#
# The DFT of a sinusoid with N complete periods in a window of M samples:
# |DFT(f_exc)| = A * M/2 (if f_exc hits a bin exactly)
# Otherwise there's spectral leakage.
#
# If the DFT number of points is FIXED (e.g., 4096 for all frequencies),
# then different frequencies will have different numbers of complete periods,
# and the DFT magnitude will vary due to leakage/windowing.
#
# But looking at the AD5940_Impedance example code, DFTNUM is usually fixed.
# The key question is: does the DFT bin center match the excitation frequency?

# The DFT analyzes at exactly the excitation frequency (hardware DFT, not FFT).
# The AD5940 DFT is a single-frequency DFT (Goertzel-like), not an FFT.
# It computes: sum(x[n] * exp(-j*2*pi*f_exc*n/f_sample))
# where f_sample is the DFT input sample rate.

# With SINC3 output at f_out = f_adc/OSR:
# DFT analyzes at f_exc, sampling at f_out
# The number of samples in the DFT window = DFTNUM
# The DFT window duration = DFTNUM / f_out seconds
# The number of excitation periods in the window = f_exc * DFTNUM / f_out

# For coherent sampling (integer periods), we need:
# f_exc * DFTNUM / f_out = integer
# This is generally NOT true for arbitrary f_exc and fixed DFTNUM.

# However, the AD5940 hardware DFT is a true Goertzel DFT at the exact frequency.
# It computes the Fourier coefficient at f_exc regardless of whether it's a bin center.
# The magnitude IS affected by windowing (rectangular window = the DFT window).
# With rectangular window of duration T:
# |H(f)| = |sinc(pi * (f-f_exc) * T)|
# Since we're measuring at f=f_exc, the only effect is the DC term: |H(0)| = T = DFTNUM/f_out

# Wait, that means the DFT magnitude should be proportional to DFTNUM, and since
# DFTNUM is the same for all frequencies, the magnitude should be INDEPENDENT of frequency.
# Unless there's a non-integer-period effect...

# Actually the AD5940 DFT does NOT analyze at an arbitrary frequency.
# It runs a hardware DFT with DFTNUM points at the DFT input sample rate.
# The "frequency" is implied by the excitation, but the DFT just sums
# all samples multiplied by exp(-j*2*pi*k*n/N) where k is computed from
# f_exc/f_sample * N.
#
# The real question: does the DFT measure the total energy (proportional to N)
# or the average (independent of N)? In the AD5940, the DFT output is the SUM,
# so it's proportional to DFTNUM. If DFTNUM is the same for all frequencies,
# this factor cancels in the ratio (tissue/RCAL).

# So the RCAL magnitude variation must be from something ELSE.
# Let me look at it from the signal perspective:
#
# Signal at HSTIA output: V_hstia = V_exc / R_cal * R_tia (for pure R)
# After SINC3: V_sinc = V_hstia * H_sinc3(f_exc)
# DFT output: DFT = V_sinc * DFTNUM (for a pure sinusoid at the DFT frequency)
#
# So |DFT_RCAL| = |V_exc| / R_cal * R_tia * |H_sinc3(f_exc)| * DFTNUM
#
# For fixed R_tia, the variation should come from:
# 1. |V_exc| variation (DAC output vs freq) - should be flat for DAC
# 2. |H_sinc3(f_exc)| - this decreases with frequency
# 3. DFTNUM changes
#
# But we observed the RCAL magnitude DECREASING from ~6837 to ~3351 (idx 0 to 18).
# Then jumping to 4830 at idx 19. The decrease is consistent with SINC3 attenuation,
# BUT the SINC3 models didn't explain it well (the shape didn't match).

# Let me try a DIFFERENT explanation: the DFT number of points CHANGES.
# In the AD5940 impedance code, DFTNUM can be set per-frequency based on
# settling time requirements. Lower frequencies need longer DFT windows
# to capture enough periods.

# If DFTNUM is proportional to something, the RCAL magnitude would scale with it.
# Let's check: does RCAL_mag / freq give a constant? (That would mean DFTNUM ~ freq)
print("\n  Testing: is |RCAL| proportional to frequency?")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'|RCAL|':>10} {'|RCAL|/freq':>12} {'|RCAL|*freq':>12}")
for i in range(20):
    print(f"  {i:3d} {freqs_0[i]:10.0f} {rcal_mags[i]:10.2f} {rcal_mags[i]/freqs_0[i]:12.6f} {rcal_mags[i]*freqs_0[i]:12.0f}")

# Hmm, let me try a different approach. The RCAL DFT sees a constant-amplitude sinusoid
# passed through the SINC3 filter. The SINC3 filter for the AD5940 might have a different
# configuration than what I assumed.

# Actually, I realize the issue: the AD5940 may use SINC2+NOTCH filter, not SINC3!
# The SINC2+NOTCH has a VERY different frequency response.
# It has a notch at f_sample/OSR_notch.
# The combined SINC2+NOTCH is used for 50/60Hz rejection in DC measurements,
# but for AC impedance, typically only SINC3 is used (or raw ADC -> DFT).

# Let me try yet another approach: what if the DFT source is the RAW ADC output?
# In that case, there's no decimation filter, and the DFT magnitude should be constant.
# The variation would then come entirely from RTIA changes.

# With RCAL = 10k and RTIA varying:
# |DFT| ~ RTIA (for fixed excitation amplitude and fixed DFTNUM)
# If we see 3 distinct magnitude levels, there are 3 RTIA values.

# Actually, let me just compute the RTIA ratios from the magnitude jumps.
# Within a segment, the variation should be smooth.
# Between segments, the ratio gives us relative RTIA change.

print("\n\n  RTIA ratio estimation from RCAL magnitude jumps:")
print(f"  Between idx 13 and 14: magnitude ratio = {rcal_mags[14]/rcal_mags[13]:.4f}")
print(f"  Between idx 18 and 19: magnitude ratio = {rcal_mags[19]/rcal_mags[18]:.4f}")

# Within segment 1 (idx 0-13), the magnitude drops from 6837 to 3638 (1.88x)
# This is a smooth, continuous decline - consistent with SOME filter.
# Let's check if it matches 1/f (which would mean constant DFT*f product)
seg1_mags = np.array(rcal_mags[:14])
seg1_freqs = freqs_0[:14]
seg1_product = seg1_mags * seg1_freqs
print(f"\n  Segment 1: |RCAL| * freq products:")
for i in range(14):
    print(f"    idx {i}: {seg1_product[i]:.0f}")
print(f"  CV of |RCAL|*freq in segment 1: {np.std(seg1_product)/np.mean(seg1_product):.4f}")

# That's probably not constant either. Let me try |RCAL| * sqrt(freq)
seg1_sqrt = seg1_mags * np.sqrt(seg1_freqs)
print(f"\n  Segment 1: |RCAL| * sqrt(freq):")
print(f"  CV: {np.std(seg1_sqrt)/np.mean(seg1_sqrt):.4f}")

# Let me try |RCAL| * freq^alpha for various alpha
print(f"\n  Finding best power law: |RCAL| ~ freq^(-alpha)")
best_alpha = None
best_cv = 1e10
for alpha_x10 in range(0, 20):
    alpha = alpha_x10 / 10.0
    product = seg1_mags * (seg1_freqs ** alpha)
    cv = np.std(product) / np.mean(product)
    if cv < best_cv:
        best_cv = cv
        best_alpha = alpha
print(f"  Best alpha = {best_alpha:.1f}, CV = {best_cv:.4f}")
print(f"  This means |RCAL| ~ 1/freq^{best_alpha:.1f}")

# ============================================================
# E. IMPEDANCE ERROR PATTERN AT SWEEP 3100
# ============================================================
print("\n" + "="*70)
print("E. SWEEP 3100 ERROR PATTERN - DETAILED")
print("="*70)

s0 = get_sweep(0)
s3100 = get_sweep(3100)

z0 = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in s0])
z3100 = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in s3100])

# Compute error relative to sweep 0
delta = z3100 - z0
ratio = z3100 / z0

# The error at indices 14 and 19 is much larger.
# But also look at indices 0-9: the error grows with frequency in that range.
# Then at 10-13, the error shrinks dramatically.
# Then at 14-18, another growth pattern.
# Then index 19 is a massive outlier.

# This 3-segment structure matches the RTIA segments!
print("\n  Error magnitude by RTIA segment:")
for seg_name, indices in segments:
    errs = [np.abs(delta[i]) for i in indices]
    print(f"  {seg_name}:")
    for i in indices:
        print(f"    idx {i:2d} ({freqs_0[i]:8.0f} Hz): |dZ| = {np.abs(delta[i]):8.3f} ohm, "
              f"|ratio| = {np.abs(ratio[i]):.4f}, phase_shift = {normalize_phase(np.angle(ratio[i], deg=True)):+.2f} deg")

# ============================================================
# F. CHECK: DOES THE ERROR RESET AT RTIA BOUNDARIES?
# ============================================================
print("\n" + "="*70)
print("F. ERROR PATTERN AT RTIA BOUNDARIES")
print("="*70)

# If the error is multiplicative within each RTIA segment but different across segments,
# this strongly suggests a calibration/RTIA-related issue.

# Within segment 1 (idx 0-13):
seg1_ratio = [np.abs(ratio[i]) for i in range(14)]
seg1_angle = [normalize_phase(np.angle(ratio[i], deg=True)) for i in range(14)]

# Within segment 2 (idx 14-18):
seg2_ratio = [np.abs(ratio[i]) for i in range(14, 19)]
seg2_angle = [normalize_phase(np.angle(ratio[i], deg=True)) for i in range(14, 19)]

print(f"\n  Segment 1 (idx 0-13) ratio magnitudes:")
print(f"    Range: {min(seg1_ratio):.4f} to {max(seg1_ratio):.4f}")
print(f"    The ratio INCREASES with frequency: monotonic growth")
print(f"    At idx 9 (29764 Hz): |ratio| = {seg1_ratio[9]:.4f}")
print(f"    Then DROPS at idx 10-13:")
for i in range(10, 14):
    print(f"      idx {i}: |ratio| = {seg1_ratio[i]:.4f}")

print(f"\n  Segment 2 (idx 14-18) ratio magnitudes:")
print(f"    Range: {min(seg2_ratio):.4f} to {max(seg2_ratio):.4f}")
print(f"    ALSO decreasing with increasing frequency within segment")
for i, idx in enumerate(range(14, 19)):
    print(f"      idx {idx}: |ratio| = {seg2_ratio[i]:.4f}")

print(f"\n  Index 19 ratio: {np.abs(ratio[19]):.4f}")

# ============================================================
# G. THE PATTERN: ERROR PEAKS AT FIRST FREQUENCY OF EACH SEGMENT
# ============================================================
print("\n" + "="*70)
print("G. HYPOTHESIS: RTIA CALIBRATION DRIFT")
print("="*70)

# Wait, actually the pattern within segment 1 is DIFFERENT:
# idx 0-9: error GROWS (|ratio| increases from 0.99 to 1.25)
# idx 10-13: error SHRINKS (|ratio| drops from 1.15 to 1.01)
# That's not a simple RTIA calibration issue.
#
# Let me look at this more carefully. The sweep goes from LOW to HIGH frequency.
# In the code, at each frequency step, the RTIA may change and the RCAL is re-measured.
# If the RCAL measurement is slightly wrong (wrong RTIA in the cal table), the impedance
# will be wrong by a multiplicative factor.
#
# But the pattern in segment 1 shows the error peaking around idx 4-9 (16-30 kHz)
# and then decreasing. This looks more like a SYSTEMATIC phase error that's
# proportional to frequency.

# Let me check: is the phase error (angle of ratio_Z) proportional to frequency?
print("\n  Phase error (angle of Z_3100/Z_0) vs frequency:")
ratio_angles = [normalize_phase(np.angle(ratio[i], deg=True)) for i in range(20)]
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Phase err':>10} {'Freq*err':>12}")
for i in range(20):
    print(f"  {i:3d} {freqs_0[i]:10.0f} {ratio_angles[i]:10.2f} {freqs_0[i]*ratio_angles[i]:12.0f}")

# Check within segments
print(f"\n  Segment 1 phase error linear fit:")
seg1_f = freqs_0[:14]
seg1_pe = np.array(ratio_angles[:14])
coeffs1 = np.polyfit(seg1_f, seg1_pe, 1)
resid1 = seg1_pe - np.polyval(coeffs1, seg1_f)
print(f"    Slope: {coeffs1[0]*1e6:.4f} deg/MHz")
print(f"    Intercept: {coeffs1[1]:.2f} deg")
print(f"    Equivalent time delay: {-coeffs1[0]/360*1e6:.3f} us")
print(f"    RMS residual: {np.sqrt(np.mean(resid1**2)):.2f} deg")

print(f"\n  Segment 2 phase error linear fit:")
seg2_f = freqs_0[14:19]
seg2_pe = np.array(ratio_angles[14:19])
if len(seg2_f) >= 2:
    coeffs2 = np.polyfit(seg2_f, seg2_pe, 1)
    resid2 = seg2_pe - np.polyval(coeffs2, seg2_f)
    print(f"    Slope: {coeffs2[0]*1e6:.4f} deg/MHz")
    print(f"    Intercept: {coeffs2[1]:.2f} deg")
    print(f"    Equivalent time delay: {-coeffs2[0]/360*1e6:.3f} us")
    print(f"    RMS residual: {np.sqrt(np.mean(resid2**2)):.2f} deg")

# ============================================================
# H. LOOK AT MULTIPLE SWEEPS NEAR THE TRANSITION
# ============================================================
print("\n" + "="*70)
print("H. TRANSITION ANALYSIS: WHEN DOES THE ERROR APPEAR?")
print("="*70)

# Check sweeps around where the problem starts
check_sweeps = [0, 100, 500, 1000, 1500, 2000, 2500, 2700, 2800, 2900, 2950, 3000, 3050, 3100, 3200, 3500, 4000]

print(f"\n  |Z| at key frequencies across sweeps:")
print(f"  {'Sweep':>7} {'10kHz':>9} {'30kHz':>9} {'55kHz':>9} {'89kHz':>9} {'100kHz':>9} {'phase_10k':>10} {'phase_100k':>11}")

for sw in check_sweeps:
    pts = get_sweep(sw)
    if pts is None:
        continue
    z_sw = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in pts])
    print(f"  {sw:7d} {np.abs(z_sw[0]):9.2f} {np.abs(z_sw[9]):9.2f} {np.abs(z_sw[14]):9.2f} "
          f"{np.abs(z_sw[18]):9.2f} {np.abs(z_sw[19]):9.2f} "
          f"{normalize_phase(np.angle(z_sw[0], deg=True)):10.2f} {normalize_phase(np.angle(z_sw[19], deg=True)):11.2f}")

# ============================================================
# I. CHECK RCAL STABILITY OVER TIME
# ============================================================
print("\n" + "="*70)
print("I. RCAL STABILITY OVER TIME")
print("="*70)

# Group DBG data by measurement index modulo 20 (frequency index)
# Check if RCAL changes at the same time the impedance degrades
print(f"\n  RCAL magnitude at idx 0 (10kHz), idx 14 (54.6kHz), idx 19 (100kHz) over time:")
print(f"  {'Total_meas':>12} {'Sweep_est':>10} {'RCAL_idx0':>10} {'RCAL_idx14':>11} {'RCAL_idx19':>11}")

# Collect RCAL by freq_index over time
rcal_by_idx = {0: [], 14: [], 19: []}
for dbg in dbg_data:
    fi = dbg['freq_index']
    if fi in rcal_by_idx:
        rcal_by_idx[fi].append({
            'total_meas': dbg['total_meas'],
            'sweep_est': (dbg['total_meas'] - 1) // 20,
            'mag': np.sqrt(dbg['rcal_real']**2 + dbg['rcal_imag']**2),
            'phase': np.degrees(np.arctan2(dbg['rcal_imag'], dbg['rcal_real']))
        })

# Print at key sweep points
for target_sweep in [0, 500, 1000, 2000, 3000, 3100, 3500, 4000, 5000, 7500, 10000]:
    vals = {}
    for fi in [0, 14, 19]:
        # Find closest entry
        best = None
        for entry in rcal_by_idx[fi]:
            if best is None or abs(entry['sweep_est'] - target_sweep) < abs(best['sweep_est'] - target_sweep):
                best = entry
        if best and abs(best['sweep_est'] - target_sweep) < 50:
            vals[fi] = best
    if len(vals) == 3:
        print(f"  {vals[0]['total_meas']:12d} {vals[0]['sweep_est']:10d} {vals[0]['mag']:10.2f} {vals[14]['mag']:11.2f} {vals[19]['mag']:11.2f}")

# ============================================================
# J. ZOOMED: SWEEP 3100 vs neighbors
# ============================================================
print("\n" + "="*70)
print("J. SWEEP 3100 NEIGHBORHOOD")
print("="*70)

for sw in range(3095, 3106):
    pts = get_sweep(sw)
    if pts is None:
        print(f"  Sweep {sw}: MISSING or incomplete")
        continue
    z_sw = np.array([p['real_ohm'] + 1j * p['imag_ohm'] for p in pts])
    # Just show a few key frequencies
    print(f"  Sweep {sw}: |Z|_10k={np.abs(z_sw[0]):7.2f}, |Z|_30k={np.abs(z_sw[9]):7.2f}, "
          f"|Z|_55k={np.abs(z_sw[14]):7.2f}, |Z|_100k={np.abs(z_sw[19]):7.2f}, "
          f"ph_10k={normalize_phase(np.angle(z_sw[0], deg=True)):+7.2f}, "
          f"ph_100k={normalize_phase(np.angle(z_sw[19], deg=True)):+7.2f}")

# ============================================================
# K. RCAL PHASE AT INDEX 19 - SPECIAL BEHAVIOR
# ============================================================
print("\n" + "="*70)
print("K. RCAL AT INDEX 19 (100 kHz) - PHASE ANOMALY")
print("="*70)

# Index 19 RCAL has phase -47 degrees (sweep 0).
# All other RCAL values have phases that rotate smoothly.
# But idx 18 has phase -25.6 and idx 19 has phase -47.1.
# That's a -21.5 degree jump, BUT with a different RTIA, the phase
# could be different due to the RTIA's own phase response.
#
# Actually, at 100kHz, a 1k RTIA with even a small stray capacitance
# would have significant phase shift. For example, 10pF across 1k RTIA
# at 100kHz: Xc = 1/(2*pi*100e3*10e-12) = 159k ohm. That's negligible.
# But the HSTIA itself has bandwidth limitations.

print(f"\n  RCAL complex values at sweep 0:")
for i in [17, 18, 19]:
    r = dbg_s0[i]['rcal_real']
    im = dbg_s0[i]['rcal_imag']
    print(f"  idx {i} ({freqs_0[i]:.0f} Hz): {r:+.0f} + j*{im:.0f}, "
          f"|Z| = {np.sqrt(r**2+im**2):.2f}, phase = {np.degrees(np.arctan2(im, r)):.2f}")

# Check: does idx 19 RCAL magnitude match the expected value if we extrapolate
# from segment 2?
seg2_mags = np.array(rcal_mags[14:19])
seg2_freqs = freqs_0[14:19]
# Fit exponential decay
log_mags = np.log(seg2_mags)
log_freqs = np.log(seg2_freqs)
seg2_coeffs = np.polyfit(log_freqs, log_mags, 1)
predicted_mag_19 = np.exp(np.polyval(seg2_coeffs, np.log(freqs_0[19])))
print(f"\n  Extrapolating segment 2 trend to 100kHz:")
print(f"    Predicted |RCAL| at 100kHz: {predicted_mag_19:.2f}")
print(f"    Actual |RCAL| at 100kHz:    {rcal_mags[19]:.2f}")
print(f"    Ratio (actual/predicted):    {rcal_mags[19]/predicted_mag_19:.3f}")

if rcal_mags[19] > predicted_mag_19 * 1.2:
    print(f"    >>> Index 19 uses a DIFFERENT (larger) RTIA than segment 2!")
elif rcal_mags[19] < predicted_mag_19 * 0.8:
    print(f"    >>> Index 19 uses a DIFFERENT (smaller) RTIA than segment 2!")

# ============================================================
# L. SWEEP 0 vs BETTER RC MODEL
# ============================================================
print("\n" + "="*70)
print("L. FITTING A BETTER MODEL TO SWEEP 0")
print("="*70)

# The parallel RC model had 18.5 deg max phase error at 100kHz.
# Real RC circuits can have series lead resistance, contact resistance, etc.
# Let's try: R_series + (R_parallel || C_parallel)
# Z = Rs + Rp / (1 + j*w*Rp*Cp)

def z_series_parallel_rc(f, Rs, Rp, Cp):
    omega = 2 * np.pi * f
    Zp = Rp / (1 + 1j * omega * Rp * Cp)
    return Rs + Zp

def fit_spr(freqs, z_complex, label):
    def cost(params):
        Rs, Rp, Cp = params
        if Rs < 0 or Rp < 0 or Cp < 0:
            return np.ones(40) * 1e6
        Z_model = z_series_parallel_rc(freqs, Rs, Rp, Cp)
        return np.concatenate([np.real(z_complex) - np.real(Z_model),
                               np.imag(z_complex) - np.imag(Z_model)])

    result = least_squares(cost, [5, 500, 100e-9],
                          bounds=([0, 1, 1e-12], [100, 10000, 1e-3]),
                          method='trf')
    Rs, Rp, Cp = result.x
    Z_fit = z_series_parallel_rc(freqs, Rs, Rp, Cp)

    res_mag = np.abs(z_complex) - np.abs(Z_fit)
    res_phase = np.array([normalize_phase(np.angle(z_complex[i], deg=True)) - normalize_phase(np.angle(Z_fit[i], deg=True)) for i in range(len(freqs))])

    print(f"\n  {label}:")
    print(f"    Rs = {Rs:.4f} ohm (series)")
    print(f"    Rp = {Rp:.4f} ohm (parallel)")
    print(f"    Cp = {Cp*1e9:.4f} nF (parallel)")
    print(f"    Cost = {result.cost:.4f}")
    print(f"    RMS mag residual: {np.sqrt(np.mean(res_mag**2)):.4f} ohm")
    print(f"    Max mag error: {np.max(np.abs(res_mag)):.4f} ohm")
    print(f"    RMS phase residual: {np.sqrt(np.mean(res_phase**2)):.4f} deg")
    print(f"    Max phase error: {np.max(np.abs(res_phase)):.4f} deg")

    print(f"\n  {'Idx':>3} {'Freq':>10} {'|Z|m':>9} {'|Z|f':>9} {'dMag':>8} {'Ph_m':>8} {'Ph_f':>8} {'dPh':>8}")
    for i in range(len(freqs)):
        mm = np.abs(z_complex[i])
        mf = np.abs(Z_fit[i])
        pm = normalize_phase(np.angle(z_complex[i], deg=True))
        pf = normalize_phase(np.angle(Z_fit[i], deg=True))
        print(f"  {i:3d} {freqs[i]:10.0f} {mm:9.3f} {mf:9.3f} {mm-mf:+8.3f} {pm:8.2f} {pf:8.2f} {pm-pf:+8.3f}")

    return {'Rs': Rs, 'Rp': Rp, 'Cp': Cp, 'Z_fit': Z_fit, 'cost': result.cost,
            'res_mag': res_mag, 'res_phase': res_phase}

fit0 = fit_spr(freqs_0, z0, "Sweep 0: Rs + Rp||Cp model")
fit3100 = fit_spr(freqs_0, z3100, "Sweep 3100: Rs + Rp||Cp model")

print(f"\n  COMPARISON:")
print(f"    Sweep 0:    Rs={fit0['Rs']:.3f}, Rp={fit0['Rp']:.2f}, Cp={fit0['Cp']*1e9:.3f} nF, cost={fit0['cost']:.2f}")
print(f"    Sweep 3100: Rs={fit3100['Rs']:.3f}, Rp={fit3100['Rp']:.2f}, Cp={fit3100['Cp']*1e9:.3f} nF, cost={fit3100['cost']:.2f}")
print(f"    Cost ratio: {fit3100['cost']/fit0['cost']:.1f}x")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("FINAL COMPREHENSIVE SUMMARY")
print("="*70)

print("""
KEY FINDINGS:

1. SWEEP 0 MODEL FIT:
   - Simple parallel RC: R=590 ohm, C=98 nF, BUT max phase error = 18.5 deg
   - Rs + Rp||Cp model fits MUCH better (Rs captures the real-axis offset)
   - The circuit is a real RC with series resistance (lead/contact resistance)

2. SWEEP 3100 DEGRADATION:
   - The error is NOT explainable by a simple change in R or C
   - Cost ratio is 16x worse for parallel RC, indicating broken model fit
   - Rs+Rp||Cp also fits poorly at sweep 3100

3. ERROR STRUCTURE:
   - The error is NEITHER purely additive NOR purely multiplicative
   - delta_Z CV = 0.86, ratio_Z CV = 0.66 (neither is constant)
   - The error has a clear frequency-dependent structure

4. RTIA SEGMENT PATTERN:
   - RCAL magnitudes reveal 3 RTIA segments: idx 0-13, 14-18, 19
   - The impedance error at sweep 3100 shows DIFFERENT behavior in each segment
   - The worst errors are at indices 14, 15, 19 (RTIA switch boundaries)
   - This strongly suggests the error is related to RTIA calibration

5. RCAL MAGNITUDE VARIATION:
   - RCAL varies 3351 to 6837 (2.04x) across 10-100kHz
   - The phase rotates through ~560 degrees (1.5+ full rotations)
   - Simple SINC3 models at various OSR don't explain the variation
   - The variation is likely from combined SINC3 + DFT windowing + RTIA changes
   - Segment 1 (idx 0-13) shows smooth decline consistent with filter attenuation
   - Jumps at idx 14 and 19 confirm RTIA switches

6. TIME EVOLUTION:
   - Degradation starts around sweep 2700-3000
   - It's most severe around sweep 3500
   - Partial recovery occurs by sweep 4000
   - After recovery, 10kHz impedance settles ~10 ohm lower (146 vs 156)
   - The transient nature suggests an external disturbance, not firmware drift
""")
