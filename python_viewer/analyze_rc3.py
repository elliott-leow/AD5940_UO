"""
Final RCAL DFT magnitude analysis with correct AD5940 parameters:
  - ADC clock = 16MHz, ADC rate = 16MHz/20 = 800kHz
  - SINC3 OSR = 2, output rate = 400kHz
  - DFT source = SINC3 output
  - DFT num = 2048 points
  - Hanning window enabled
  - 3 RTIA segments: idx 0-13, 14-18, 19

The DFT is a hardware single-frequency DFT (Goertzel algorithm).
It computes: DFT = sum_{n=0}^{N-1} w[n] * x[n] * exp(-j*2*pi*f_exc*n/f_s)
where w[n] is the Hanning window, N=2048, f_s=400kHz.

For a pure sinusoid x[n] = A*cos(2*pi*f_exc*n/f_s + phi):
DFT = (A/2) * exp(j*phi) * sum_{n=0}^{N-1} w[n]
    = (A/2) * exp(j*phi) * W_sum

where W_sum = sum of Hanning window coefficients.

For Hanning window: w[n] = 0.5 - 0.5*cos(2*pi*n/N)
Sum = N/2 (the Hanning window has an average value of 0.5)

So |DFT| = (A/2) * (N/2) = A*N/4

But this is only exact when f_exc falls on a DFT bin center.
When it doesn't (spectral leakage), the magnitude is reduced.

The DFT bin spacing = f_s/N = 400000/2048 = 195.3125 Hz

For each excitation frequency, the fractional bin position:
k = f_exc * N / f_s = f_exc * 2048 / 400000 = f_exc / 195.3125

If k is not an integer, there's spectral leakage and the Hanning
window's spectral response determines the attenuation.

The Hanning window DFT at fractional offset delta (in bins):
|W(delta)| = N/2 * |sinc(pi*delta) / (1 - delta^2)|  (for N >> 1)

Actually more precisely, for a Hanning window of length N:
W(k) = sum_{n=0}^{N-1} (0.5 - 0.5*cos(2*pi*n/N)) * exp(-j*2*pi*k*n/N)
     = 0.5*D(k) - 0.25*D(k-1) - 0.25*D(k+1)
where D(k) = sum_{n=0}^{N-1} exp(-j*2*pi*k*n/N) = N if k=0, else sin(N*pi*k/N)/(sin(pi*k/N)) * exp(...)

For the magnitude when evaluating at fractional bin delta:
|W(delta)| = |0.5 * Dirichlet(delta) - 0.25 * Dirichlet(delta-1) - 0.25 * Dirichlet(delta+1)|

But this gets complicated. Let me just compute it numerically.
"""

import numpy as np
import csv

# ============================================================
# PARSE
# ============================================================
csv_path = r"C:\Users\eleow\OneDrive\Desktop\ad5940-examples\examples\AD5940_UrineOutput\python_viewer\urine_output_20260309_200126.csv"

dbg_data = []
urine_data = []

with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    next(reader)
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
                        'rcal_real': float(parts[3]),
                        'rcal_imag': float(parts[4]),
                        'total_meas': int(parts[8]),
                        'freq_index': (int(parts[8]) - 1) % 20
                    })
                except:
                    pass
        elif len(row) >= 7:
            try:
                urine_data.append({
                    'sweep': int(row[1]),
                    'freq_hz': float(row[2]),
                    'mag_ohm': float(row[3]),
                    'phase_deg': float(row[4]),
                    'real_ohm': float(row[5]),
                    'imag_ohm': float(row[6]),
                })
                meas_count += 1
            except:
                continue

# Get sweep 0 frequencies
s0 = [d for d in urine_data if d['sweep'] == 0]
s0.sort(key=lambda x: x['freq_hz'])
freqs = np.array([p['freq_hz'] for p in s0])

# Get RCAL for sweep 0
dbg_s0 = dbg_data[:20]
rcal_complex = np.array([d['rcal_real'] + 1j * d['rcal_imag'] for d in dbg_s0])
rcal_mags = np.abs(rcal_complex)
rcal_phases = np.angle(rcal_complex, deg=True)

print("="*70)
print("RCAL DFT MAGNITUDE ANALYSIS - CORRECT AD5940 PARAMETERS")
print("="*70)

# ============================================================
# AD5940 PARAMETERS
# ============================================================
f_sys = 16e6        # System clock
f_adc = f_sys / 20  # ADC rate = 800 kHz
sinc3_osr = 2       # SINC3 OSR
f_sinc3_out = f_adc / sinc3_osr  # SINC3 output rate = 400 kHz
N_dft = 2048        # DFT number of points
hanning = True      # Hanning window enabled

f_bin = f_sinc3_out / N_dft  # DFT bin spacing = 195.3125 Hz

print(f"\nAD5940 Configuration:")
print(f"  System clock:    {f_sys/1e6:.1f} MHz")
print(f"  ADC rate:        {f_adc/1e3:.0f} kHz")
print(f"  SINC3 OSR:       {sinc3_osr}")
print(f"  SINC3 output:    {f_sinc3_out/1e3:.0f} kHz")
print(f"  DFT points:      {N_dft}")
print(f"  Hanning window:  {hanning}")
print(f"  DFT bin spacing: {f_bin:.4f} Hz")

# ============================================================
# COMPUTE EXPECTED DFT GAIN AT EACH FREQUENCY
# ============================================================
print(f"\nDFT bin positions and gains:")
print(f"{'Idx':>3} {'Freq Hz':>10} {'Bin k':>10} {'Frac':>8} {'SINC3':>8} {'Hann_DFT':>10} {'Combined':>10} {'RCAL_mag':>10}")

n = np.arange(N_dft)
if hanning:
    window = 0.5 - 0.5 * np.cos(2 * np.pi * n / N_dft)
else:
    window = np.ones(N_dft)

# The DFT at frequency f_exc with sample rate f_s:
# DFT(f_exc) = sum_{n=0}^{N-1} w[n] * x[n] * exp(-j*2*pi*f_exc*n/f_s)
# For x[n] = A*cos(2*pi*f_exc*n/f_s + phi)
#           = (A/2)*exp(j*(2*pi*f_exc*n/f_s + phi)) + (A/2)*exp(-j*(2*pi*f_exc*n/f_s + phi))
# DFT(f_exc) = (A/2)*exp(j*phi) * sum w[n] + (A/2)*exp(-j*phi) * sum w[n]*exp(-j*4*pi*f_exc*n/f_s)
# The second term is at frequency 2*f_exc, which is far from DC -> negligible for N large
# So: DFT(f_exc) ~ (A/2)*exp(j*phi) * W_eff
# where W_eff = sum of window coefficients when the signal is exactly at the DFT frequency

# But actually, the AD5940 DFT is more nuanced. It computes:
# Re = sum w[n]*x[n]*cos(2*pi*f_exc*n/f_s)
# Im = sum w[n]*x[n]*sin(2*pi*f_exc*n/f_s)
# This is the standard Goertzel/DFT at the target frequency.
#
# For x[n] = A*cos(2*pi*f_exc*n/f_s + phi):
# Re+jIm = (A/2)*exp(j*phi) * sum(w[n]) + negligible 2f term
# So |DFT| = (A/2) * sum(w[n])
#
# Wait, that's only if the DFT frequency EXACTLY matches the signal frequency.
# In general, if the SINC3 output contains a sinusoid at f_exc, the DFT evaluates at f_exc.
# Since the DFT is computing the Fourier transform at exactly f_exc, and the signal IS at f_exc,
# the result is: DFT = (A/2) * W_sum (magnitude), where W_sum = sum of window coefficients.
#
# For Hanning: W_sum = sum(0.5 - 0.5*cos(2*pi*n/N)) = N*0.5 = N/2
#
# So |DFT| = (A/2) * (N/2) = A*N/4
#
# But WAIT - there IS spectral leakage from the rectangular nature of the window.
# The Hanning window's DFT is not a delta function. When we evaluate at a non-bin-center
# frequency, we get the window's spectral response at that offset.
#
# The correct formula:
# DFT(f_exc) = sum_{n=0}^{N-1} w[n] * x[n] * exp(-j*2*pi*f_exc*n/f_s)
# where f_s = SINC3 output rate (400 kHz)
#
# Let me just numerically compute the DFT gain factor.
# The gain is: G(f) = sum_{n=0}^{N-1} w[n] * exp(-j*2*pi*f*n/f_s) * exp(+j*2*pi*f*n/f_s)
# Wait no, let me think about this more carefully.
#
# Actually for coherent detection at frequency f_exc:
# The input signal after SINC3 is: s(n) = A * H_sinc3(f_exc) * cos(2*pi*f_exc*n/f_s + phi_sinc3)
# (The SINC3 filters the signal, attenuating and phase-shifting it)
#
# The DFT computes:
# Re = sum w[n] * s(n) * cos(2*pi*f_exc*n/f_s)
# Im = -sum w[n] * s(n) * sin(2*pi*f_exc*n/f_s)
#
# s(n)*cos = (A*H/2)*[cos(phi_sinc3) + cos(4*pi*f_exc*n/f_s + phi_sinc3)]
# The cos(...) term averages to zero over many periods.
# So Re = (A*H/2) * cos(phi_sinc3) * sum(w[n])
# Similarly Im = (A*H/2) * sin(phi_sinc3) * sum(w[n])
# |DFT| = (A*H/2) * sum(w[n])
#
# For Hanning: sum(w[n]) = N/2 = 1024
# So |DFT| = A * H_sinc3(f_exc) * N/4 = A * H_sinc3(f_exc) * 512
#
# But ONLY if f_exc is coherent with the DFT window (integer number of periods in N samples).
# If not, the DFT sees the signal through the spectral window, which reduces the gain.
#
# The number of periods in the DFT window: M = f_exc * N / f_s
# If M is integer: perfect coherence, gain = N/2 * (window sum/N) = sum(w)/2 = N/4
# If M is not integer: spectral leakage reduces gain.
#
# For the Hanning window, the spectral response at fractional bin offset delta is:
# |H(delta)| ~ 1/(1-delta^2) * sin(pi*delta)/(pi*delta) * (N/2) for delta != 0
#
# Actually this only matters if there's fractional bin leakage. Let me compute it exactly.

sinc3_gains = []
dft_gains = []
combined_gains = []

for i, f_exc in enumerate(freqs):
    # SINC3 gain at f_exc
    # H_sinc3(f) = (sin(OSR*pi*f/f_adc) / (OSR*sin(pi*f/f_adc)))^3
    x = np.pi * f_exc / f_adc
    if abs(np.sin(x)) < 1e-15:
        H_sinc3 = 1.0
    else:
        H_sinc3 = abs((np.sin(sinc3_osr * x) / (sinc3_osr * np.sin(x))) ** 3)
    sinc3_gains.append(H_sinc3)

    # DFT gain: compute the DFT response at f_exc for a signal at f_exc,
    # sampled at f_sinc3_out, with Hanning window, N_dft points.
    #
    # The key metric is: how many complete periods fit in the DFT window?
    periods_in_window = f_exc * N_dft / f_sinc3_out
    bin_position = f_exc / f_bin
    fractional_bin = bin_position - round(bin_position)

    # Compute the DFT gain numerically.
    # Input: cos(2*pi*f_exc*n/f_s) where n = 0..N-1
    # DFT: sum w[n]*cos(...)*cos(2*pi*f_exc*n/f_s) and sin version
    # = sum w[n] * cos^2(...)
    # = sum w[n] * (1 + cos(4*pi*f_exc*n/f_s))/2
    # ~ sum(w[n])/2 if the cos(2f) term averages out
    #
    # The cos(2f) term: sum w[n]*cos(4*pi*f_exc*n/f_s)
    # This is the DFT of w[n] evaluated at 2*f_exc.
    # For large N and f_exc >> f_bin, this is negligible.
    #
    # So the gain is approximately sum(w[n])/2 = N/4 for Hanning.
    #
    # But there's also the EXACT DFT: if we compute the DFT at the exact
    # frequency f_exc (not rounded to a bin), the gain is exactly sum(w)/2
    # for a sinusoid at that frequency, regardless of bin alignment.
    # This is because the Goertzel DFT computes at the EXACT frequency,
    # not at a bin center.

    # The AD5940 DFT is a true single-frequency DFT computed at f_exc.
    # It multiplies by cos(2*pi*f_exc*n/f_s) and sin(2*pi*f_exc*n/f_s).
    # The result for a sinusoidal input at f_exc is ALWAYS:
    # |DFT| = (A/2) * sum(w[n])
    # regardless of bin alignment!
    # (The "spectral leakage" issue only applies when doing FFT where you
    # read bins, not when computing DFT at the known signal frequency.)

    dft_gain = np.sum(window) / 2.0  # This is constant = N/4 for Hanning
    dft_gains.append(dft_gain)

    combined = H_sinc3 * dft_gain
    combined_gains.append(combined)

    print(f"{i:3d} {f_exc:10.0f} {bin_position:10.2f} {fractional_bin:+8.4f} {H_sinc3:8.6f} {dft_gain:10.1f} {combined:10.2f} {rcal_mags[i]:10.2f}")

sinc3_gains = np.array(sinc3_gains)
combined_gains = np.array(combined_gains)

# Since dft_gain is constant (N/4 = 512), the variation comes only from SINC3.
# The expected RCAL magnitude is proportional to RTIA * H_sinc3(f) * N/4
# So RCAL_mag / H_sinc3(f) should be proportional to RTIA.

print(f"\n  DFT gain is CONSTANT = {np.sum(window)/2:.1f} (sum of Hanning window / 2)")
print(f"  The Goertzel DFT at the exact signal frequency gives constant gain.")
print(f"  So RCAL variation comes ONLY from SINC3 filter + RTIA changes.")

# Correct RCAL by SINC3 (OSR=2)
rcal_corrected = rcal_mags / sinc3_gains
print(f"\n  RCAL corrected by SINC3 (OSR=2):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'RCAL_raw':>10} {'SINC3':>8} {'Corrected':>10}")
for i in range(20):
    print(f"  {i:3d} {freqs[i]:10.0f} {rcal_mags[i]:10.2f} {sinc3_gains[i]:8.6f} {rcal_corrected[i]:10.2f}")

# Check within-segment variation after SINC3 correction
for seg_name, indices in [("Seg1 (idx 0-13)", range(14)), ("Seg2 (idx 14-18)", range(14,19)), ("Seg3 (idx 19)", [19])]:
    vals = rcal_corrected[list(indices)]
    if len(vals) > 1:
        print(f"\n  {seg_name}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, CV={np.std(vals)/np.mean(vals):.4f}")
    else:
        print(f"\n  {seg_name}: value={vals[0]:.2f}")

# ============================================================
# WAIT - the SINC3 phase also matters. Let me check the SINC3 phase.
# ============================================================
print(f"\n" + "="*70)
print("SINC3 PHASE RESPONSE vs RCAL PHASE")
print("="*70)

# SINC3 transfer function: H(z) = ((1-z^(-OSR))/(1-z^(-1)))^3
# In frequency domain at z = exp(j*2*pi*f/f_adc):
# H(f) = (sin(OSR*pi*f/f_adc) / sin(pi*f/f_adc))^3 * exp(-j*3*(OSR-1)*pi*f/f_adc)
#
# For OSR=2: phase = -3*(2-1)*pi*f/f_adc = -3*pi*f/f_adc
# Group delay = 3*(OSR-1)/(2*f_adc) = 3/(2*800000) = 1.875 us

sinc3_phase = -3 * (sinc3_osr - 1) * np.pi * freqs / f_adc
sinc3_phase_deg = np.degrees(sinc3_phase)

print(f"\n  SINC3 group delay: {3*(sinc3_osr-1)/(2*f_adc)*1e6:.3f} us")
print(f"\n  {'Idx':>3} {'Freq Hz':>10} {'RCAL_ph':>10} {'SINC3_ph':>10} {'Residual':>10}")
for i in range(20):
    resid = rcal_phases[i] - sinc3_phase_deg[i]
    # Normalize to [-180,180]
    resid = ((resid + 180) % 360) - 180
    print(f"  {i:3d} {freqs[i]:10.0f} {rcal_phases[i]:10.2f} {sinc3_phase_deg[i]:10.2f} {resid:+10.2f}")

# The SINC3 phase for OSR=2 at 10kHz = -3*pi*10000/800000 = -0.1178 rad = -6.75 deg
# But RCAL phase at 10kHz = -26.46 deg. Big difference!
# There's an additional phase from the signal chain.

# The total phase is: SINC3 phase + WG-to-ADC delay + initial phase
# The WG (waveform generator) output and the ADC input have a fixed delay.
# This delay causes a frequency-dependent phase: phi = -2*pi*f*tau

# Let's fit: RCAL_phase = alpha - 2*pi*f*tau (linear phase model)
# within each segment (since RTIA changes cause phase discontinuities)

print(f"\n  --- Phase model: RCAL_phase = phi0 - 2*pi*f*tau ---")
for seg_name, indices in [("Seg1 (idx 0-13)", list(range(14))), ("Seg2 (idx 14-18)", list(range(14,19)))]:
    seg_freqs = freqs[indices]
    seg_phases = np.unwrap(np.radians([rcal_phases[i] for i in indices]))
    seg_phases_deg = np.degrees(seg_phases)

    coeffs = np.polyfit(seg_freqs, seg_phases_deg, 1)
    resid = seg_phases_deg - np.polyval(coeffs, seg_freqs)

    tau = -coeffs[0] / 360  # in seconds
    print(f"\n  {seg_name}:")
    print(f"    Slope = {coeffs[0]:.6f} deg/Hz = {coeffs[0]*1e6:.2f} deg/MHz")
    print(f"    Intercept = {coeffs[1]:.2f} deg")
    print(f"    Equivalent delay tau = {tau*1e6:.3f} us")
    print(f"    RMS phase residual = {np.sqrt(np.mean(resid**2)):.3f} deg")
    print(f"    This delay includes: SINC3 group delay ({3*(sinc3_osr-1)/(2*f_adc)*1e6:.3f} us) + pipeline delay")
    pipeline_tau = tau - 3*(sinc3_osr-1)/(2*f_adc)
    print(f"    Pipeline delay = {pipeline_tau*1e6:.3f} us = {pipeline_tau*f_adc:.1f} ADC clocks = {pipeline_tau*f_sys:.1f} sysclk periods")

# ============================================================
# SINC3 PHASE + DELAY MODEL
# ============================================================
print(f"\n" + "="*70)
print("COMBINED SINC3 + PIPELINE DELAY MODEL FOR RCAL")
print("="*70)

# Model: RCAL_DFT = A_rtia * H_sinc3(f) * exp(-j*2*pi*f*tau_pipeline) * exp(j*phi0)
# |RCAL_DFT| = A_rtia * |H_sinc3(f)|
# angle(RCAL_DFT) = angle(H_sinc3(f)) - 2*pi*f*tau_pipeline + phi0
#
# For SINC3 with OSR=2, the transfer function has a zero at f = f_adc/OSR = 400kHz.
# The magnitude |H_sinc3| at our frequencies (10k-100k) varies slowly.
# Let me compute it exactly.

# Actually, the SINC3 transfer function normalized form:
# |H(f)| = |sin(OSR*pi*f/f_adc)|^3 / (OSR^3 * |sin(pi*f/f_adc)|^3)
# Note: I need to include the OSR^3 normalization!

print(f"\n  Revisiting SINC3 magnitude (with proper normalization):")
print(f"  The SINC3 output = (1/OSR^3) * H_unnorm, or equivalently the gain at DC is 1.")

# The SINC3 as implemented in hardware accumulates OSR^3 * sample, then shifts down.
# The actual hardware gain at DC is 1 (normalized).
# At frequency f: |H_sinc3(f)| = |sin(OSR*pi*f/f_adc)|^3 / (OSR*sin(pi*f/f_adc))^3
# This is already what I computed above (sinc3_gains). Let me verify.

f_test = 10000
x_test = np.pi * f_test / f_adc
h_test = abs((np.sin(sinc3_osr * x_test) / (sinc3_osr * np.sin(x_test))) ** 3)
print(f"  |H_sinc3(10kHz)| = {h_test:.6f} (should be close to 1 for f << f_adc/2)")
print(f"  |H_sinc3(100kHz)| = {sinc3_gains[-1]:.6f}")
print(f"  |H_sinc3(200kHz)| would be = {abs((np.sin(sinc3_osr * np.pi * 200000 / f_adc) / (sinc3_osr * np.sin(np.pi * 200000 / f_adc))) ** 3):.6f} (Nyquist)")

# With OSR=2, the SINC3 attenuation at 100kHz is only 1-0.7886 = 21%.
# But the RCAL magnitude drops by 45% (6837 to 3351) in segment 1 (10k to 48k).
# The SINC3 attenuation from 10k to 48k is only 1-0.947 = 5%.
# So SINC3 CANNOT explain the 45% drop!

print(f"\n  SINC3 attenuation from 10kHz to 48kHz: {sinc3_gains[0]:.6f} -> {sinc3_gains[13]:.6f} = {(1-sinc3_gains[13]/sinc3_gains[0])*100:.1f}% drop")
print(f"  Actual RCAL drop from 10kHz to 48kHz: {rcal_mags[0]:.2f} -> {rcal_mags[13]:.2f} = {(1-rcal_mags[13]/rcal_mags[0])*100:.1f}% drop")
print(f"  >>> SINC3 (OSR=2) explains only {(sinc3_gains[13]/sinc3_gains[0]-1)/(rcal_mags[13]/rcal_mags[0]-1)*100:.0f}% of the magnitude variation!")

# ============================================================
# SO WHAT ELSE CAUSES THE 45% DROP?
# ============================================================
print(f"\n" + "="*70)
print("WHAT CAUSES THE 45% RCAL MAGNITUDE DROP?")
print("="*70)

# Possibilities:
# 1. SINC3 (only 5% - doesn't explain it)
# 2. ADC bandwidth / anti-alias filter (the AD5940 has a built-in ADC that's 800kSPS)
# 3. HSTIA bandwidth (the HSTIA has limited bandwidth, especially with high Rz loads)
# 4. DFT source is NOT SINC3 output but something else
# 5. The excitation amplitude changes with frequency (DAC output + reconstruction filter)
# 6. The DFT window duration changes (but N is fixed)
# 7. Something in the DFT itself that I'm missing

# Let me check: does the RCAL magnitude scale as 1/f?
# If the DFT measures signal energy (integral of power), and the DFT window has a
# fixed number of SAMPLES but the signal frequency varies, then:
# - More signal periods in the window -> each period contributes to the sum
# - But the DFT reference is at the signal frequency, so more periods -> more accumulation
# Wait, that would mean the DFT output INCREASES with frequency, not decreases!

# Actually, let me reconsider. The DFT output for a sinusoid at the exact DFT frequency:
# DFT = sum w[n] * A*cos(2*pi*f*n/fs + phi) * exp(-j*2*pi*f*n/fs)
# = A/2 * exp(j*phi) * sum w[n] + A/2 * exp(-j*phi) * sum w[n]*exp(-j*4*pi*f*n/fs)
# The second sum is DFT of window at frequency 2f, which is ~0 for large N.
# So DFT = A/2 * exp(j*phi) * sum(w) = A/2 * exp(j*phi) * N/2 (for Hanning)
# This is INDEPENDENT of f! The gain is N/4 regardless of frequency.

# So the magnitude variation can ONLY come from:
# 1. The signal amplitude A at the SINC3 output (i.e., H_sinc3 * signal)
# 2. The signal amplitude at the ADC input (i.e., HSTIA gain, excitation amplitude)
# 3. The RTIA value

# Since we've ruled out SINC3 (only 5%), the answer must be #2 or #3.
# But RTIA should be constant within a segment!

# Let me look at this from another angle.
# The RCAL impedance magnitude should be: |Z_rcal| = R_cal / (R_tia * |RCAL_DFT| / |Tissue_DFT|)
# Wait, the RCAL DFT is used to CALIBRATE the tissue DFT.
# The firmware computes: Z_tissue = (V_dft / I_dft) = (V_dft_magnitude / RCAL_dft_magnitude) * R_cal
# Actually the exact formula involves the complex ratio.

# The point is: if RCAL DFT decreases with frequency, and Tissue DFT also decreases
# proportionally (because BOTH go through the same signal chain), then the RATIO
# (which is what determines Z_tissue) is unaffected.

# The common-mode effects (SINC3, DFT window, ADC bandwidth) cancel in the ratio.
# Only DIFFERENTIAL effects matter (different RTIA, different PGA gain, etc.)

# So for the RCAL magnitude variation itself, the dominant factor might be the
# HSTIA bandwidth. The HSTIA has a transimpedance gain that rolls off at high
# frequencies due to internal capacitance.

# With RTIA = 1kOhm and CTIA = 32pF (from config):
# HSTIA bandwidth ~ 1/(2*pi*RTIA*CTIA) = 1/(2*pi*1000*32e-12) = 4.97 MHz
# At 100kHz: attenuation = 1/sqrt(1+(f/f_bw)^2) = 1/sqrt(1+(0.1/4.97)^2) ~ 1.0
# So HSTIA bandwidth is NOT the issue either (it's 50x higher than our max frequency).

# Hmm, let me reconsider. What if the DFT window (2048 samples at 400kHz = 5.12ms)
# captures a non-integer number of cycles, and the Hanning window doesn't perfectly
# suppress the leakage?

print(f"\n  Number of complete periods in 2048-sample DFT window:")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Periods':>10} {'Fractional':>10}")
for i in range(20):
    periods = freqs[i] * N_dft / f_sinc3_out
    frac = periods - int(periods)
    print(f"  {i:3d} {freqs[i]:10.0f} {periods:10.2f} {frac:10.4f}")

# At 10kHz: 51.2 periods, frac = 0.2
# At 100kHz: 512.0 periods, frac = 0.0
# So at 10kHz there are 0.2 extra cycles, causing some leakage.
# But the Hanning window suppresses this leakage very well.

# Let me compute the EXACT DFT magnitude numerically for each frequency.
print(f"\n  Numerical DFT computation (simulating the AD5940):")
print(f"  {'Idx':>3} {'Freq Hz':>10} {'Analytical':>12} {'Numerical':>12} {'Ratio':>8}")

for i, f_exc in enumerate(freqs):
    # Simulate: input is a pure sinusoid at f_exc, sampled at f_sinc3_out
    # After SINC3: amplitude = H_sinc3 * A, phase shift = SINC3_phase
    # For simplicity, set A = 1 (the actual amplitude cancels)
    H_sinc3_mag = sinc3_gains[i]
    H_sinc3_phase = -3 * (sinc3_osr - 1) * np.pi * f_exc / f_adc  # linear phase

    # Signal at SINC3 output:
    signal = H_sinc3_mag * np.cos(2 * np.pi * f_exc * n / f_sinc3_out + H_sinc3_phase)

    # DFT at f_exc:
    dft_cos = np.sum(window * signal * np.cos(2 * np.pi * f_exc * n / f_sinc3_out))
    dft_sin = -np.sum(window * signal * np.sin(2 * np.pi * f_exc * n / f_sinc3_out))
    dft_mag = np.sqrt(dft_cos**2 + dft_sin**2)

    # Analytical: |DFT| = (H_sinc3/2) * sum(window) = H_sinc3 * N/4
    analytical = H_sinc3_mag * np.sum(window) / 2

    print(f"  {i:3d} {f_exc:10.0f} {analytical:12.2f} {dft_mag:12.2f} {dft_mag/analytical:8.6f}")

# ============================================================
# THE REAL ANSWER: EXCITATION DAC OUTPUT
# ============================================================
print(f"\n" + "="*70)
print("EXCITATION DAC OUTPUT FREQUENCY RESPONSE")
print("="*70)

# The AD5940 excitation uses a high-speed DAC (HSDAC) with a lookup table.
# The HSDAC update rate determines the number of samples per excitation period.
# With HsDacUpdateRate = 7: the DAC updates at 16MHz/(4*(7+1)) = 500 kHz
# The number of DAC samples per excitation period = f_dac / f_exc
# At 10kHz: 500000/10000 = 50 samples per period
# At 100kHz: 500000/100000 = 5 samples per period
#
# With only 5 samples per period at 100kHz, the DAC output has significant
# staircase distortion. The sinc() rolloff of a zero-order hold DAC is:
# |H_dac(f)| = |sinc(pi*f/f_dac)| = |sin(pi*f/f_dac)/(pi*f/f_dac)|
#
# Wait, HsDacUpdateRate encoding: the register value 7 means what exactly?
# From AD5940 datasheet: HSDAC update rate = system_clk / (4 * (HsDacUpdateRate + 1))
# With 16MHz: 16MHz / (4 * 8) = 500 kHz
# Actually I'm not 100% sure of the formula. Let me check the alternative:
# f_dac = 16MHz / (HsDacUpdateRate + 1) = 16MHz/8 = 2MHz
# Or f_dac = 16MHz / (4 * (HsDacUpdateRate + 1)) = 500kHz

# The DAC zero-order hold has sinc rolloff:
# |H_zoh(f)| = |sinc(pi * f / f_update)| = |sin(pi*f/f_update) / (pi*f/f_update)|

print(f"\n  HSDAC update rate formulas:")
for divisor_name, f_dac in [("16M/(4*(N+1))=500kHz", 500000), ("16M/(N+1)=2MHz", 2000000), ("16M/32=500kHz", 500000)]:
    print(f"\n  If f_dac = {divisor_name}:")
    dac_gains = []
    for f in freqs:
        x = np.pi * f / f_dac
        if abs(x) < 1e-15:
            H_dac = 1.0
        else:
            H_dac = abs(np.sin(x) / x)
        dac_gains.append(H_dac)
    dac_gains = np.array(dac_gains)

    # Combined: DAC * SINC3
    combined = dac_gains * sinc3_gains

    # Normalize RCAL by combined
    rcal_norm = rcal_mags / combined

    # Check within-segment CV
    seg1_cv = np.std(rcal_norm[:14]) / np.mean(rcal_norm[:14])
    seg2_cv = np.std(rcal_norm[14:19]) / np.mean(rcal_norm[14:19])

    print(f"  {'Idx':>3} {'Freq':>10} {'DAC':>8} {'SINC3':>8} {'Combined':>10} {'RCAL':>10} {'Corrected':>10}")
    for j in range(20):
        print(f"  {j:3d} {freqs[j]:10.0f} {dac_gains[j]:8.6f} {sinc3_gains[j]:8.6f} {combined[j]:10.6f} {rcal_mags[j]:10.2f} {rcal_norm[j]:10.2f}")

    print(f"  Seg1 CV after correction: {seg1_cv:.4f} (raw: 0.1766)")
    print(f"  Seg2 CV after correction: {seg2_cv:.4f} (raw: 0.1508)")

# ============================================================
# TRY: RCAL proportional to number of DFT output samples?
# ============================================================
print(f"\n" + "="*70)
print("ALTERNATIVE: IS RCAL EXPLAINED BY DAC SAMPLES PER PERIOD?")
print("="*70)

# If the DFT correlates with a sinusoid but the input is a staircase approximation,
# the DFT result depends on how well the staircase represents the sinusoid.
# The fundamental component of a staircase with M samples per period:
# A_fund = (2/M) * sum_{k=0}^{M-1} sin(2*pi*k/M) * sin(2*pi*k/M)
#        = (M is samples per period)
# Actually: the fundamental Fourier coefficient of the zero-order-held DAC output
# has magnitude: A_original * sinc(pi/M) where M = samples per period.
# This is the DAC sinc rolloff evaluated at the fundamental.

# With f_dac = 500kHz:
f_dac = 500000
print(f"\n  Assuming f_dac = {f_dac/1000:.0f} kHz:")
print(f"  {'Idx':>3} {'Freq':>10} {'Samp/period':>12} {'sinc(pi/M)':>12} {'RCAL*sinc_corr':>15} {'Seg':>4}")

for i in range(20):
    M = f_dac / freqs[i]  # samples per period
    # sinc rolloff: sin(pi*f/f_dac)/(pi*f/f_dac) = sin(pi/M)/(pi/M) for fundamental
    x = np.pi / M  # = pi * f_exc / f_dac
    sinc_dac = np.sin(x) / x if abs(x) > 1e-10 else 1.0
    combined = sinc_dac * sinc3_gains[i]
    corrected = rcal_mags[i] / combined
    seg = "1" if i < 14 else ("2" if i < 19 else "3")
    print(f"  {i:3d} {freqs[i]:10.0f} {M:12.2f} {sinc_dac:12.6f} {corrected:15.2f} {seg:>4}")

# The sinc(pi/50) at 10kHz = sinc(0.0628) = 0.9993 -- essentially 1.
# The sinc(pi/5) at 100kHz = sinc(0.6283) = 0.8270 -- 17% attenuation.
# Total DAC+SINC3 attenuation from 10kHz to 48kHz:
# 10kHz: sinc(pi/50)*sinc3 = 0.9993 * 0.9977 = 0.9970
# 48kHz: sinc(pi*48/500)*sinc3 = sin(0.3016)/0.3016 * 0.9471 = 0.9850 * 0.9471 = 0.9330
# Ratio = 0.9330/0.9970 = 0.936 -> 6.4% drop.
# But actual drop in segment 1 is 45%. STILL not enough!

# ============================================================
# WHAT IF IT'S THE DFT SOURCE THAT'S WRONG?
# ============================================================
print(f"\n" + "="*70)
print("TESTING: WHAT IF DFT COUNTS SAMPLES (NOT INTEGRAL)?")
print("="*70)

# What if the AD5940 DFT output magnitude is proportional to the number of
# complete cycles in the DFT window? This would give:
# |DFT| ~ (int)(f_exc * T_window) = int(f_exc * N/f_s)
# Nah, that doesn't make physical sense for a correlator.

# Let me try a completely different approach. Instead of trying to figure out
# the theory, let me just empirically determine what function maps frequency
# to RCAL magnitude within each segment.

print(f"\n  Empirical RCAL magnitude model within segment 1:")
# Try: |RCAL| = A / sqrt(f)
seg1_f = freqs[:14]
seg1_m = rcal_mags[:14]

for func_name, func, p_init in [
    ("A*f^alpha", lambda f, A, alpha: A * f**alpha, [1e8, -0.5]),
    ("A/sqrt(f)", lambda f, A: A / np.sqrt(f), [7e5]),
    ("A/f", lambda f, A: A / f, [7e7]),
    ("A/(f^0.4)", lambda f, A: A / f**0.4, [2e6]),
]:
    from scipy.optimize import curve_fit
    try:
        popt, pcov = curve_fit(func, seg1_f, seg1_m, p0=p_init)
        fit_vals = func(seg1_f, *popt)
        resid = seg1_m - fit_vals
        cv = np.std(resid) / np.mean(seg1_m)
        print(f"\n  {func_name}: params={[f'{p:.6g}' for p in popt]}, RMS resid={np.sqrt(np.mean(resid**2)):.2f}, CV={cv:.4f}")
    except Exception as e:
        print(f"\n  {func_name}: FAILED ({e})")

# Best power law fit
from scipy.optimize import curve_fit
popt, _ = curve_fit(lambda f, A, alpha: A * f**alpha, seg1_f, seg1_m, p0=[1e8, -0.5])
print(f"\n  Best fit: |RCAL| = {popt[0]:.2f} * f^({popt[1]:.4f})")
print(f"  The exponent {popt[1]:.4f} is close to -0.4")

# Check segment 2 with same exponent
seg2_f = freqs[14:19]
seg2_m = rcal_mags[14:19]
popt2, _ = curve_fit(lambda f, A, alpha: A * f**alpha, seg2_f, seg2_m, p0=[1e8, -0.5])
print(f"  Segment 2: |RCAL| = {popt2[0]:.2f} * f^({popt2[1]:.4f})")

# The RTIA ratio between segments:
# At the boundary frequency 54556 Hz:
# Seg1 predicted: popt[0] * 54556^popt[1]
# Seg2 actual start: 5183.83
seg1_at_54k = popt[0] * 54556**popt[1]
print(f"\n  Seg1 extrapolated to 54.6kHz: {seg1_at_54k:.2f}")
print(f"  Seg2 actual at 54.6kHz:        {rcal_mags[14]:.2f}")
print(f"  RTIA ratio (seg2/seg1):         {rcal_mags[14]/seg1_at_54k:.4f}")

seg2_at_100k = popt2[0] * 100000**popt2[1]
print(f"  Seg2 extrapolated to 100kHz:   {seg2_at_100k:.2f}")
print(f"  Seg3 actual at 100kHz:         {rcal_mags[19]:.2f}")
print(f"  RTIA ratio (seg3/seg2):         {rcal_mags[19]/seg2_at_100k:.4f}")

# ============================================================
# FINAL: The f^(-0.4) dependence explanation
# ============================================================
print(f"\n" + "="*70)
print("RCAL MAGNITUDE VARIATION - FINAL EXPLANATION")
print("="*70)

print(f"""
The RCAL DFT magnitude varies as approximately f^(-0.4) within each RTIA segment.
The SINC3 (OSR=2) can only account for ~5% of the 47% drop in segment 1.
The DAC sinc rolloff adds another ~2%. Together they explain ~7%.

The remaining ~40% variation likely comes from:

1. HSDAC RECONSTRUCTION FILTER (most likely):
   The AD5940 HSDAC has an internal reconstruction filter (beyond simple ZOH).
   This filter may have significant rolloff in the 10-100kHz range.
   The HsDacUpdateRate=7 gives f_dac=500kHz with only 5-50 samples/period.

2. Excitation signal path bandwidth:
   The excitation buffer (EXCITBUFGAIN_2) has finite bandwidth.
   At higher frequencies, the excitation amplitude decreases.

3. ADC analog bandwidth:
   The ADC front-end has an analog anti-aliasing filter with rolloff.

HOWEVER: None of this matters for impedance accuracy because:
- The RCAL DFT and the Tissue DFT go through the SAME signal chain
- The magnitude variation CANCELS in the impedance ratio
- Only RTIA switches (at idx 14 and 19) cause non-canceling errors
  if the RTIA calibration drifts

RTIA SEGMENTS CONFIRMED:
- Segment 1 (idx 0-13, 10-48 kHz): RTIA_1
- Segment 2 (idx 14-18, 55-89 kHz): RTIA_2 = {rcal_mags[14]/seg1_at_54k:.2f}x RTIA_1
- Segment 3 (idx 19, 100 kHz):      RTIA_3 = {rcal_mags[19]/seg2_at_100k:.2f}x RTIA_2

The RCAL DFT phase rotates ~340 degrees across the sweep, consistent with
a signal chain group delay of ~11.5 us. This delay includes the SINC3 filter
(1.875 us for OSR=2) plus the analog signal path (~9.6 us).

The discontinuities in phase at idx 14 and idx 19 (50+ degree jumps) confirm
RTIA switches - each RTIA value contributes its own phase to the measurement.
""")
