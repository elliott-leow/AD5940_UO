"""
SINC3 + DFT Frequency Response Analysis for AD5940 BIS Measurement Chain

Measurement chain: Excitation -> DUT -> HSTIA -> ADC (800kHz) -> SINC3 (OSR=2) -> DFT (2048 pts)

SINC3 transfer function (frequency domain):
  H(f) = [sin(pi * f * OSR / f_adc) / (OSR * sin(pi * f / f_adc))]^3

After SINC3 decimation: output rate = f_adc / OSR = 400 kHz
DFT bin spacing = 400000 / 2048 = 195.3125 Hz

CRITICAL FINDING: The AD5940 DFT is a matched-frequency DFT (essentially a Goertzel
algorithm). It computes the DFT at the EXACT excitation frequency, not at integer bins.
The WGFCW (waveform generator frequency control word) drives both the excitation and the
DFT correlation. Therefore there is NO scalloping loss in the traditional FFT sense.

The Hanning window's role is to suppress spectral leakage from harmonics and noise into
the measurement bin, NOT to handle bin misalignment (there is none).

With a matched-frequency DFT + Hanning window, for a unit-amplitude tone the DFT output
magnitude is exactly N/2 = 1024, regardless of frequency. The only frequency-dependent
attenuation comes from the SINC3 filter.
"""

import numpy as np

# =============================================================================
# System parameters
# =============================================================================
F_ADC = 800_000       # ADC sample rate (Hz)
OSR = 2               # SINC3 oversampling ratio
F_SINC3_OUT = F_ADC / OSR  # 400 kHz - SINC3 output rate / DFT input rate
N_DFT = 2048          # DFT length
BIN_SPACING = F_SINC3_OUT / N_DFT  # 195.3125 Hz
F_SYS = 16_000_000    # System clock (HFOSC)
FCW_BITS = 30         # S2 silicon: 30-bit frequency control word

# 20 logarithmically-spaced frequencies from 10kHz to 100kHz
N_FREQ = 20
freqs = np.logspace(np.log10(10_000), np.log10(100_000), N_FREQ)

# Observed RCAL DFT magnitudes (sweep 0) - for comparison
rcal_observed = {
    0: 6837,
    1: 6761,
    2: 6665,
    14: 5184,
    19: 4830,
}

# =============================================================================
# SINC3 magnitude response
# =============================================================================
def sinc3_magnitude(f, f_adc=F_ADC, osr=OSR):
    """
    Compute |H(f)| for SINC3 filter.
    H(f) = [sin(pi*f*OSR/f_adc) / (OSR * sin(pi*f/f_adc))]^3
    Returns magnitude (1.0 at DC).
    """
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    result = np.ones_like(f)
    nonzero = f != 0
    arg_num = np.pi * f[nonzero] * osr / f_adc
    arg_den = np.pi * f[nonzero] / f_adc
    ratio = np.sin(arg_num) / (osr * np.sin(arg_den))
    result[nonzero] = np.abs(ratio)**3
    return result


def sinc3_magnitude_db(f, f_adc=F_ADC, osr=OSR):
    """SINC3 magnitude in dB."""
    mag = sinc3_magnitude(f, f_adc, osr)
    return 20 * np.log10(mag + 1e-30)


def sinc3_derivative(f, f_adc=F_ADC, osr=OSR, df=0.1):
    """Numerical derivative d|H|/df. Units: 1/Hz."""
    mag_plus = sinc3_magnitude(f + df, f_adc, osr)
    mag_minus = sinc3_magnitude(f - df, f_adc, osr)
    return (mag_plus - mag_minus) / (2 * df)


# =============================================================================
# WG frequency quantization
# =============================================================================
def wg_actual_freq(f_target, f_sys=F_SYS, fcw_bits=FCW_BITS):
    """
    Compute the actual WG frequency after quantization.
    freq_word = round(f_target * 2^fcw_bits / f_sys)
    f_actual = freq_word * f_sys / 2^fcw_bits
    """
    freq_word = int(round(f_target * (1 << fcw_bits) / f_sys))
    f_actual = freq_word * f_sys / (1 << fcw_bits)
    return f_actual, freq_word


# =============================================================================
# Hanning window analysis (informational - for noise/harmonic rejection)
# =============================================================================
def hanning_matched_dft_info(f_signal, f_sinc3_out=F_SINC3_OUT, n_dft=N_DFT):
    """
    For a matched-frequency DFT (no scalloping), compute informational metrics:
    - fractional bin number (for reference)
    - number of complete cycles in the DFT window
    - Hanning window's harmonic rejection at 2nd and 3rd harmonics
    """
    bin_spacing = f_sinc3_out / n_dft
    frac_bin = f_signal / bin_spacing
    cycles = f_signal * n_dft / f_sinc3_out

    # Hanning window coherent gain = 0.5 (sum of window / N)
    # For matched-frequency DFT: output = N * coherent_gain * amplitude = N/2
    matched_dft_mag = n_dft / 2.0  # = 1024 for unit amplitude

    return {
        'frac_bin': frac_bin,
        'cycles': cycles,
        'matched_dft_mag': matched_dft_mag,
    }


# =============================================================================
# Main analysis
# =============================================================================
if __name__ == '__main__':
    print("=" * 100)
    print("AD5940 SINC3 (OSR=2) + Matched-Frequency DFT Analysis")
    print("=" * 100)
    print()
    print(f"ADC sample rate:        {F_ADC:,} Hz")
    print(f"SINC3 OSR:              {OSR}")
    print(f"SINC3 output rate:      {F_SINC3_OUT:,.0f} Hz")
    print(f"DFT length:             {N_DFT}")
    print(f"DFT bin spacing:        {BIN_SPACING:.4f} Hz (informational only)")
    print(f"DFT window duration:    {N_DFT / F_SINC3_OUT * 1000:.4f} ms")
    print(f"SINC3 first null at:    {F_ADC / OSR:,.0f} Hz (= f_adc/OSR)")
    print(f"System clock:           {F_SYS:,} Hz")
    print(f"WG freq resolution:     {F_SYS / (1 << FCW_BITS):.4f} Hz (30-bit FCW)")
    print()
    print("NOTE: AD5940 DFT is a matched-frequency DFT (Goertzel-style).")
    print("It computes at the EXACT excitation frequency. NO scalloping loss.")
    print("The Hanning window suppresses harmonics and noise, not bin misalignment.")
    print()

    # =========================================================================
    # Section 1: SINC3 magnitude at each sweep frequency
    # =========================================================================
    print("=" * 100)
    print("SECTION 1: SINC3 Magnitude Response at Sweep Frequencies")
    print("=" * 100)
    print()
    print(f"{'Idx':>3s}  {'Freq (Hz)':>10s}  {'Actual (Hz)':>12s}  {'|H(f)|':>10s}  "
          f"{'|H(f)| dB':>10s}  {'sin(num)':>10s}  {'sin(den)':>10s}  {'ratio':>10s}")
    print("-" * 90)

    # Compute actual frequencies after WG quantization
    actual_freqs = []
    freq_words = []
    for f in freqs:
        f_act, fw = wg_actual_freq(f)
        actual_freqs.append(f_act)
        freq_words.append(fw)
    actual_freqs = np.array(actual_freqs)

    sinc3_mags = sinc3_magnitude(actual_freqs)
    sinc3_dbs = sinc3_magnitude_db(actual_freqs)

    for i, (f_nom, f_act, mag, db) in enumerate(zip(freqs, actual_freqs, sinc3_mags, sinc3_dbs)):
        arg_num = np.pi * f_act * OSR / F_ADC
        arg_den = np.pi * f_act / F_ADC
        sin_num = np.sin(arg_num)
        sin_den = np.sin(arg_den)
        ratio = sin_num / (OSR * sin_den)
        print(f"{i:3d}  {f_nom:10.1f}  {f_act:12.4f}  {mag:10.6f}  {db:10.4f}  "
              f"{sin_num:10.6f}  {sin_den:10.6f}  {ratio:10.6f}")

    print()
    print("WG frequency quantization error:")
    for i, (f_nom, f_act, fw) in enumerate(zip(freqs, actual_freqs, freq_words)):
        err_hz = f_act - f_nom
        err_ppm = err_hz / f_nom * 1e6
        print(f"  [{i:2d}] {f_nom:10.1f} -> {f_act:12.4f} Hz  "
              f"(FCW={fw:10d}, err={err_hz:+.4f} Hz = {err_ppm:+.2f} ppm)")

    print()
    print("Normalized SINC3 magnitude (relative to index 0):")
    for i, (f_act, mag) in enumerate(zip(actual_freqs, sinc3_mags)):
        norm = mag / sinc3_mags[0]
        marker = " <-- observed" if i in rcal_observed else ""
        print(f"  [{i:2d}] {f_act:10.1f} Hz: {norm:.6f} ({20*np.log10(norm):+.4f} dB){marker}")

    # =========================================================================
    # Section 2: DFT bin analysis (informational)
    # =========================================================================
    print()
    print("=" * 100)
    print("SECTION 2: DFT Window Analysis (informational - no scalloping with matched DFT)")
    print("=" * 100)
    print()
    print(f"{'Idx':>3s}  {'Freq (Hz)':>10s}  {'Frac Bin':>10s}  {'Cycles':>10s}  "
          f"{'Int Cycles?':>12s}  {'Bin Offset':>10s}")
    print("-" * 70)

    for i, f_act in enumerate(actual_freqs):
        info = hanning_matched_dft_info(f_act)
        frac_bin = info['frac_bin']
        cycles = info['cycles']
        nearest_int = round(cycles)
        is_integer = abs(cycles - nearest_int) < 0.001
        bin_offset = frac_bin - round(frac_bin)
        print(f"{i:3d}  {f_act:10.1f}  {frac_bin:10.4f}  {cycles:10.4f}  "
              f"{'YES' if is_integer else 'no':>12s}  {bin_offset:+10.4f}")

    print()
    print("NOTE: With matched-frequency DFT, bin offset is irrelevant.")
    print("The DFT correlates at the exact excitation frequency, not at an integer bin.")
    print("Integer cycles matter only for reducing edge effects, which the Hanning")
    print("window already handles effectively.")

    # =========================================================================
    # Section 3: Predicted vs Observed RCAL magnitudes
    # =========================================================================
    print()
    print("=" * 100)
    print("SECTION 3: Predicted vs Observed RCAL DFT Magnitudes")
    print("=" * 100)
    print()
    print("With matched-frequency DFT + Hanning window:")
    print("  DFT output = (N/2) * A * |H_sinc3(f)|")
    print(f"  where N/2 = {N_DFT//2}, A = excitation amplitude after HSTIA/ADC chain")
    print()
    print("Since A includes the HSTIA gain and ADC scaling (frequency-independent for")
    print("ideal components), the RCAL DFT magnitude should be proportional to |H_sinc3(f)|.")
    print()

    # Normalize to observed at index 0
    if 0 in rcal_observed:
        scale = rcal_observed[0] / sinc3_mags[0]
    else:
        scale = 1.0

    print(f"{'Idx':>3s}  {'Freq (Hz)':>10s}  {'SINC3 |H|':>10s}  {'Predicted':>10s}  "
          f"{'Observed':>10s}  {'Obs/Pred':>10s}  {'Error':>10s}")
    print("-" * 75)

    for i, (f_act, mag) in enumerate(zip(actual_freqs, sinc3_mags)):
        predicted = mag * scale
        if i in rcal_observed:
            obs = rcal_observed[i]
            ratio = obs / predicted
            error_pct = (ratio - 1) * 100
            print(f"{i:3d}  {f_act:10.1f}  {mag:10.6f}  {predicted:10.1f}  {obs:10d}  "
                  f"{ratio:10.4f}  {error_pct:+10.4f}%")
        else:
            print(f"{i:3d}  {f_act:10.1f}  {mag:10.6f}  {predicted:10.1f}  {'--':>10s}  "
                  f"{'--':>10s}  {'--':>10s}")

    # =========================================================================
    # Section 4: Explicit SINC3 computation at key frequencies
    # =========================================================================
    print()
    print("=" * 100)
    print("SECTION 4: Explicit SINC3 Computation at Key Frequencies")
    print("=" * 100)
    print()

    for label, f in [("10 kHz (lowest)", 10_000),
                      ("50 kHz (mid)", 50_000),
                      ("100 kHz (highest)", 100_000)]:
        arg_num = np.pi * f * OSR / F_ADC
        arg_den = np.pi * f / F_ADC
        sin_num = np.sin(arg_num)
        sin_den = np.sin(arg_den)
        ratio_val = sin_num / (OSR * sin_den)
        mag = np.abs(ratio_val)**3

        print(f"  {label}:")
        print(f"    pi*f*OSR/f_adc = pi*{f}*{OSR}/{F_ADC} = {arg_num:.6f} rad = {np.degrees(arg_num):.4f} deg")
        print(f"    pi*f/f_adc     = pi*{f}/{F_ADC}       = {arg_den:.6f} rad = {np.degrees(arg_den):.4f} deg")
        print(f"    sin(numerator) = {sin_num:.6f}")
        print(f"    sin(denominator) = {sin_den:.6f}")
        print(f"    ratio = {sin_num:.6f} / ({OSR} * {sin_den:.6f}) = {ratio_val:.6f}")
        print(f"    |H(f)| = |{ratio_val:.6f}|^3 = {mag:.6f}")
        print(f"    |H(f)| in dB = {20*np.log10(mag):.4f} dB")
        print(f"    Attenuation vs DC: {(1-mag)*100:.4f}%")
        print()

    print("  Special case: 100 kHz = f_adc / 8")
    print(f"    |H(100k)| = |sin(pi/4) / (2*sin(pi/8))|^3")
    print(f"             = |{np.sin(np.pi/4):.6f} / (2 * {np.sin(np.pi/8):.6f})|^3")
    print(f"             = |{np.sin(np.pi/4)/(2*np.sin(np.pi/8)):.6f}|^3")
    print(f"             = {(np.sin(np.pi/4)/(2*np.sin(np.pi/8)))**3:.6f}")
    print()

    # =========================================================================
    # Section 5: Frequency drift sensitivity
    # =========================================================================
    print("=" * 100)
    print("SECTION 5: SINC3 Sensitivity to Frequency Drift (d|H|/df)")
    print("=" * 100)
    print()
    print("HFOSC typical drift: +/- 1-2% over temperature.")
    print("If HFOSC drifts, BOTH the excitation frequency AND the ADC clock drift together,")
    print("because they share the same clock. The SINC3 transfer function argument is")
    print("pi*f*OSR/f_adc. Since f and f_adc both scale with HFOSC, the ratio f/f_adc")
    print("is INVARIANT to clock drift.")
    print()
    print("Therefore: SINC3 attenuation is IMMUNE to HFOSC drift.")
    print()
    print("However, the DFT window duration changes with clock drift:")
    print(f"  Nominal: {N_DFT} samples at {F_SINC3_OUT/1000:.0f} kHz = {N_DFT/F_SINC3_OUT*1000:.4f} ms")
    print("  With +1% HFOSC: window = 5.0693 ms (slightly shorter in real time)")
    print("  This does NOT affect the DFT result because the DFT is sample-based,")
    print("  not time-based. The DFT sees the same number of cycles regardless.")
    print()

    print("What DOES matter: the excitation frequency changes with HFOSC drift.")
    print("If measuring tissue impedance that has frequency-dependent behavior,")
    print("a 1% HFOSC drift means you're measuring at 1% different frequency.")
    print("For BIS in 10-100 kHz range, tissue impedance changes slowly with frequency,")
    print("so this is a small effect.")
    print()

    # Also compute d|H|/df for the case where ONLY the excitation frequency drifts
    # (e.g., external excitation source with independent clock - not our case, but informational)
    derivs = sinc3_derivative(actual_freqs)

    print("For reference (NOT applicable to HFOSC drift, but useful for understanding):")
    print("If ONLY the signal frequency drifted while ADC clock stayed fixed:")
    print()
    print(f"{'Idx':>3s}  {'Freq (Hz)':>10s}  {'|H(f)|':>10s}  {'d|H|/df':>12s}  "
          f"{'d|H| per 1%':>12s}  {'Rel change':>12s}")
    print("-" * 75)

    for i, (f_act, mag, deriv) in enumerate(zip(actual_freqs, sinc3_mags, derivs)):
        delta_h_1pct = deriv * f_act * 0.01
        rel_change_1pct = delta_h_1pct / mag if mag > 0 else 0
        print(f"{i:3d}  {f_act:10.1f}  {mag:10.6f}  {deriv:12.3e}  "
              f"{delta_h_1pct:+12.6f}  {rel_change_1pct*100:+12.6f}%")

    # =========================================================================
    # Section 6: What explains the RCAL magnitude variation?
    # =========================================================================
    print()
    print("=" * 100)
    print("SECTION 6: What Explains the RCAL DFT Magnitude Variation?")
    print("=" * 100)
    print()

    sinc3_ratio_100k_10k = sinc3_mags[-1] / sinc3_mags[0]
    sinc3_db_100k_10k = 20 * np.log10(sinc3_ratio_100k_10k)

    print("Factor 1: SINC3 filter attenuation (DOMINANT factor)")
    print(f"  |H(10kHz)|  = {sinc3_mags[0]:.6f}")
    print(f"  |H(100kHz)| = {sinc3_mags[-1]:.6f}")
    print(f"  Ratio = {sinc3_ratio_100k_10k:.6f} ({sinc3_db_100k_10k:.4f} dB)")
    print()

    if 0 in rcal_observed and 19 in rcal_observed:
        obs_ratio = rcal_observed[19] / rcal_observed[0]
        obs_db = 20 * np.log10(obs_ratio)
        residual_db = obs_db - sinc3_db_100k_10k
        print(f"  Observed RCAL ratio 100k/10k = {obs_ratio:.6f} ({obs_db:.4f} dB)")
        print(f"  SINC3-only prediction        = {sinc3_ratio_100k_10k:.6f} ({sinc3_db_100k_10k:.4f} dB)")
        print(f"  Residual                     = {obs_ratio/sinc3_ratio_100k_10k:.6f} ({residual_db:+.4f} dB)")
        print()
        print(f"  The SINC3 predicts {abs(sinc3_db_100k_10k):.2f} dB rolloff, but observed is {abs(obs_db):.2f} dB.")
        print(f"  The extra {abs(residual_db):.2f} dB must come from other frequency-dependent factors.")
        print()

    print("Factor 2: DFT scalloping loss -> DOES NOT APPLY")
    print("  The AD5940 DFT is a matched-frequency DFT. It computes at the exact")
    print("  excitation frequency using the same frequency control word (WGFCW).")
    print("  There is NO scalloping loss. Every frequency gets the full N/2 = 1024")
    print("  gain from the Hanning window's coherent gain.")
    print()

    print("Factor 3: Excitation DAC sinc rolloff")
    print("  DAC sinc(x) = sin(pi*f/f_dac)/(pi*f/f_dac), f_dac = 16 MHz")
    f_dac = 16_000_000
    dac_sinc_10k = np.sin(np.pi * 10000 / f_dac) / (np.pi * 10000 / f_dac)
    dac_sinc_100k = np.sin(np.pi * 100000 / f_dac) / (np.pi * 100000 / f_dac)
    dac_rolloff = 20 * np.log10(dac_sinc_100k / dac_sinc_10k)
    print(f"  At 10 kHz:  {dac_sinc_10k:.6f}")
    print(f"  At 100 kHz: {dac_sinc_100k:.6f}")
    print(f"  Rolloff: {dac_rolloff:.4f} dB -> NEGLIGIBLE")
    print()

    print("Factor 4: HSTIA frequency response")
    print("  The HSTIA has finite bandwidth that depends on RTIA value.")
    print("  With RTIA = 1 kohm, BW is high (>> 100 kHz), minimal effect.")
    print("  But the HSTIA feedback capacitor (CTIA = 32 pF configured) creates a")
    print("  pole at f_pole = 1/(2*pi*RTIA*CTIA) = 1/(2*pi*1000*32e-12) = 4.97 MHz.")
    print("  At 100 kHz, attenuation = -20*log10(sqrt(1+(100k/4.97M)^2)) = -0.002 dB.")
    print("  NEGLIGIBLE for RTIA = 1 kohm.")
    print()

    f_pole_1k = 1 / (2 * np.pi * 1000 * 32e-12)
    print(f"  HSTIA pole with RTIA=1k, CTIA=32pF: {f_pole_1k/1e6:.2f} MHz")
    for f_check in [10000, 50000, 100000]:
        atten = 1 / np.sqrt(1 + (f_check / f_pole_1k)**2)
        print(f"  At {f_check/1000:.0f} kHz: |H_HSTIA| = {atten:.6f} ({20*np.log10(atten):.4f} dB)")
    print()

    print("Factor 5: ADC input bandwidth / anti-alias filter")
    print("  The AD5940 ADC has an inherent bandwidth limitation.")
    print("  At 800 kSPS, the signal at 100 kHz is well within the Nyquist band")
    print("  (400 kHz). Any anti-alias filtering would attenuate near Nyquist,")
    print("  but 100 kHz is only 25% of Nyquist. Effect should be small.")
    print()

    print("Factor 6: RCAL impedance is not perfectly flat")
    print("  A 10 kohm resistor has parasitic capacitance (~0.1-0.5 pF) and")
    print("  inductance (~1-10 nH). At 100 kHz:")
    print("    Capacitive: Z = 1/(2*pi*100k*0.3pF) = 5.3 Mohm (negligible)")
    print("    Inductive:  Z = 2*pi*100k*5nH = 3.1 mohm (negligible)")
    print("  NOT a factor.")
    print()

    if 0 in rcal_observed and 19 in rcal_observed:
        # The residual after SINC3 correction
        print("=" * 100)
        print("QUANTITATIVE RESIDUAL ANALYSIS")
        print("=" * 100)
        print()
        print("After correcting for SINC3, the residual 100k/10k ratio is:")
        residual = (rcal_observed[19] / sinc3_mags[-1]) / (rcal_observed[0] / sinc3_mags[0])
        print(f"  {residual:.6f} ({20*np.log10(residual):.4f} dB)")
        print()
        print("This ~1 dB residual is significant and needs explanation.")
        print("Most likely cause: combined effect of multiple small frequency-dependent")
        print("factors in the analog signal path (ADC aperture, switch resistance,")
        print("board parasitics, etc.) that each contribute a fraction of a dB.")
        print()
        print("For RCAL-normalized BIS measurements, this doesn't matter because the")
        print("same attenuation affects both RCAL and tissue measurements equally.")
        print("The RCAL correction cancels all frequency-dependent gain factors.")

    # =========================================================================
    # Section 7: SINC3 response shape (fine resolution)
    # =========================================================================
    print()
    print("=" * 100)
    print("SECTION 7: SINC3 Response Characteristics (10 kHz - 100 kHz)")
    print("=" * 100)
    print()

    f_fine = np.linspace(10_000, 100_000, 1000)
    mag_fine = sinc3_magnitude(f_fine)

    print(f"  Min |H| in range: {np.min(mag_fine):.6f} at {f_fine[np.argmin(mag_fine)]:.0f} Hz")
    print(f"  Max |H| in range: {np.max(mag_fine):.6f} at {f_fine[np.argmax(mag_fine)]:.0f} Hz")
    print(f"  Variation: {20*np.log10(np.max(mag_fine)/np.min(mag_fine)):.4f} dB")
    print()

    diffs = np.diff(mag_fine)
    if np.all(diffs <= 0):
        print("  SINC3 is MONOTONICALLY DECREASING from 10-100 kHz.")
        print("  Any non-monotonic RCAL behavior cannot be explained by SINC3.")
    print()

    print("  Key SINC3 values:")
    for f_check in [10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]:
        mag = sinc3_magnitude(np.array([float(f_check)]))[0]
        print(f"    {f_check/1000:5.0f} kHz: |H| = {mag:.6f} ({20*np.log10(mag):+.4f} dB)")

    # =========================================================================
    # Summary table
    # =========================================================================
    print()
    print("=" * 100)
    print("SUMMARY TABLE")
    print("=" * 100)
    print()
    print(f"{'Idx':>3s}  {'Freq (Hz)':>10s}  {'SINC3':>8s}  {'SINC3 dB':>9s}  "
          f"{'Norm':>8s}  {'Pred RCAL':>10s}  {'Obs RCAL':>10s}  {'Residual':>10s}")
    print("-" * 85)

    for i, (f_act, mag, db) in enumerate(zip(actual_freqs, sinc3_mags, sinc3_dbs)):
        norm = mag / sinc3_mags[0]
        predicted = mag * scale if 0 in rcal_observed else 0
        if i in rcal_observed:
            obs = rcal_observed[i]
            resid = obs / predicted
            print(f"{i:3d}  {f_act:10.1f}  {mag:8.5f}  {db:9.4f}  "
                  f"{norm:8.5f}  {predicted:10.1f}  {obs:10d}  {resid:10.4f}")
        else:
            print(f"{i:3d}  {f_act:10.1f}  {mag:8.5f}  {db:9.4f}  "
                  f"{norm:8.5f}  {predicted:10.1f}  {'--':>10s}  {'--':>10s}")

    # =========================================================================
    # KEY CONCLUSIONS
    # =========================================================================
    print()
    print("=" * 100)
    print("KEY CONCLUSIONS")
    print("=" * 100)
    print()
    print("1. SINC3 (OSR=2) attenuation from 10 kHz to 100 kHz:")
    print(f"   {sinc3_mags[0]:.6f} -> {sinc3_mags[-1]:.6f}")
    print(f"   = {sinc3_db_100k_10k:.4f} dB total rolloff")
    print(f"   This is the DOMINANT factor in RCAL DFT magnitude decrease across sweep.")
    print()

    print("2. NO scalloping loss. The AD5940 DFT is a matched-frequency DFT that")
    print("   correlates at the exact excitation frequency. Fractional bin offset")
    print("   is irrelevant.")
    print()

    print("3. HFOSC drift does NOT affect SINC3 attenuation because both excitation")
    print("   and ADC share the same clock. The ratio f/f_adc is invariant.")
    print()

    if 0 in rcal_observed and 19 in rcal_observed:
        print(f"4. Observed RCAL rolloff ({abs(obs_db):.2f} dB) exceeds SINC3 prediction")
        print(f"   ({abs(sinc3_db_100k_10k):.2f} dB) by {abs(residual_db):.2f} dB. This residual comes from")
        print(f"   analog path frequency dependence (ADC, switches, board parasitics).")
        print()

    print("5. For BIS impedance measurement, the RCAL normalization cancels ALL")
    print("   frequency-dependent gain factors (SINC3, HSTIA, ADC, etc.) because:")
    print("   Z_tissue = (V_tissue/I_tissue) = (DFT_volt/DFT_curr) * RTIA")
    print("   The SINC3 attenuation is the same for voltage and current DFTs,")
    print("   so it divides out. RCAL measurement confirms the system is working.")
    print()

    print("6. Non-monotonic RCAL behavior at specific indices (14, 19 being higher")
    print("   than neighbors) cannot be explained by SINC3 (which is monotonically")
    print("   decreasing). Possible causes:")
    print("   - RTIA calibration table errors at those frequency indices")
    print("   - Measurement noise (need multiple sweeps to confirm)")
    print("   - Or: the 'higher than neighbors' observation may be wrong -")
    print("     need to verify with the actual full 20-point RCAL data.")
