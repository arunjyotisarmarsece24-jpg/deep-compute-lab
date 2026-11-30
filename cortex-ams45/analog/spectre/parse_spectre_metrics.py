#!/usr/bin/env python3
"""
CORTEX-AMS45 // Pure-Python Spectre PSF-ASCII Metrics Extractor
Parses actual Spectre simulation outputs (DC, AC, Noise, Transient, PSS/Pnoise)
and prints verified electrical & neuromorphic figures of merit.
"""
import math
import os
import re
import json

BASE = os.path.dirname(os.path.abspath(__file__))


def parse_psf_dc(path):
    """Parse PSF ASCII dcOp.dc into dict of signal -> float."""
    vals = {}
    in_value = False
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if s == "VALUE":
                in_value = True
                continue
            if s == "END":
                break
            if in_value and s.startswith('"'):
                # Matches either: "sig" 1.23e-6  OR  "sig" "TYPE" 1.23e-6 PROP(...)
                m = re.match(r'^"([^"]+)"\s+(?:"[^"]+"\s+)?([-+0-9.eE]+)(?:\s+PROP.*)?$', s)
                if m:
                    vals[m.group(1)] = float(m.group(2))
    return vals


def parse_psf_sweep(path, sweep_var):
    """Parse PSF ASCII sweep (AC / Noise / Transient) into list of dicts."""
    records = []
    cur = None
    in_value = False
    pending_key = None
    with open(path, "r") as f:
        for raw in f:
            s = raw.strip()
            if s == "VALUE":
                in_value = True
                continue
            if s == "END":
                if cur:
                    records.append(cur)
                break
            if not in_value:
                continue
            if s.startswith(f'"{sweep_var}"'):
                if cur:
                    records.append(cur)
                cur = {sweep_var: float(s.split()[-1])}
                pending_key = None
            elif cur is not None:
                # Complex pair e.g. "vout" (1.23e+00 -4.56e-01) or multi-line
                m_c = re.match(r'^"([^"]+)"\s+\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\)$', s)
                if m_c:
                    cur[m_c.group(1)] = complex(float(m_c.group(2)), float(m_c.group(3)))
                    pending_key = None
                    continue
                m_f = re.match(r'^"([^"]+)"\s+([-+0-9.eE]+)$', s)
                if m_f:
                    cur[m_f.group(1)] = float(m_f.group(2))
                    pending_key = None
                    continue
                m_k = re.match(r'^"([^"]+)"\s*$', s)
                if m_k:
                    pending_key = m_k.group(1)
                    continue
                if pending_key and s.startswith("("):
                    nums = s.strip("()").split()
                    if len(nums) == 2:
                        cur[pending_key] = complex(float(nums[0]), float(nums[1]))
                    pending_key = None
                elif pending_key:
                    try:
                        cur[pending_key] = float(s)
                    except ValueError:
                        pass
                    pending_key = None
    return records


def analyze_ac(records, node="vout"):
    """Extract DC gain (dB), -3dB BW (Hz), UGBW (Hz), Phase Margin (deg)."""
    if not records:
        return {}
    freqs = []
    mags_db = []
    phases_deg = []
    for r in records:
        if node in r and isinstance(r[node], complex):
            f = r["freq"]
            c = r[node]
            mag = abs(c)
            db = 20.0 * math.log10(max(mag, 1e-30))
            ph = math.degrees(math.atan2(c.imag, c.real))
            freqs.append(f)
            mags_db.append(db)
            phases_deg.append(ph)
    # Unwrap phase cleanly (starts near 0 or -180 depending on polarity)
    unwrapped = [phases_deg[0]]
    for p in phases_deg[1:]:
        dp = p - unwrapped[-1]
        while dp > 180.0:
            dp -= 360.0
        while dp < -180.0:
            dp += 360.0
        unwrapped.append(unwrapped[-1] + dp)

    dc_gain = mags_db[0]
    f_3db = None
    ugbw = None
    pm = None
    for i in range(1, len(freqs)):
        if f_3db is None and mags_db[i] <= dc_gain - 3.0:
            # log interpolation
            t = (dc_gain - 3.0 - mags_db[i - 1]) / (mags_db[i] - mags_db[i - 1] - 1e-12)
            f_3db = freqs[i - 1] * ((freqs[i] / freqs[i - 1]) ** max(0.0, min(1.0, t)))
        if ugbw is None and mags_db[i - 1] >= 0.0 >= mags_db[i]:
            t = (0.0 - mags_db[i - 1]) / (mags_db[i] - mags_db[i - 1] - 1e-12)
            t = max(0.0, min(1.0, t))
            ugbw = freqs[i - 1] * ((freqs[i] / freqs[i - 1]) ** t)
            ph_at_ugbw = unwrapped[i - 1] + t * (unwrapped[i] - unwrapped[i - 1])
            # Normalize phase relative to DC phase (0 or -180)
            dc_ph = round(unwrapped[0] / 180.0) * 180.0
            phase_drop = dc_ph - ph_at_ugbw
            pm = 180.0 - phase_drop
    return {
        "dc_gain_db": round(dc_gain, 2),
        "f_3db_hz": round(f_3db, 2) if f_3db else None,
        "ugbw_hz": round(ugbw, 1) if ugbw else None,
        "phase_margin_deg": round(pm, 2) if pm is not None else None,
    }


def main():
    summary = {}

    # 1. Sub-Vt Neural OTA + PVT Corners
    ota_raw = os.path.join(BASE, "subvt_neural_ota.raw")
    if os.path.isdir(ota_raw):
        dc_tt = parse_psf_dc(os.path.join(ota_raw, "dcOp.dc"))
        id_in = abs(dc_tt.get("Min_p:ids", 0.0))
        gm_in = abs(dc_tt.get("Min_p:gm", 0.0))
        vgs_in = dc_tt.get("Min_p:vgs", 0.0)
        vth_in = dc_tt.get("Min_p:vth", 0.0)
        gm_id = (gm_in / id_in) if id_in > 0 else 0.0
        pwr_tt = abs(dc_tt.get("Vdd:p", 0.0)) * 0.80
        ac_tt = analyze_ac(parse_psf_sweep(os.path.join(ota_raw, "ac_tt.ac"), "freq"))
        ac_ff = analyze_ac(parse_psf_sweep(os.path.join(ota_raw, "ac_ff.ac"), "freq"))
        ac_ss = analyze_ac(parse_psf_sweep(os.path.join(ota_raw, "ac_ss.ac"), "freq"))
        noise_recs = parse_psf_sweep(os.path.join(ota_raw, "noise_tt.noise"), "freq")
        in_noise_10hz = None
        in_noise_1khz = None
        in_noise_100khz = None
        for r in noise_recs:
            f = r["freq"]
            in_val = r.get("in", None)
            if in_val is not None:
                if in_noise_10hz is None and f >= 10.0:
                    in_noise_10hz = in_val * 1e9
                if in_noise_1khz is None and f >= 1000.0:
                    in_noise_1khz = in_val * 1e9
                if in_noise_100khz is None and f >= 100000.0:
                    in_noise_100khz = in_val * 1e9
        summary["subvt_neural_ota"] = {
            "vdd_v": 0.80,
            "id_input_nA": round(id_in * 1e9, 2),
            "gm_input_uS": round(gm_in * 1e6, 2),
            "gm_over_Id_invV": round(gm_id, 2),
            "vgs_v": round(vgs_in, 4),
            "vth_v": round(vth_in, 4),
            "subthreshold_margin_mV": round((abs(vth_in) - abs(vgs_in)) * 1e3, 1),
            "power_uW": round(pwr_tt * 1e6, 3),
            "tt": ac_tt,
            "ff_m20C_0p88V": ac_ff,
            "ss_p85C_0p72V": ac_ss,
            "input_referred_noise_nV_rtHz": {
                "10Hz": round(in_noise_10hz, 2) if in_noise_10hz else None,
                "1kHz": round(in_noise_1khz, 2) if in_noise_1khz else None,
                "100kHz": round(in_noise_100khz, 2) if in_noise_100khz else None,
            },
        }

    # 2. DPI-LIF Neuron + MTCMOS Power Gating
    lif_raw = os.path.join(BASE, "dpi_lif_neuron.raw")
    if os.path.isdir(lif_raw):
        recs = parse_psf_sweep(os.path.join(lif_raw, "tran_lif.tran.tran"), "time")
        spikes = 0
        prev_hi = False
        active_pwrs = []
        sleep_pwrs = []
        wake_drop_t = None
        wake_recover_t = None
        for r in recs:
            t = r["time"]
            spk = r.get("spk_out", 0.0)
            vdd_core = r.get("vdd_core", 0.0)
            pwr = abs(r.get("Vdd:p", 0.0))
            if spk >= 0.4 and not prev_hi:
                spikes += 1
                prev_hi = True
            elif spk < 0.2:
                prev_hi = False
            if 10e-6 <= t <= 39e-6:
                active_pwrs.append(pwr)
            elif 45e-6 <= t <= 59e-6:
                sleep_pwrs.append(pwr)
            if t >= 60.01e-6 and wake_recover_t is None and vdd_core >= 0.72:
                wake_recover_t = (t - 60.01e-6) * 1e9
        avg_active_uW = (sum(active_pwrs) / len(active_pwrs) * 1e6) if active_pwrs else 0.0
        avg_sleep_nW = (sum(sleep_pwrs) / len(sleep_pwrs) * 1e9) if sleep_pwrs else 0.0
        summary["dpi_lif_neuron"] = {
            "total_spikes_in_100us": spikes,
            "avg_active_power_uW": round(avg_active_uW, 4),
            "avg_mtcmos_sleep_power_nW": round(avg_sleep_nW, 3),
            "leakage_reduction_ratio": round((avg_active_uW * 1e3) / max(avg_sleep_nW, 1e-6), 1),
            "mtcmos_wakeup_90pct_ns": round(wake_recover_t, 2) if wake_recover_t is not None else None,
        }

    # 3. Gm-C Filter
    filt_raw = os.path.join(BASE, "gm_c_synapse_filter.raw")
    if os.path.isdir(filt_raw):
        ac_f = analyze_ac(parse_psf_sweep(os.path.join(filt_raw, "ac_filt.ac"), "freq"), node="vlp")
        dc_f = parse_psf_dc(os.path.join(filt_raw, "dcOp.dc"))
        summary["gm_c_synapse_filter"] = {
            "power_nW": round(abs(dc_f.get("Vdd:p", 0.0)) * 1e9, 2),
            "lowpass_fc_hz": ac_f.get("f_3db_hz"),
            "dc_gain_db": ac_f.get("dc_gain_db"),
        }

    # 4. Sub-Vt Ring VCO
    vco_raw = os.path.join(BASE, "subvt_ring_vco.raw")
    if os.path.isdir(vco_raw):
        vrecs = parse_psf_sweep(os.path.join(vco_raw, "tran_vco.tran.tran"), "time")
        crossings = []
        prev_v = None
        for r in vrecs:
            t = r["time"]
            v = r.get("n1", 0.0)
            if t > 50e-9 and prev_v is not None and prev_v < 0.45 <= v:
                crossings.append(t)
            prev_v = v
        freq_mhz = None
        if len(crossings) >= 2:
            avg_per = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
            freq_mhz = round(1.0 / (avg_per * 1e6), 3)
        pnoise_file = os.path.join(vco_raw, "pnoise_vco.pnoise")
        pn_1mhz_v = None
        pn_1mhz_dbc = None
        if os.path.isfile(pnoise_file):
            pn_recs = parse_psf_sweep(pnoise_file, "relative frequency")
            for r in pn_recs:
                if r["relative frequency"] >= 1e6:
                    val = r.get("out", None)
                    if val is not None and val > 0:
                        pn_1mhz_v = val
                        # Single-sideband phase noise approximation relative to ~0.45V peak fundamental
                        pn_1mhz_dbc = round(20.0 * math.log10(val / 0.45), 2)
                    break
        summary["subvt_ring_vco"] = {
            "tran_osc_freq_MHz": freq_mhz,
            "zero_crossings_measured": len(crossings),
            "pnoise_1MHz_nV_rtHz": round(pn_1mhz_v * 1e9, 2) if pn_1mhz_v else None,
            "pnoise_1MHz_est_dBc_Hz": pn_1mhz_dbc,
        }

    # 5. 6-bit Synaptic Weight IDAC
    idac_raw = os.path.join(BASE, "synapse_idac_6bit.raw")
    if os.path.isdir(idac_raw):
        codes = {}
        for code in ["0", "01", "16", "32", "48", "63"]:
            dc_c = parse_psf_dc(os.path.join(idac_raw, f"dc_code{code}.dc"))
            codes[f"code_{int(code)}"] = round(abs(dc_c.get("Vout_load:p", 0.0)) * 1e9, 2)
        summary["synapse_idac_6bit_nA"] = codes

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
