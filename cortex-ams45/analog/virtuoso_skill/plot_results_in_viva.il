;; ============================================================================
;; CORTEX-AMS45 // Plot All Spectre Simulation Waveforms in Cadence ViVA
;; Run inside Virtuoso CIW:  load("analog/virtuoso_skill/plot_results_in_viva.il")
;; ============================================================================

;; 1. DPI-LIF Neuron + MTCMOS Power Gating Transient
openResults("/home/dse/CORTEX_AMS45/analog/spectre/dpi_lif_neuron.raw")
selectResult('tran)
awvCreatePlotWindow()
plot(v("pre_spk") v("n_mem") v("spk_out") v("vdd_core"))

;; 2. Sub-Vt Neural OTA AC Magnitude & Phase across PVT Corners (TT, FF, SS)
openResults("/home/dse/CORTEX_AMS45/analog/spectre/subvt_neural_ota.raw")
awvCreatePlotWindow()
plot(
  dB20(v("vout" ?result 'ac))
  dB20(v("vout" ?result "ac_ff-ac"))
  dB20(v("vout" ?result "ac_ss-ac"))
)

;; 3. Sub-Vt Ring VCO Transient Oscillation (58.32 MHz)
openResults("/home/dse/CORTEX_AMS45/analog/spectre/subvt_ring_vco.raw")
selectResult('tran)
awvCreatePlotWindow()
plot(v("n1"))

printf("[ViVA] Plotted DPI-LIF, Sub-Vt OTA PVT Bode, and Ring VCO waveforms!\n")
