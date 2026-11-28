;; Auto-enables license fallback and opens Library Manager + CORTEX-AMS45 schematics & layouts
envSetVal("license" "VSEL_UseNextLicense" 'string "always")

ddsOpenLibManager()
deOpenCellView("cortex_ams45_analog" "cortex_ams45_analog_top" "schematic" "schematic" nil "a")
deOpenCellView("cortex_ams45_analog" "subvt_neural_ota" "schematic" "schematic" nil "a")
deOpenCellView("cortex_ams45_analog" "subvt_neural_ota" "layout" "maskLayout" nil "a")
deOpenCellView("cortex_ams45_analog" "dpi_lif_neuron" "schematic" "schematic" nil "a")
deOpenCellView("cortex_ams45_analog" "mimcap_interdigitated" "layout" "maskLayout" nil "a")
