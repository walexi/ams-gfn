"""Constants for AMs-GFN data processing."""

# PEX values span roughly 1e-10 to 1, so targets are stored as log10. The floor
# keeps a zero score finite; it sits below the smallest value in OSIRIS (3e-10).
PEX_LOG10_FLOOR = 1e-12
