"""Lossless preprocessing configurations and execution order."""
CONFIGS = {
    "bitplanes": "layout", "bytesplit": "layout",
    "channel-bitplanes": "layout", "channel": "layout",
    "channel-delta": "prediction", "channel-xor": "prediction",
    "delta": "prediction", "xor": "prediction",
    "delta-bytesplit": "prediction-layout", "xor-bytesplit": "prediction-layout",
    "delta-bitplanes": "prediction-layout", "xor-bitplanes": "prediction-layout",
    "channel-bytesplit": "layout",
    "channel-delta-bytesplit": "prediction-layout",
    "channel-xor-bytesplit": "prediction-layout",
    "channel-delta-bitplanes": "prediction-layout",
    "channel-xor-bitplanes": "prediction-layout",
}
COMPOSITIONS = {
    "delta-bytesplit": ("delta", "bytesplit"),
    "xor-bytesplit": ("xor", "bytesplit"),
    "delta-bitplanes": ("delta", "bitplanes"),
    "xor-bitplanes": ("xor", "bitplanes"),
    "channel-bytesplit": ("channel", "bytesplit"),
    "channel-delta-bytesplit": ("channel-delta", "bytesplit"),
    "channel-xor-bytesplit": ("channel-xor", "bytesplit"),
    "channel-delta-bitplanes": ("channel-delta", "bitplanes"),
    "channel-xor-bitplanes": ("channel-xor", "bitplanes"),
}
