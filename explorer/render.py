"""PNG rendering of single image channels.

One cropped channel per PNG at native resolution; the browser scales it up with
`image-rendering: pixelated` and lays the 16 channels out itself, so channel
titles stay HTML text rather than pixels baked into a figure.

Colour is a single-hue sequential ramp — magnitude, not identity — running from
the surface colour's end (low) to the far end (high) in either theme, with
unoccupied pixels fully transparent so structural zeros are never confused with
a low expression value.
"""

from __future__ import annotations

import io

import numpy as np

# Sequential blue, steps 100 -> 700 of the dataviz reference ramp. Mirrored in
# static/app.js so the PNGs and the interactive heatmap share one scale.
# Dark mode reverses it, so low values recede into the dark surface.
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
_CMAPS = {}


def _cmap(theme):
    if theme not in _CMAPS:
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list(
            f"explorer_blue_{theme}", RAMP[::-1] if theme == "dark" else RAMP)
        cmap.set_bad((0, 0, 0, 0))
        _CMAPS[theme] = cmap
    return _CMAPS[theme]


def channel_array(image, mask, box, channel):
    """Cropped 2-D array for one channel ('max' = max over channels), NaN where unoccupied."""
    r0, r1, c0, c1 = box
    if channel == "max":
        occupied = mask.any(-1)
        arr = np.asarray(image).max(axis=-1)
    else:
        occupied = mask[..., int(channel)]
        arr = np.asarray(image)[..., int(channel)]
    return np.where(occupied, arr, np.nan)[r0:r1, c0:c1].astype(np.float32)


def channel_png(image, mask, box, channel, vmax=1.0, theme="light"):
    import matplotlib.pyplot as plt

    arr = channel_array(image, mask, box, channel)
    buf = io.BytesIO()
    plt.imsave(buf, np.ma.masked_invalid(arr), cmap=_cmap(theme), vmin=0.0, vmax=vmax,
               format="png")
    return buf.getvalue()
