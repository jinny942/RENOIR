"""Shared exact legacy implementations; caller-specific scientific policies stay local."""
from __future__ import annotations

from PIL import Image


def join_columns(images: list[Image.Image], separator_px: int = 4, border_px: int = 3) -> Image.Image:
    width = max(img.width for img in images)
    height = max(img.height for img in images)
    normalized = []
    for img in images:
        if img.size == (width, height):
            normalized.append(img)
        else:
            canvas = Image.new("L", (width, height), 255)
            canvas.paste(img, ((width - img.width) // 2, (height - img.height) // 2))
            normalized.append(canvas)
    out_w = width * len(normalized) + separator_px * (len(normalized) - 1) + 2 * border_px
    out_h = height + 2 * border_px
    canvas = Image.new("L", (out_w, out_h), 0)
    x = border_px
    for idx, img in enumerate(normalized):
        if idx:
            x += separator_px
        canvas.paste(img, (x, border_px))
        x += width
    return canvas
