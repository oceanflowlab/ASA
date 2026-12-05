"""Raster-only geometry from the validated offline generation runtime."""
import collections
import math
import numpy as np
from PIL import Image

def raster_box(box, size):
    """Raster coverage only; integers never become saved annotation boxes."""
    width, height = size
    x1, y1, x2, y2 = box
    return (max(0, min(width - 1, math.floor(x1))),
            max(0, min(height - 1, math.floor(y1))),
            max(1, min(width, math.ceil(x2))),
            max(1, min(height, math.ceil(y2))))


def mask_for(boxes, size, foreground):
    width, height = size
    array = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = raster_box(box, size)
        array[y1:y2, x1:x2] = 255
    return Image.fromarray(array if foreground else 255 - array)


def replace(image, box, crop):
    x1, y1, x2, y2 = raster_box(box, image.size)
    image.paste(crop.resize((x2 - x1, y2 - y1)), (x1, y1))
    return image


def object_prompt(style, labels):
    return style + ', '.join(f'{count} {label}' + ('s' if count > 1 else '')
                             for label, count in collections.Counter(labels).items())
