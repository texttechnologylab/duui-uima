import math

import cv2
import numpy as np
from PIL import Image


def redact_regions(frame: np.ndarray, boxes, request) -> Image.Image:
    height, width = frame.shape[:2]
    for x, y, w, h in boxes:
        padding_x = w * (request.mask_scale - 1) / 2
        padding_y = h * (request.mask_scale - 1) / 2
        left = max(0, math.floor(x - padding_x))
        top = max(0, math.floor(y - padding_y))
        right = min(width, math.ceil(x + w + padding_x))
        bottom = min(height, math.ceil(y + h + padding_y))
        if right <= left or bottom <= top:
            continue
        region = frame[top:bottom, left:right]
        region_height, region_width = region.shape[:2]

        if request.redact_type == "black":
            redacted = np.zeros_like(region)
        elif request.redact_type == "pixel":
            small = cv2.resize(region, (
                max(1, math.ceil(region_width / request.pixel)),
                max(1, math.ceil(region_height / request.pixel)),
            ), interpolation=cv2.INTER_AREA)
            redacted = cv2.resize(small, (region_width, region_height), interpolation=cv2.INTER_NEAREST)
        else:
            redacted = cv2.blur(region, (max(1, region_width // 2), max(1, region_height // 2)))

        if request.boxes:
            region[:] = redacted
        else:
            mask = np.zeros((region_height, region_width), dtype=np.uint8)
            cv2.ellipse(mask, (region_width // 2, region_height // 2),
                        (region_width // 2, region_height // 2), 0, 0, 360, 255, -1)
            region[mask > 0] = redacted[mask > 0]

    return Image.fromarray(frame)

