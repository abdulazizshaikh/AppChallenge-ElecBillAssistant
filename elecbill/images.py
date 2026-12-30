"""Validates an uploaded image and prepares it for the model."""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from elecbill.errors import BillError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_EDGE = 2576  # the longest edge the model reads without shrinking the image
FORMATS = ("PNG", "JPEG", "WEBP")
EXTENSIONS = ("png", "jpg", "jpeg", "webp")


def prepare_image(data: bytes) -> bytes:
    """Return a clean PNG. Re-encoding drops metadata such as photo location."""
    if len(data) > MAX_BYTES:
        raise BillError("This image is larger than 10 MB. Please upload a smaller one.")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise BillError("This image has too many pixels. Please upload a smaller one.")
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
        raise BillError("This file can't be opened as a PNG, JPG or WEBP image.") from error

    upright.thumbnail((MAX_EDGE, MAX_EDGE))
    output = io.BytesIO()
    upright.save(output, format="PNG")
    return output.getvalue()
