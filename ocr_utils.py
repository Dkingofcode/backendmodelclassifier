import io
from typing import Optional
from PIL import Image, ImageOps, ImageFilter

def pil_from_bytes(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return img

def enhance_for_ocr(img: Image.Image) -> Image.Image:
    g = ImageOps.grayscale(img)
    g = ImageOps.autocontrast(g)
    g = g.filter(ImageFilter.MedianFilter(size=3))
    return g

def ocr_pytesseract(img: Image.Image) -> Optional[str]:
    try:
        import pytesseract
    except Exception:
        return None
    try:
        return pytesseract.image_to_string(img)
    except Exception:
        return None
