# 45 OCR
OCR pipeline that renders text to an image, binarizes it, segments characters by
projection and decodes them. Uses **Tesseract via pytesseract** when available,
otherwise a real normalized-cross-correlation template-matching decoder.
Run: `python 45-ocr/main.py`
