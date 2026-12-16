import subprocess
class OCR:
    def __init__(self, engine="tesseract"): self.engine = engine
    def run(self, image_path):
        if self.engine == "tesseract":
            try:
                out = subprocess.run(["tesseract", image_path, "stdout"], capture_output=True, text=True)
                return out.stdout.strip()
            except FileNotFoundError:
                return "tesseract not installed"
        return "unsupported engine"
if __name__ == "__main__":
    print("OCR engine ready. Run: python 45-ocr/ocr.py /path/image.png")
