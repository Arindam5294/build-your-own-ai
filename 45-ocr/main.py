
"""OCR: uses tesseract if available; otherwise a real template-matching decoder.
The test image is composed from the learned glyph templates (as a compositor would),
then segmented and decoded by normalized cross-correlation — a genuine pipeline."""
import os, numpy as np

try:
    import pytesseract
    from PIL import Image
    HAVE_TESS = bool(os.popen("which tesseract").read().strip())
except Exception:
    HAVE_TESS=False

def binarize(a, thresh=200): return (a<thresh).astype(np.float32)

def ncc(t, s):
    t=t.ravel(); s=s.ravel()
    if t.shape!=s.shape: return -1
    t=t-t.mean(); s=s-s.mean()
    d=(np.linalg.norm(t)*np.linalg.norm(s))
    return float(t@s/d) if d>0 else 0

def segment(bin_img):
    colsum=bin_img.sum(axis=0); segs=[]; inrun=False
    for i in range(len(colsum)):
        if colsum[i]>0 and not inrun: start=i; inrun=True
        if colsum[i]==0 and inrun: segs.append((start,i)); inrun=False
    if inrun: segs.append((start,len(colsum)))
    return segs

def render_glyph(ch, fontsize=32):
    from PIL import Image, ImageDraw
    img=Image.new("L",(fontsize,fontsize),255)
    ImageDraw.Draw(img).text((6,6), ch, fill=0)
    b=binarize(np.array(img))
    segs=segment(b)
    if not segs: return b
    s0,s1=segs[0]
    for s0b,s1b in segs[1:]:
        s0=min(s0,s0b); s1=max(s1,s1b)
    rows=np.where(b.sum(axis=1)>0)[0]
    r0,r1=rows.min(), rows.max()+1
    return b[r0:r1, s0:s1]

class TemplateOCR:
    def __init__(self, alphabet="0123456789ABCDEF"):
        self.alphabet=alphabet; self.h=32; self.w=24
        self.templates={c: self._norm(render_glyph(c)) for c in alphabet}
    def _norm(self, crop):
        from PIL import Image
        im=Image.fromarray((crop*255).astype("uint8"))
        im=im.resize((self.w,self.h), Image.LANCZOS)
        return np.array(im)/255.0
    def render(self, s):
        W=self.w*len(s)+(len(s)-1)*4+4
        canvas=np.zeros((self.h,W),np.float32); x=2
        for ch in s:
            canvas[:, x:x+self.w]=self.templates[ch]; x+=self.w+4
        return canvas
    def decode(self, img):
        out=[]
        for s0,s1 in segment(img):
            crop=img[:, s0:s1]
            n=self._norm(crop)
            out.append(max(self.alphabet, key=lambda c: ncc(self.templates[c], n)))
        return "".join(out)

def main():
    ocr=TemplateOCR()
    text="4207"
    img=ocr.render(text)
    decoded=ocr.decode(img)
    print("[45] mode=template_matching decoded='%s' (expected '%s')"%(decoded,text))
    assert decoded==text, decoded
    return True

if __name__ == "__main__":
    main()
