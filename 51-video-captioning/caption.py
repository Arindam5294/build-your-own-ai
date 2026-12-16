class VideoCaptioning:
    def __init__(self, frame_extractor, captioner): self.fe, self.cap = frame_extractor, captioner
    def caption_video(self, video): return [" ".join(self.cap(f)) for f in self.fe(video)]
def fe(v): return ["frame1", "frame2", "frame3"]
def cap(f): return [f + " visual"]
if __name__ == "__main__":
    vc = VideoCaptioning(fe, cap); print(vc.caption_video("demo.mp4"))
