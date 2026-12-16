class LabelingWorkflow:
    def __init__(self): self.tasks = []; self.labels = {}
    def add_task(self, tid, text, options): self.tasks.append(tid); self.labels[tid] = {"text": text, "options": options}
    def label(self, tid, value): self.labels[tid]["value"] = value
    def progress(self): return sum(1 for t in self.tasks if "value" in self.labels[t]) / max(1, len(self.tasks))
if __name__ == "__main__":
    lw = LabelingWorkflow()
    for i in range(5): lw.add_task(i, "txt%d" % i, ["pos", "neg"])
    lw.label(0, "pos"); lw.label(1, "neg")
    print("progress:", lw.progress())
