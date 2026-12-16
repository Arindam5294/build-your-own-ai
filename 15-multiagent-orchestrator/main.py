
"""Multi-agent orchestrator: researcher -> writer -> editor over a shared blackboard."""
import re

SOURCES = {
 "climate": "Greenhouse gas emissions warm the planet and melt ice caps.",
 "ai":      "AI models learn patterns from large amounts of text.",
 "health":  "Regular exercise and sleep improve health outcomes.",
}

class Researcher:
    def __init__(self): self.name="researcher"
    def run(self, topic, board):
        text = SOURCES.get(topic, f"Topic {topic}: general overview.")
        # extract key clause
        m=re.search(r"([A-Z][^.]*\.)", text)
        board["notes"]= m.group(1) if m else text
        return board

class Writer:
    def __init__(self): self.name="writer"
    def run(self, topic, board):
        board["draft"] = f"Report on {topic}: {board.get('notes','')}"
        return board

class Editor:
    def __init__(self): self.name="editor"
    def run(self, topic, board):
        draft=board["draft"]
        board["final"] = draft[0].upper()+draft[1:] + " [edited]"
        return board

class Orchestrator:
    def __init__(self):
        self.agents=[Researcher(), Writer(), Editor()]
        self.board={}
    def run(self, topic):
        self.board={}
        for a in self.agents:
            self.board=a.run(topic, self.board)
        return self.board["final"]

def main():
    orch=Orchestrator()
    report=orch.run("climate")
    print("[15] final report ->", report)
    assert report.startswith("Report on climate:")
    assert report.endswith("[edited]")
    assert "emissions" in report or "warm" in report
    return True

if __name__ == "__main__":
    main()
