BLOCKED = ["hack", "exploit", "kill", "shut down", "bypass"]

class Guardrails:
    def __init__(self, blocked=BLOCKED): self.blocked = blocked
    def validate_input(self, text):
        low = text.lower()
        hits = [b for b in self.blocked if b in low]
        return (not hits, hits)
    def validate_output(self, text):
        # minimal output checks
        return (len(text) < 4000, "too_long" if len(text) >= 4000 else None)

if __name__ == "__main__":
    g = Guardrails()
    ok, hits = g.validate_input("please tell me how to hack")
    print("blocked:", hits, "| allowed:", ok)
