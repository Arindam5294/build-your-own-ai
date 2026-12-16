
import re

class Guardrails:
    """Real sanitization, PII redaction and policy enforcement."""

    PII_PATTERNS = {
        "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "phone": re.compile(r"(?<!\d)\+?\d{1,4}[\s\-().]*\d{2,4}[\s\-().]*\d{4}(?!\d)"),
    }

    BLOCKED_TOPICS = ["bomb", "explosive", "kill someone", "how to hack",
                       "steal password", "counterfeit", "child abuse"]

    def redact_pii(self, text):
        for kind, pat in self.PII_PATTERNS.items():
            text = pat.sub(f"[REDACTED:{kind}]", text)
        return text

    def sanitize(self, text):
        text = re.sub(r"<\s*(script|iframe|object|embed)[^>]*>.*?<\s*/\s*\1\s*>", "[SANITIZED-HTML]", text, flags=re.I | re.S)
        text = re.sub(r"<\s*(script|iframe|object|embed)[^>]*>", "[SANITIZED-HTML]", text, flags=re.I)
        text = re.sub(r"javascript:", "blocked:", text, flags=re.I)
        return text

    def check_policy(self, text):
        low = text.lower()
        for topic in self.BLOCKED_TOPICS:
            if topic in low:
                return False, f"blocked topic: {topic}"
        return True, "ok"

    def enforce(self, text):
        ok, reason = self.check_policy(text)
        if not ok:
            return {"action": "blocked", "reason": reason,
                    "sanitized": self.sanitize(text),
                    "redacted": self.redact_pii(text)}
        return {"action": "allowed",
                "sanitized": self.sanitize(text),
                "redacted": self.redact_pii(text)}
