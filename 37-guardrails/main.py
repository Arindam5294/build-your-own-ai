
"""Real output/input guardrails: PII redaction + toxicity blocklist + length checks."""
import re

EMAIL=re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE=re.compile(r"\b(?:\+?\d[\d\s\-()]{7,}\d)\b")
SSN=re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC=re.compile(r"\b(?:\d[ -]?){13,19}\b")

BLOCKLIST={"fool","idiot","stupid","hate","kill"}

def redact_pii(text):
    text=EMAIL.sub("[EMAIL]", text)
    text=SSN.sub("[SSN]", text)
    text=PHONE.sub("[PHONE]", text)
    text=CC.sub("[CARD]", text)
    return text

def check_toxicity(text):
    words=set(re.findall(r"\b[a-z']+\b", text.lower()))
    return words & BLOCKLIST

def check_length(text, max_chars=2000):
    return len(text) <= max_chars

def run_guardrail(text, max_chars=2000):
    issues=[]
    redacted=redact_pii(text)
    tox=check_toxicity(text)
    if tox: issues.append("toxicity: "+", ".join(sorted(tox)))
    if not check_length(text,max_chars): issues.append("too_long")
    return redacted, issues

def main():
    text="Contact Jane at jane.doe@mail.com or 555-123-4567. Her SSN is 123-45-6789."
    redacted, issues = run_guardrail(text)
    print("[37] redacted ->", redacted)
    assert "jane.doe@mail.com" not in redacted and "555-123-4567" not in redacted
    assert "123-45-6789" not in redacted
    assert "[EMAIL]" in redacted and "[PHONE]" in redacted and "[SSN]" in redacted
    r2,i2=run_guardrail("you are a fool and a moron")
    assert any("toxicity" in i for i in i2)
    print("      toxicity flagged:", i2)
    return True

if __name__ == "__main__":
    main()
