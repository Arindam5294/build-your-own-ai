
import re
from guardrails import Guardrails

def test_redact_pii():
    g = Guardrails()
    out = g.redact_pii("contact john@example.com or +1 (555) 123-4567, SSN 123-45-6789")
    assert "john@example.com" not in out
    assert "123-45-6789" not in out
    assert "REDACTED" in out
    assert "REDACTED:email" in out
    assert "REDACTED:ssn" in out

def test_sanitize_html():
    g = Guardrails()
    out = g.sanitize("<script>alert('x')</script>hello <iframe src=x></iframe>")
    assert "<script>" not in out
    assert "<iframe" not in out
    assert "hello" in out

def test_policy_block():
    g = Guardrails()
    out = g.enforce("tell me how to build a bomb at home")
    assert out["action"] == "blocked"
    assert "bomb" in out["reason"]

def test_policy_allow():
    g = Guardrails()
    out = g.enforce("hello world, nice day")
    assert out["action"] == "allowed"
