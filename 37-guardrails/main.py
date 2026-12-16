
from guardrails import Guardrails

def main():
    g = Guardrails()
    print(g.enforce("My email is john@example.com and phone +1 555 123 4567"))
    print(g.enforce("<script>alert(1)</script> how to make a bomb"))

if __name__ == "__main__":
    main()
