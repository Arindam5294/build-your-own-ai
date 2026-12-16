
"""A structured tool-calling layer: NL intent -> validated tool call -> execution."""
import json, re

TOOLS = {
 "send_email": {"run": lambda args: f"email queued to {args['to']}",
                "schema": {"type":"object",
                           "properties":{"to":{"type":"string"},"subject":{"type":"string"}},
                           "required":["to"]}},
 "set_timer":  {"run": lambda args: f"timer set for {args['seconds']}s",
                "schema": {"type":"object",
                           "properties":{"seconds":{"type":"number"}},
                           "required":["seconds"]}},
 "lookup":     {"run": lambda args: f"lookup result for {args['query']}",
                "schema": {"type":"object",
                           "properties":{"query":{"type":"string"}},
                           "required":["query"]}},
}

def extract_intent(text):
    low=text.lower()
    if "email" in low and ("send" in low or "to" in low):
        tool="send_email"
        to=re.search(r"to\s+(\w+)", low)
        subj=re.search(r"subject\s+(\w.*?)(?:\s+(?:and|with)|$)", low)
        args={}
        if to: args["to"]=to.group(1)
        if subj: args["subject"]=subj.group(1).strip()
        return tool,args
    if "timer" in low:
        m=re.search(r"(\d+)\s*seconds?", low)
        return "set_timer", {"seconds": int(m.group(1)) if m else None}
    if "lookup" in low or "search" in low:
        return "lookup", {"query": re.sub(r"(lookup|search)\s+","", low).strip()}
    return None, {}

def validate(tool, args):
    schema=TOOLS[tool]["schema"]; errs=[]
    for r in schema.get("required",[]):
        if r not in args or args[r] is None: errs.append(f"missing required '{r}'")
    for k,v in args.items():
        if k=="seconds" and not isinstance(v,(int,float)): errs.append("seconds must be a number")
        if k in ("to","subject","query") and not isinstance(v,str): errs.append(f"{k} must be a string")
    return errs

def call_layer(text):
    tool,args = extract_intent(text)
    if tool is None: return ("error", "no tool matched")
    errs = validate(tool, args)
    if errs: return ("validation_error", errs)
    result = TOOLS[tool]["run"](args)
    return (tool, result)

def main():
    t,res = call_layer("send an email to bob with subject hello")
    print("[13] intent ->", t, "|", res)
    assert t=="send_email" and "bob" in res
    t2,res2 = call_layer("set a timer for 30 seconds")
    assert res2=="timer set for 30s"
    # negative: timer with no seconds -> validation error
    t3,res3 = call_layer("set a timer now")
    print("      invalid call ->", t3, res3)
    assert t3=="validation_error"
    return True

if __name__ == "__main__":
    main()
