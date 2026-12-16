import argparse, os

TEMPLATES = {
    "api": lambda n: 'from fastapi import FastAPI\napp = FastAPI()\n@app.get("/")\ndef root(): return {"message": "%s"}\n' % n,
    "cli": lambda n: "import argparse\np = argparse.ArgumentParser(prog='%s')\np.add_argument('--name')\nargs = p.parse_args()\nprint('hello', args.name)\n" % n,
    "web": lambda n: "import streamlit as st\nst.title('%s')\nst.write('Your app scaffold')\n" % n,
}

class AppBuilder:
    def build(self, name, kind="cli", outdir="."):
        code = TEMPLATES[kind](name)
        path = os.path.join(outdir, name + ".py")
        open(path, "w").write(code)
        return path

if __name__ == "__main__":
    print(AppBuilder().build("myapp", "api"))
