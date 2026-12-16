
from builder import AppBuilder

def main():
    b = AppBuilder()
    d = b.build("a CLI calculator that evaluates arithmetic expressions", "/tmp/mycapp")
    print("built at", d)
    print("run:", AppBuilder.run_cli(d, ["2+3*4"]))

if __name__ == "__main__":
    main()
