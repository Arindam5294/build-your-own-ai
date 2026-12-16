
from bench import benchmark

def main():
    for k, v in benchmark().items():
        print(k, v)

if __name__ == "__main__":
    main()
