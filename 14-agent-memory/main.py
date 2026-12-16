
import numpy as np
from memory import SemanticMemory

def main():
    m = SemanticMemory(dim=4)
    m.store("alpha dog", [1,0,0,0]); m.store("beta cat", [0,1,0,0])
    print(m.query([0.9,0.1,0,0], k=2))

if __name__ == "__main__":
    main()
