import os,sys
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_inference_engine():
    assert main.main() is True
