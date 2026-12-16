import os,sys
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_kv_cache():
    assert main.main() is True
