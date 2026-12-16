import os,sys
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_tool_layer():
    assert main.main() is True
