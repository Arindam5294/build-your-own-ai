
from builder import AppBuilder

def test_cli_calculator_runs():
    b = AppBuilder()
    d = b.build("a CLI calculator that evaluates arithmetic expressions", "/tmp/apptest_calc")
    out, err, rc = AppBuilder.run_cli(d, ["2+3*4"])
    assert rc == 0, err
    assert out == "14"

def test_flask_api_package_emitted():
    b = AppBuilder()
    d = b.build("a flask api server with a hello endpoint", "/tmp/apptest_api")
    import os
    assert os.path.exists(os.path.join(d, "app.py"))
    assert os.path.exists(os.path.join(d, "requirements.txt"))
