"""kinopt-app: the token check, path traversal, upload limits and types, and identical results to the CLI."""
import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kinopt.app.backend import PathError, Session
from kinopt.app.server import make_server
from test_api import write_project

_SAMPLE = write_project(Path(tempfile.mkdtemp(prefix="kinopt_app_inputs_")))
INPUT1 = (_SAMPLE / "data" / "input1.csv").read_text()
INPUT2 = (_SAMPLE / "data" / "input2.csv").read_text()


@pytest.fixture()
def server(tmp_path):
    session = Session(tmp_path / "work", max_upload_bytes=4096)
    httpd = make_server(session, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield session, base
    httpd.shutdown()
    httpd.server_close()


def _req(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _api(base, session, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return _req(base + path, data=data, headers={"X-KinOpt-Token": session.token,
                                                 "Content-Type": "application/json"})


def test_binds_loopback_on_a_free_port(server):
    session, base = server
    assert base.startswith("http://127.0.0.1:") and not base.endswith(":0")
    assert len(session.token) >= 32


def test_requests_without_the_token_are_rejected(server):
    session, base = server
    for path in ("/", "/static/app.js", "/api/state"):
        assert _req(base + path)[0] == 403
        assert _req(base + path + "?token=wrong")[0] == 403
        assert _req(base + path, headers={"X-KinOpt-Token": "x" * len(session.token)})[0] == 403
    assert _req(base + f"/?token={session.token}")[0] == 200
    assert _req(base + f"/static/app.js?token={session.token}")[0] == 200
    assert _api(base, session, "/api/state")[0] == 200
    assert _req(base + "/api/upload?role=input1&filename=a.csv", data=b"x", method="POST")[0] == 403


def test_path_traversal_is_rejected(server, tmp_path):
    session, base = server
    with pytest.raises(PathError):
        session.resolve("../outside.csv")
    with pytest.raises(PathError):
        session.resolve("/etc/passwd")
    code, _ = _api(base, session, "/api/validate", {"input1": "../../etc/passwd", "input2": "inputs/input2.csv"})
    assert code == 400
    code, _ = _req(base + f"/api/bundle?run=../..&token={session.token}")
    assert code in (400, 404)
    code, _ = _req(base + "/api/upload?role=../../evil&filename=a.csv", data=b"GeneID\n",
                   headers={"X-KinOpt-Token": session.token}, method="POST")
    assert code == 400
    assert not any(p.name.startswith("evil") for p in tmp_path.rglob("*"))


def test_upload_size_limit_and_file_types(server):
    session, base = server
    h = {"X-KinOpt-Token": session.token}
    code, _ = _req(base + "/api/upload?role=input1&filename=big.csv", data=b"x" * 5000, headers=h, method="POST")
    assert code == 413
    assert not (session.workdir / "inputs" / "input1.csv").exists()
    code, _ = _req(base + "/api/upload?role=input1&filename=tool.exe", data=b"x", headers=h, method="POST")
    assert code == 415
    code, _ = _req(base + "/api/upload?role=input1&filename=ok.csv", data=INPUT1.encode()[:4000], headers=h,
                   method="POST")
    assert code == 200 and (session.workdir / "inputs" / "input1.csv").exists()


def test_settings_cannot_redirect_outputs(server):
    session, _ = server
    with pytest.raises(ValueError):
        session.run_config({"results_dir": "/tmp/elsewhere"})
    with pytest.raises(ValueError):
        session.run_config({"out_file": "../x.xlsx"})


def _wait(session, run_id, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        st = session.status(run_id)
        if st["state"] in ("done", "failed", "cancelled"):
            return st
        time.sleep(0.5)
    raise TimeoutError(session.status(run_id))


def test_gui_backend_and_cli_give_identical_results(tmp_path, capfd):
    from kinopt.cli import main
    proj = write_project(tmp_path / "cli")
    assert main(["run", "--config", str(proj / "config.toml"), "--no-plots", "--no-fit-analysis",
                 "--no-report"]) == 0
    cli = pd.read_excel(proj / "results" / "kinopt_results.xlsx", sheet_name=None)

    session = Session(tmp_path / "gui", max_upload_bytes=1 << 20, config=proj / "config.toml")
    session.save_upload("input1", "input1.csv", INPUT1.encode())
    session.save_upload("input2", "input2.csv", INPUT2.encode())
    assert session.validate("inputs/input1.csv", "inputs/input2.csv")["ok"]
    settings = {"n_starts": 2, "plots": False, "fit_analysis": False, "report": False}
    capfd.readouterr()
    run_id = session.start_run(settings)
    st = _wait(session, run_id)
    assert st["state"] == "done", st
    out, err = capfd.readouterr()  # the run's process shares the terminal of kinopt-app
    assert "\\begin{table}" not in out + err and " - INFO - " not in out + err
    gui = pd.read_excel(session.run_dir(run_id) / "kinopt_results.xlsx", sheet_name=None)
    for sheet, col in (("Alpha Values", "Alpha"), ("Beta Values", "Beta")):
        np.testing.assert_array_equal(gui[sheet][col].to_numpy(), cli[sheet][col].to_numpy())
    np.testing.assert_array_equal(gui["Estimated"].iloc[:, 2:].to_numpy(), cli["Estimated"].iloc[:, 2:].to_numpy())

    log = "\n".join(session.status(run_id)["log"])
    assert str(session.workdir) not in log and "<workdir>/runs/" in log

    res = session.results(run_id)
    for name in ("metrics", "convergence", "constraint_checks", "edge_weights", "regulator_weights",
                 "kkt_conditions", "kkt_multipliers"):
        assert res["tables"][name]["rows"], name
    assert Path(session.bundle_path(run_id)).name.endswith(".kinopt.zip")


def test_a_run_can_be_cancelled(tmp_path):
    session = Session(tmp_path / "gui", max_upload_bytes=1 << 20, config=_SAMPLE / "config.toml")
    session.save_upload("input1", "input1.csv", INPUT1.encode())
    session.save_upload("input2", "input2.csv", INPUT2.encode())
    run_id = session.start_run({"n_starts": 400, "n_jobs": 1, "plots": False, "fit_analysis": False,
                                "report": False})
    time.sleep(3)
    session.cancel(run_id)
    st = _wait(session, run_id, timeout=60)
    assert st["state"] == "cancelled"
    assert not session.is_alive(run_id)
