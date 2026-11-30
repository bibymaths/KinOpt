"""GitHub workflows: tests run on pushes and pull requests; Pages builds and deploys in separate jobs."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    return data, data.get("on", data.get(True))  # YAML 1.1 reads the key `on` as True


def test_test_workflow_runs_on_push_and_pull_request():
    data, on = _load("test.yml")
    assert "pull_request" in on and "push" in on
    steps = " ".join(str(s.get("run", "")) for job in data["jobs"].values() for s in job["steps"])
    for command in ("check-import", "pixi run -e dev test", "docs-build"):
        assert command in steps, command


def test_pages_deploy_runs_in_its_own_job_after_the_upload():
    data, _ = _load("deploy-docs.yml")
    jobs = data["jobs"]
    build = next(j for j in jobs.values() if any("upload-pages-artifact" in str(s.get("uses", "")) for s in j["steps"]))
    deploy_name, deploy = next((n, j) for n, j in jobs.items()
                               if any("deploy-pages" in str(s.get("uses", "")) for s in j["steps"]))
    assert deploy is not build
    build_name = next(n for n, j in jobs.items() if j is build)
    assert deploy.get("needs") in (build_name, [build_name])
    assert deploy["environment"]["name"] == "github-pages"
