"""config.toml is found next to the code (a checkout) or, for an installed package, from the working directory."""
from pathlib import Path

import pytest

import config_loader


def test_checkout_config_found_next_to_the_code():
    assert config_loader._project_root() == Path(config_loader.__file__).resolve().parent


def test_installed_package_uses_the_working_directory(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    site.mkdir()
    project = tmp_path / "project" / "sub"
    project.mkdir(parents=True)
    (tmp_path / "project" / "config.toml").write_text("[paths]\n")
    monkeypatch.chdir(project)
    assert config_loader._project_root(start=site) == tmp_path / "project"


def test_no_config_anywhere_is_a_clear_error(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    site.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with pytest.raises(FileNotFoundError, match="config.toml"):
        config_loader._project_root(start=site)
