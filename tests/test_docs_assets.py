"""The background figures page and its images are removed from the repository, the docs and the licence notes."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_background_page_and_images_are_gone():
    assert not (ROOT / "docs" / "assets" / "background").exists()
    tracked = subprocess.run(["git", "ls-files", "docs/assets/background"], cwd=ROOT, capture_output=True, text=True)
    assert tracked.stdout.strip() == ""


def test_no_mention_in_licence_notes_or_docs():
    files = [ROOT / "THIRD_PARTY.md", ROOT / "LICENSE-docs.md", ROOT / "zensical.toml"]
    files += [p for p in (ROOT / "docs").rglob("*.md") if p.name != "CHANGELOG.md"]
    for path in files:
        text = path.read_text()
        assert "background" not in text.lower() and "Macek" not in text, path
