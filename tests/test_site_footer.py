import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("markdown", reason="build_site.py needs markdown; dev extra installs it")

ROOT = Path(__file__).resolve().parent.parent


def build():
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_site.py")],
                   cwd=ROOT, check=True, capture_output=True)
    return ROOT / "_site"


def test_every_page_says_how_to_run_it_on_your_own_log():
    """A page that explains a startup log and never says how to read yours is a page a
    reader closes. The pages are the only organic entry these notes have, so the command
    goes on all of them -- including the newest form, two recordings compared without
    their logs.
    """
    site = build()
    pages = sorted(site.glob("*.html"))
    assert pages, "no pages built"
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert text.count('<footer class="run">') == 1, page.name
        footer = text.split('<footer class="run">', 1)[1]
        assert "pip install servediff" in footer, page.name
        assert "servediff show serve.log" in footer, page.name
        assert "servediff diff older.json newer.json" in footer, page.name
        assert text.rstrip().endswith("</html>"), page.name
