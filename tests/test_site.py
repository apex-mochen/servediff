import html

import pytest

pytest.importorskip("markdown", reason="build_site.py needs markdown; dev extra installs it")
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build():
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_site.py")],
                   cwd=ROOT, check=True, capture_output=True)
    return ROOT / "_site"


def test_every_writeup_gets_a_page_titled_with_its_first_line():
    """A note that renders nowhere is a note nobody reads. The page <title> is also the
    only organic search entry we control, so it has to be the headline, verbatim."""
    site = build()
    pages = sorted((ROOT / "writeups").glob("*.md"))
    assert pages, "no writeups to render"
    for md in pages:
        page = (site / (md.stem + ".html")).read_text(encoding="utf-8")
        title = re.search(r"<title>(.*?)</title>", page, re.S).group(1)
        headline = md.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        assert html.unescape(title) == re.sub(r"[`*]", "", headline), (md.name, title, headline)
        assert len(page) > 2_000, (md.name, len(page))


def test_the_sitemap_lists_every_page():
    site = build()
    sitemap = (site / "sitemap.xml").read_text(encoding="utf-8")
    for md in (ROOT / "writeups").glob("*.md"):
        assert f"/servediff/{md.stem}.html" in sitemap, md.name


def test_every_page_carries_its_own_title_and_url_for_link_previews():
    """The page is pasted into an issue thread before anyone clicks it. The preview card
    has to carry the error string and the page's own URL; without them a shared link
    renders as a slug, which is the one thing the title work was for."""
    site = build()
    for page in sorted(site.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        title = html.unescape(re.search(r"<title>(.*?)</title>", text, re.S).group(1))
        canonical = re.search(r'<link rel="canonical" href="(.*?)">', text).group(1)
        og_title = html.unescape(
            re.search(r'<meta property="og:title" content="(.*?)">', text, re.S).group(1))
        og_url = re.search(r'<meta property="og:url" content="(.*?)">', text, re.S).group(1)
        assert og_title == title, (page.name, og_title, title)
        assert og_url == canonical, (page.name, og_url, canonical)
        assert '<meta name="twitter:card" content="summary">' in text, page.name
