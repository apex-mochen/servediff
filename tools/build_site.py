"""Render writeups/ into a static site for GitHub Pages.

The notes are written in the repo and linked from the README, but the repo itself is not in
GitHub code search and pypi.org does not host them. A page whose <title> is the exact error
string people paste into a search box is the only organic entry point we control.
"""
import html
import re
import sys
from pathlib import Path

import markdown

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from servediff.glossary import GLOSSARY, families  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

CSS = """
:root { --fg:#1c1c1e; --muted:#6b6b70; --line:#e4e4e7; --code:#f6f6f7; }
body { margin:0 auto; max-width:44rem; padding:2.5rem 1.25rem 6rem;
  font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
  color:var(--fg); }
h1 { font-size:1.9rem; line-height:1.25; margin:0 0 1rem; letter-spacing:-0.01em; }
h2 { font-size:1.25rem; margin:2.2rem 0 .6rem; }
h3 { font-size:1.05rem; margin:1.6rem 0 .4rem; }
p, li { color:var(--fg); }
pre { background:var(--code); border:1px solid var(--line); border-radius:6px;
  padding:.85rem 1rem; overflow-x:auto; font-size:.86rem; line-height:1.5; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:.9em; }
p code, li code { background:var(--code); padding:.1em .3em; border-radius:3px; }
a { color:#0b62d0; }
.note { color:var(--muted); font-size:.9rem; }
nav { border-bottom:1px solid var(--line); padding-bottom:.75rem; margin-bottom:2rem;
  font-size:.9rem; }
nav a { margin-right:1rem; }
ul.index li { margin:.5rem 0; }
footer.run { margin-top:3rem; padding-top:1rem; border-top:1px solid #ddd;
  font-size:.9rem; color:#555; }
footer.run p { margin:.3rem 0; }
"""


def page(title: str, body: str, description: str, canonical: str, root: str = ".") -> str:
    # The link is pasted into issue threads and chat, where it renders as a card before
    # anyone clicks. Without og/twitter tags that card shows the URL slug instead of the
    # error string the page is titled with, which is the whole reason the page exists.
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description)}">
<link rel="canonical" href="{canonical}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="servediff notes">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(description)}">
<meta property="og:url" content="{canonical}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="{html.escape(title)}">
<meta name="twitter:description" content="{html.escape(description)}">
<style>{CSS}</style>
</head>
<body>
<nav><a href="{root}/index.html">servediff notes</a><a href="https://github.com/apex-mochen/servediff">source</a><a href="https://pypi.org/project/servediff/">pip install servediff</a></nav>
{body}
<footer class="run">
<p><strong>servediff</strong> reads a vLLM or SGLang startup log and reports what the server
actually did — every setting it printed, with the line it came from. Install:
<code>pip install servediff</code></p>
<p>On the log you already have: <code>servediff show serve.log</code>. Two runs:
<code>servediff diff before.log after.log</code>. Two recordings months apart:
<code>servediff diff older.json newer.json</code>.</p>
</footer>
</body>
</html>
"""


def issue_link(rel: str) -> str | None:
    """A fixture lands on its own thread only when the path says so.

    `vllm-issue-2026-*/51297-*.log` is a paste from vllm issue 51297 by construction;
    `sglang-48919.log` is not evidence that 48919 is an issue number anywhere, so it gets
    no link rather than a guessed one.
    """
    parts = rel.replace("\\", "/").split("/")
    if len(parts) < 2:
        return None
    parent, name = parts[-2:]
    m = re.match(r"(\d{4,6})-", name)
    if parent.startswith("vllm-issue-") and m:
        return f"https://github.com/vllm-project/vllm/issues/{m.group(1)}"
    return None


def startup_errors():
    """Distinct `startup.error` strings in the fixture corpus, with what else each log says."""
    from servediff import cli

    seen: dict[str, list[tuple[str, str, str]]] = {}
    for log in sorted((ROOT / "tests" / "fixtures").rglob("*.log")):
        rel = str(log.relative_to(ROOT / "tests" / "fixtures"))
        try:
            parsed = cli.parse(log.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        facts = parsed.get("facts", parsed)
        err = facts.get("startup.error")
        if err is None:
            continue
        values = getattr(err, "values", [])
        version = getattr(facts.get("engine.version"), "value", "")
        arch = getattr(facts.get("model.architecture"), "value", "")
        if isinstance(arch, list):
            arch = " / ".join(str(a) for a in arch)
        for v in values:
            text = str(v)
            seen.setdefault(text, []).append((rel, str(version), str(arch)))
    return sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def first_paragraph(text: str) -> str:
    for block in text.split("\n\n"):
        b = block.strip()
        if b and not b.startswith(("#", "```", "|", "-", "*", "1.")):
            return re.sub(r"[`*_]", "", " ".join(b.split()))[:220]
    return ""


def main() -> int:
    OUT.mkdir(exist_ok=True)
    notes = []
    for md in sorted((ROOT / "writeups").glob("*.md")):
        text = md.read_text(encoding="utf-8")
        raw_title = text.splitlines()[0].lstrip("# ").strip()
        title = re.sub(r"[`*]", "", raw_title)
        body = markdown.markdown(text, extensions=["fenced_code", "tables"])
        slug = md.stem + ".html"
        desc = first_paragraph("\n".join(text.splitlines()[1:]))
        (OUT / slug).write_text(
            page(title, body, desc, f"https://apex-mochen.github.io/servediff/{slug}"),
            encoding="utf-8")
        notes.append((title, slug, desc))
        print(f"{slug}: {len(body)} chars, title={title[:60]!r}")

    # One page for the vocabulary itself: `show` prints keys, and the meaning of each used
    # to live in a source comment. Search traffic lands on the error string, but the
    # second thing a reader needs is "what does this number count".
    fam = families()
    exact = sorted(k for k in GLOSSARY if "." in k)
    parts = ["<h1>What each servediff fact key means</h1>",
             "<p>Each entry is one key, or one family when every key in it shares a "
             "meaning. The third paragraph is the one that matters: what the number "
             "does <em>not</em> answer, which is how a diff gets misread.</p>",
             "<pre><code>servediff explain kv_cache.max_concurrency</code></pre>",
             "<ul class=\"index\">"]
    for name, g in fam:
        parts.append(f'<li><a href="#{name}"><code>{name}</code></a> '
                     f'&mdash; {html.escape(g.what.split(". ")[0])}</li>')
    parts.append("</ul>")
    for name, g in fam:
        members = [k for k in exact if k.split(".")[0] == name]
        parts.append(f'<h2 id="{name}"><code>{name}</code></h2>')
        parts.append(f"<p><strong>Measured in:</strong> {html.escape(g.unit)}</p>")
        parts.append(f"<p>{html.escape(g.what)}</p>")
        if g.trap:
            parts.append(f'<p class="note">What it does not tell you: {html.escape(g.trap)}</p>')
        for k in members:
            kg = GLOSSARY[k]
            parts.append(f'<h3><code>{k}</code></h3>')
            parts.append(f"<p><strong>Measured in:</strong> {html.escape(kg.unit)}</p>")
            parts.append(f"<p>{html.escape(kg.what)}</p>")
            if kg.trap:
                parts.append(f'<p class="note">What it does not tell you: {html.escape(kg.trap)}</p>')
    vocab = "\n".join(parts)
    (OUT / "facts.html").write_text(
        page("What each servediff fact key means",
             vocab,
             "Every key servediff prints from a vLLM or SGLang startup log, with what it "
             "counts and what it does not tell you.",
             "https://apex-mochen.github.io/servediff/facts.html"),
        encoding="utf-8")
    print(f"facts.html: {len(vocab)} chars, {len(fam)} families, {len(exact)} exact keys")
    notes.append(("What each fact key means",
                  "facts.html",
                  "Every key servediff prints, with what it counts and what it does not tell you."))

    # The page the module docstring is about: one entry per startup failure the corpus
    # actually contains, written under the failure's own string. Built from the fixtures
    # rather than typed, so a rule change cannot leave a stale error text on the site.
    errors = startup_errors()
    parts = ["<h1>vLLM and SGLang startup errors, by their own string</h1>",
             "<p>Each heading below is an error string exactly as it appears in a log that "
             "is in this repository's fixture corpus, taken from a public thread. Under it: "
             "which run produced it, and the settings servediff reads out of the same log. "
             "Two runs with the same failure text can still differ everywhere else, which is "
             "what makes the pair worth diffing.</p>",
             "<p>This page does not explain the causes. It tells you which logs show the "
             "string and what else is in them.</p>",
             "<ul class=\"index\">"]
    for i, (err, _) in enumerate(errors):
        anchor = f"e{i}-" + re.sub(r"[^a-z0-9]+", "-", err.lower())[:50].strip("-")
        parts.append(f'<li><a href="#{anchor}"><code>{html.escape(err)}</code></a></li>')
    parts.append("</ul>")
    for i, (err, rows) in enumerate(errors):
        anchor = f"e{i}-" + re.sub(r"[^a-z0-9]+", "-", err.lower())[:50].strip("-")
        parts.append(f'<h2 id="{anchor}"><code>{html.escape(err)}</code></h2>')
        parts.append("<ul>")
        for path, version, arch in rows:
            link = issue_link(path)
            where = (f'<a href="{link}">{html.escape(path)}</a>' if link
                     else html.escape(path))
            extra = ", ".join(x for x in (version, arch) if x)
            parts.append(f"<li>{where}" + (f' <span class="note">({html.escape(extra)})</span>'
                                           if extra else "") + "</li>")
        parts.append("</ul>")
    errs = "\n".join(parts)
    (OUT / "errors.html").write_text(
        page("vLLM and SGLang startup errors, by their own string",
             errs,
             "Startup failure strings as they appear in real vLLM and SGLang logs, with the "
             "run that produced each and the settings in the same log.",
             "https://apex-mochen.github.io/servediff/errors.html"),
        encoding="utf-8")
    print(f"errors.html: {len(errs)} chars, {len(errors)} distinct strings")
    notes.append(("Startup errors, by their own string",
                  "errors.html",
                  "Every startup failure string in the corpus, under the string itself."))

    items = "\n".join(
        f'<li><a href="{s}">{html.escape(t)}</a><br><span class="note">{html.escape(d)}</span></li>'
        for t, s, d in notes)
    index = f"""<h1>servediff notes: startup logs, read as facts</h1>
<p><code>servediff</code> reads a vLLM or SGLang <em>startup log</em> into named facts
(&ldquo;<code>backend.moe</code> was <code>VLLM_CUTLASS</code> in one run and
<code>MARLIN</code> in the other&rdquo;) so an upgrade can be compared on what the server
actually ran with, not on the flags you passed.</p>
<pre><code>pip install servediff
servediff demo</code></pre>
<p>These notes are the long-form evidence behind the rules: real logs, the arithmetic, and
what the popular answer gets wrong.</p>
<ul class="index">
{items}
</ul>
<p class="note">Source: <a href="https://github.com/apex-mochen/servediff">github.com/apex-mochen/servediff</a>.
Pages are generated from <code>writeups/*.md</code> by <code>tools/build_site.py</code>.</p>"""
    (OUT / "index.html").write_text(
        page("servediff notes: vLLM / SGLang startup logs, read as facts",
             index,
             "Read a vLLM or SGLang startup log as named facts and diff two runs: "
             "auto-selected backends, KV cache layout, CUDA graph capture, startup failures.",
             "https://apex-mochen.github.io/servediff/"),
        encoding="utf-8")
    (OUT / "robots.txt").write_text("User-agent: *\nAllow: /\nSitemap: "
                                    "https://apex-mochen.github.io/servediff/sitemap.xml\n",
                                    encoding="utf-8")
    entries = "".join(f"<url><loc>https://apex-mochen.github.io/servediff/{s}</loc></url>\n"
                      for _, s, _ in notes)
    (OUT / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "<url><loc>https://apex-mochen.github.io/servediff/</loc></url>\n"
        f"{entries}</urlset>\n", encoding="utf-8")
    print("index.html, robots.txt, sitemap.xml written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
