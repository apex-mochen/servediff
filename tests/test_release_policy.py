"""The release itself is a shipped artifact: a version, a note, and an action that points at it.

These checks are cheap and they exist because this repository published 126 versions in thirty
days, 37 of them on one day. Nothing here can make the cadence slower; what they can do is make
sure that when a release does happen, the three places that must agree do agree.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEADING = re.compile(r"^## (.+)$", re.M)


def _current_version() -> str:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', text, re.M).group(1)


def test_the_changelog_opens_with_the_version_being_shipped():
    # A release body is taken verbatim from the changelog, so the first section has to be the
    # version in pyproject — otherwise the notes for 0.4.114 get published under 0.4.113.
    sections = HEADING.findall((REPO / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert sections[0].strip() == _current_version(), (
        f"changelog opens with {sections[0]!r}, package is {_current_version()}")


def test_no_version_is_documented_twice():
    # Two sections for one version means one of them was never published, and the release body
    # picked whichever came first.
    names = [s.strip() for s in HEADING.findall((REPO / "CHANGELOG.md").read_text(encoding="utf-8"))]
    seen, dupes = {}, []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        if seen[name] == 2:
            dupes.append(name)
    assert not dupes, f"these versions have more than one section: {dupes}"


def test_the_release_policy_is_written_where_a_releaser_looks():
    # The policy's value is that it is read before tagging, not after. Both triggers and the
    # seven-day rule have to survive an edit, or the file is decoration.
    policy = (REPO / "docs" / "releasing.md").read_text(encoding="utf-8")
    assert "capability lands" in policy or "A capability lands" in policy
    assert "seven days" in policy
    assert "Do not ship" in policy
