#!/usr/bin/env python3
"""Repair baez notes corrupted by the frontmatter-blind summary inserter.

See issue #3 / PR #4 for the underlying bug. This script repairs files that
were already written to disk in the broken shape. It performs pure text
manipulation — no Granola or Anthropic API calls — and writes a timestamped
backup of every original before mutating anything.

Usage:
    python3 scripts/repair_legacy_summary_insertions.py <granola_dir>
    python3 scripts/repair_legacy_summary_insertions.py <granola_dir> --apply

Without ``--apply`` the script prints the list of broken files and exits.

A baez file written before the fix has this shape:

    ---
    {yaml fields}
    generator: baez
    ## Summary          <- duplicate empty heading (Bug 2)

    ## Summary          <- real summary heading
    - bullet ...
    {summary sections}
    <!-- baez-entities  <- may be truncated (Bug 3)
    {json}
    ---                 <- displaced closing fence

    # Title
    _meta_
    #granola

    ---

    {transcript}

The repair rewrites each file as:

    ---
    {yaml fields ending with generator: baez}
    ---

    # Title
    _meta_
    #granola

    ## Summary
    - bullet ...
    {summary sections}

    ---

    {transcript}

Files that don't match the broken pattern are skipped. A timestamped backup
of every original is written before any file is modified.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SEPARATOR = "\n---\n"
ENTITY_OPEN = "<!-- baez-entities"
SUMMARY_HEADING = "\n## Summary\n"


class RepairError(Exception):
    pass


def detect_broken(content: str) -> bool:
    """A file is broken iff a `## Summary` heading appears inside the YAML
    frontmatter block — i.e. before the first body-level `---` separator."""
    if not content.startswith("---\n"):
        return False
    summary_pos = content.find(SUMMARY_HEADING)
    if summary_pos < 0:
        return False
    # Find the closing fence of frontmatter the way the buggy inserter would
    # have: the first `\n---\n` in the whole file. If the summary heading is
    # BEFORE that fence position, this file has the bug.
    first_sep = content.find(SEPARATOR)
    if first_sep < 0:
        return False
    return summary_pos < first_sep


def clean_summary(summary_text: str) -> str:
    """Strip the duplicate `## Summary` heading and any truncated entity block."""
    # Bug 2: leading "## Summary\n\n## Summary\n" -> "## Summary\n"
    summary_text = re.sub(
        r"^## Summary\s*\n+\s*## Summary\s*\n",
        "## Summary\n",
        summary_text,
        count=1,
    )

    # Bug 3 fallout: strip a truncated `<!-- baez-entities` block. If the
    # closing `-->` exists, keep it (the block is well-formed); else strip
    # from the opener to end of summary text.
    open_idx = summary_text.find(ENTITY_OPEN)
    if open_idx >= 0:
        close_idx = summary_text.find("-->", open_idx)
        if close_idx < 0:
            summary_text = summary_text[:open_idx].rstrip() + "\n"

    return summary_text.rstrip() + "\n"


def repair_content(content: str) -> str:
    """Reconstruct a broken file into its intended shape."""
    if not detect_broken(content):
        raise RepairError("file does not match the broken pattern")

    summary_pos = content.find(SUMMARY_HEADING)
    frontmatter_head = content[:summary_pos].rstrip()

    first_sep = content.find(SEPARATOR, summary_pos)
    if first_sep < 0:
        raise RepairError("expected displaced closing fence after summary heading")
    displaced_summary = content[summary_pos + 1 : first_sep]

    after_first = first_sep + len(SEPARATOR)
    second_sep = content.find(SEPARATOR, after_first)
    if second_sep < 0:
        raise RepairError("expected body-level transcript separator")
    body_head = content[after_first:second_sep].strip()
    transcript = content[second_sep + len(SEPARATOR) :].lstrip("\n")

    cleaned_summary = clean_summary(displaced_summary).strip()

    return (
        f"{frontmatter_head}\n"
        f"---\n\n"
        f"{body_head}\n\n"
        f"{cleaned_summary}\n\n"
        f"---\n\n"
        f"{transcript}"
    )


def validate_repaired(content: str) -> None:
    """Quick sanity checks on the repaired file."""
    if not content.startswith("---\n"):
        raise RepairError("repaired file does not start with frontmatter")
    after_open = content[4:]
    close_pos = after_open.find(SEPARATOR)
    if close_pos < 0:
        raise RepairError("repaired file has no frontmatter closing fence")
    frontmatter_yaml = after_open[:close_pos]
    if "## Summary" in frontmatter_yaml:
        raise RepairError("repaired frontmatter still contains a `## Summary` heading")
    if content.count("## Summary") != 1:
        raise RepairError(
            f"repaired file has {content.count('## Summary')} `## Summary` headings, expected 1"
        )


def find_candidates(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        try:
            content = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        if detect_broken(content):
            candidates.append(path)
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair baez summary-insertion damage.")
    parser.add_argument(
        "root",
        type=Path,
        help="Granola directory (the `Granola/` folder inside your Obsidian vault)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply repairs. Without this flag, only reports what would change.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Directory to copy originals into before writing. "
        "Default: <root>/.baez/repair-backup-YYYYMMDDTHHMMSSZ",
    )
    args = parser.parse_args()

    root: Path = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2

    candidates = find_candidates(root)
    print(f"found {len(candidates)} broken file(s) under {root}")
    for path in candidates:
        print(f"  {path.relative_to(root)}")

    if not candidates:
        return 0

    if not args.apply:
        print("\ndry run — re-run with --apply to write changes.")
        return 0

    backup_dir = args.backup_dir
    if backup_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = root / ".baez" / f"repair-backup-{stamp}"
    backup_dir = backup_dir.expanduser().resolve()
    backup_dir.mkdir(parents=True, exist_ok=False)
    print(f"\nbacking up originals to {backup_dir}")

    failures: list[tuple[Path, str]] = []
    for path in candidates:
        rel = path.relative_to(root)
        backup_path = backup_dir / rel
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)

        try:
            original = path.read_text()
            repaired = repair_content(original)
            validate_repaired(repaired)
        except RepairError as exc:
            failures.append((path, str(exc)))
            print(f"  SKIP  {rel}: {exc}")
            continue

        path.write_text(repaired)
        print(f"  FIX   {rel}")

    print(f"\nrepaired {len(candidates) - len(failures)} / {len(candidates)} file(s)")
    if failures:
        print("failures:")
        for path, reason in failures:
            print(f"  {path}: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
