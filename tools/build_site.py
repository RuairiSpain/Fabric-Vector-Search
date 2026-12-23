#!/usr/bin/env python3
"""Build and publish the static documentation site."""
from __future__ import annotations

import argparse
import html
import posixpath
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

try:
    import markdown
except ImportError as exc:
    raise SystemExit("Install the site builder dependency: python -m pip install -r tools/requirements-site.txt") from exc


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
OUTPUT = SITE / "_site"
TEMPLATE = SITE / "templates" / "page.html"
ASSETS = SITE / "assets"
MARKER = ".generated-site"
MERMAID = re.compile(r'<pre><code class="language-mermaid">(.*?)</code></pre>', re.DOTALL)
MARKDOWN_LINK = re.compile(r"(?<!!)\]\(([^)]+)\)")
GITHUB_SOURCE = "https://github.com/RuairiSpain/Fabric-Vector-Search"


@dataclass(frozen=True)
class Page:
    source: Path
    target: Path
    title: str
    group: str


def title_for(source: Path) -> str:
    text = source.read_text(encoding="utf-8")
    match = re.search(r"^#\s+(.+?)\s*$", text, re.MULTILINE)
    if not match:
        raise ValueError(f"{source.relative_to(ROOT)} has no top-level Markdown heading")
    return match.group(1).strip().strip("`")


def pages() -> list[Page]:
    sources = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    sources.extend(sorted((ROOT / "docs").rglob("*.md")))
    samples = ROOT / "samples" / "foundry_hosted_agent" / "README.md"
    if samples.exists():
        sources.append(samples)

    result = []
    for source in sources:
        relative = source.relative_to(ROOT)
        if relative == Path("docs/search/00-project-overview.md"):
            target, group = Path("index.html"), "Start here"
        elif relative == Path("README.md"):
            target, group = Path("project-readme.html"), "Project"
        elif relative == Path("CHANGELOG.md"):
            target, group = Path("changelog.html"), "Project"
        elif relative.parts[0] == "docs":
            target = Path("docs", *relative.parts[1:]).with_suffix(".html")
            group = "Search guides" if relative.parts[1] == "search" else "Vector indexing"
        else:
            target, group = Path("samples/foundry_hosted_agent/README.html"), "Examples"
        result.append(Page(source, target, title_for(source), group))
    return result


def href_for(source: Path, url: str, targets: dict[Path, Path], current: Path) -> str:
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return url
    destination = (source.parent / unquote(parsed.path)).resolve()
    try:
        relative = destination.relative_to(ROOT)
    except ValueError:
        return url
    target = targets.get(relative)
    if target is not None:
        href = posixpath.relpath(target.as_posix(), current.parent.as_posix())
        return href + (("#" + parsed.fragment) if parsed.fragment else "")
    if destination.exists():
        kind = "tree" if destination.is_dir() else "blob"
        suffix = ("#" + parsed.fragment) if parsed.fragment else ""
        return f"{GITHUB_SOURCE}/{kind}/main/{relative.as_posix()}{suffix}"
    return url


def render_markdown(page: Page, target_map: dict[Path, Path], output_target: Path) -> str:
    text = page.source.read_text(encoding="utf-8")
    text = MARKDOWN_LINK.sub(lambda match: "](" + href_for(
        page.source, match.group(1), target_map, output_target) + ")", text)
    rendered = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
        output_format="html5",
    )
    return MERMAID.sub(r'<pre class="mermaid">\1</pre>', rendered)


def nav_for(pages_: list[Page], active: Path, output_target: Path) -> str:
    groups: dict[str, list[Page]] = {}
    for page in pages_:
        groups.setdefault(page.group, []).append(page)
    parts = []
    order = {"Start here": 0, "Search guides": 1, "Vector indexing": 2, "Project": 3, "Examples": 4}
    for group in sorted(groups, key=lambda value: order.get(value, 99)):
        items = groups[group]
        parts.append(f'<section class="nav-group"><h2 class="nav-group-title">{html.escape(group)}</h2>')
        for item in items:
            href = posixpath.relpath(item.target.as_posix(), output_target.parent.as_posix())
            current = " active" if item.target == active else ""
            aria_current = ' aria-current="page"' if current else ""
            parts.append(f'<a class="{current.strip()}" href="{html.escape(href, quote=True)}"'
                         f'{aria_current}>{html.escape(item.title)}</a>')
        parts.append("</section>")
    return "\n".join(parts)


def build(output: Path = OUTPUT) -> int:
    output = output.resolve()
    pages_ = pages()
    target_map = {page.source.relative_to(ROOT): page.target for page in pages_}
    if output.exists():
        marker = output / MARKER
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != "fabric-search generated site":
            raise RuntimeError(f"Refusing to overwrite unmarked output directory: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    template = TEMPLATE.read_text(encoding="utf-8")
    for page in pages_:
        destination = output / page.target
        destination.parent.mkdir(parents=True, exist_ok=True)
        root_prefix = posixpath.relpath(".", destination.parent.relative_to(output).as_posix() or ".")
        if root_prefix == ".":
            root_prefix = "."
        hero = ""
        if page.target == Path("index.html"):
            hero = (
                '<section class="hero"><div class="hero-copy">'
                '<p class="hero-kicker">Microsoft Fabric · Python SDK</p>'
                '<p class="hero-title">A focused search toolkit for your data.</p>'
                '<p>Build indexes, retrieve relevant passages and keep control of identity and data.</p>'
                '</div><img src="./assets/falcon.png" alt="Friendly falcon mascot looking at a vector target"></section>'
            )
        document = template.replace("{{TITLE}}", html.escape(page.title))
        document = document.replace("{{ROOT}}", root_prefix)
        document = document.replace("{{NAV}}", nav_for(pages_, page.target, page.target))
        document = document.replace("{{HERO}}", hero)
        document = document.replace("{{CONTENT}}", render_markdown(page, target_map, page.target))
        destination.write_text(document, encoding="utf-8")

    for asset in ASSETS.iterdir():
        if asset.is_file():
            target = output / "assets" / asset.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, target)
    (output / MARKER).write_text("fabric-search generated site\n", encoding="utf-8")
    return len(pages_)


def check() -> None:
    with tempfile.TemporaryDirectory(prefix="fabric-search-site-") as directory:
        output = Path(directory) / "site"
        count = build(output)
        index = (output / "index.html").read_text(encoding="utf-8")
        required = ("SearchClient", "Vector search with a filter", "sequenceDiagram", "aria-label=\"Documentation\"")
        missing = [text for text in required if text not in index]
        if missing:
            raise RuntimeError(f"Generated landing page is missing required content: {missing}")
        expected = [page.target for page in pages()]
        missing_pages = [str(path) for path in expected if not (output / path).is_file()]
        if missing_pages:
            raise RuntimeError(f"Some Markdown pages were not generated: {missing_pages}")
        if not (output / "assets" / "falcon.png").is_file():
            raise RuntimeError("The generated site is missing the project mascot and icon")
        print(f"Site check passed: {count} Markdown pages rendered to {output}")


def publish(ref: str) -> None:
    check()
    subprocess.run(["gh", "auth", "status"], cwd=ROOT, check=True)
    subprocess.run(["gh", "workflow", "run", "pages.yml", "--ref", ref], cwd=ROOT, check=True)
    print(f"Triggered GitHub Pages deployment from {ref}. Check the pages workflow run in Actions.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="render Markdown into site/_site")
    build_parser.add_argument("--output", type=Path, default=OUTPUT)
    commands.add_parser("check", help="build in a temporary directory and verify required pages")
    publish_parser = commands.add_parser("publish", help="trigger a GitHub Pages build from a pushed ref")
    publish_parser.add_argument("--ref", default="main", help="branch or tag already pushed to GitHub")
    args = parser.parse_args()
    if args.command == "build":
        print(f"Built {build(args.output)} pages in {args.output}")
    elif args.command == "check":
        check()
    else:
        publish(args.ref)


if __name__ == "__main__":
    main()
