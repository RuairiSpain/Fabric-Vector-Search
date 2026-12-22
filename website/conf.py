"""Sphinx configuration of the website: a landing page and the Markdown guides of this repository.

    python -m pip install -r website/requirements.txt
    python -m sphinx -M html . _site -c website -W --keep-going      # then open _site/html/index.html

The guides stay plain Markdown that GitHub shows as it is. What only the website needs, the menu and links to files
that are not pages, is added here during the build. The first build downloads Mermaid, which draws the diagrams."""
import hashlib
import html
import importlib.util
import pathlib
import re
import urllib.request

from docutils import nodes
from docutils.parsers.rst import Directive
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from sphinx.errors import ExtensionError

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/RuairiSpain/Fabric-Vector-Search"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.min.js"
MERMAID_SHA256 = "581ed7d74bd9048d0e3a91363927d72ef22942d7722546b27f7cc29e35390eb8"


def numbered(folder):
    return sorted(p.relative_to(ROOT).with_suffix("").as_posix() for p in (ROOT / folder).glob("[0-9]*.md"))


# The menu. New numbered guides appear by themselves; the build fails when another page is missing here.
VECTOR_INDEX = numbered("docs")
MENU = {
    "Overview": VECTOR_INDEX[:2],
    "Search": ["docs/search/README", *numbered("docs/search")],
    "Vector index": VECTOR_INDEX[2:],
    "Project": ["samples/foundry_hosted_agent/README", "CHANGELOG"],
}

project = "fabric-search"
author = "the fabric-search contributors"
copyright = "2026, the fabric-search contributors. MIT licence"      # noqa: A001 - the name Sphinx expects
version = release = re.search(r'"(.+?)"', (ROOT / "src/fabric_search/_version.py").read_text(encoding="utf-8"))[1]

root_doc = "README"
include_patterns = ["README.md", "docs/**.md", "samples/**/README.md", "CHANGELOG.md"]
extensions = ["myst_parser"]
myst_heading_anchors = 4
myst_fence_as_directive = ["mermaid"]
highlight_language = "text"

html_theme = "furo"
html_title = "fabric-search"
html_baseurl = "https://ruairispain.github.io/Fabric-Vector-Search/"
html_favicon = "static/favicon.svg"
html_static_path = ["static"]
html_css_files = ["docs.css"]
templates_path = ["templates"]
html_additional_pages = {"index": "landing.html"}
html_copy_source = False
html_use_index = False
html_theme_options = {
    "announcement": f"Beta {release}: not tested on live Fabric yet",
    "source_repository": REPOSITORY, "source_branch": "main", "source_directory": "",
    "light_css_variables": {"color-brand-primary": "#0f766e", "color-brand-content": "#0f766e",
                            "color-brand-visited": "#0f766e"},
    "dark_css_variables": {"color-brand-primary": "#5eead4", "color-brand-content": "#5eead4",
                           "color-brand-visited": "#5eead4"},
}


class Mermaid(Directive):
    has_content = True

    def run(self):
        source = html.escape("\n".join(self.content))
        return [nodes.raw("", f'<pre class="mermaid">{source}</pre>', format="html")]


def prepare_page(app, docname, source):
    """Add the menu to the first page, and point links to files that are not pages at GitHub."""
    folder, pages = (ROOT / docname).parent, {root_doc, *(page for group in MENU.values() for page in group)}

    def link(match):
        path = (folder / match[1]).resolve()
        name = path.relative_to(ROOT).as_posix()
        if path.suffix == ".md" and name.removesuffix(".md") in pages:
            return match[0]
        return f"]({REPOSITORY}/{'tree' if path.is_dir() else 'blob'}/main/{name}"
    source[0] = re.sub(r"\]\((?!https?:|mailto:|#)([^)\s#]+)", link, source[0])
    if docname == root_doc:
        menu = {title: [f"/{page}" for page in group] for title, group in MENU.items()}
        menu["Overview"].insert(0, "Introduction <self>")
        source[0] += "".join(f"\n\n```{{toctree}}\n:hidden:\n:caption: {title}\n\n" + "\n".join(entries) + "\n```"
                             for title, entries in menu.items())


def page_scripts(app, pagename, templatename, context, doctree):
    if 'class="mermaid"' in context.get("body", ""):
        app.add_js_file("mermaid.min.js")
        app.add_js_file("diagrams.js")


def expected_speed():
    """Rows for the landing page from tools/latency_model.py: (vectors, exact search, vector index) in ms."""
    spec = importlib.util.spec_from_file_location("latency_model", ROOT / "tools/latency_model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return [(label, model.brute_force_ms(size, 8), model.first_page_ms(size, "balanced", 8, 10)["p50"])
            for size, label in (("1M", "1 million"), ("5M", "5 million"), ("10M", "10 million"), ("300M", "300 million"))]


def prepare_landing_page(app):
    guide = (ROOT / "docs/02-architecture.md").read_text(encoding="utf-8")
    app.config.html_context.update(diagram=re.search(r"```mermaid\n(.*?)```", guide, re.S)[1], speed=expected_speed(),
                                   repository=REPOSITORY)
    app.builder.templates.environment.filters["python"] = lambda code: highlight(
        code.strip(), PythonLexer(), HtmlFormatter(nowrap=True))


def finish(app, error):
    if error or app.builder.name != "html":
        return
    out = pathlib.Path(app.outdir)
    script = out / "_static/mermaid.min.js"
    if not script.exists() or hashlib.sha256(script.read_bytes()).hexdigest() != MERMAID_SHA256:
        with urllib.request.urlopen(MERMAID, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MERMAID_SHA256:
            raise ExtensionError(f"{MERMAID} does not have the expected SHA-256")
        script.write_bytes(data)
    links = set(re.findall(r'(?:href|src)="(?!https?:|#)([^"#?]+)', (out / "index.html").read_text(encoding="utf-8")))
    missing = sorted(link for link in links if not (out / link).exists())
    if missing:
        raise ExtensionError(f"the landing page links to files that do not exist: {missing}")


def setup(app):
    app.add_directive("mermaid", Mermaid)
    app.connect("builder-inited", prepare_landing_page)
    app.connect("source-read", prepare_page)
    app.connect("html-page-context", page_scripts)
    app.connect("build-finished", finish)
