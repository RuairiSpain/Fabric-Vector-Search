import unittest
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse

from tools.build_site import build, pages


class DocumentLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.urls.extend(values[key] for key in ("href", "src") if key in values)


class TestSiteBuilder(unittest.TestCase):
    def test_build_renders_landing_guides_references_and_assets(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "site"
            count = build(output)
            self.assertGreater(count, 20)
            landing = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("vector search with a filter", landing.lower())
            self.assertIn("sequenceDiagram", landing)
            self.assertIn("class=\"mermaid\"", landing)
            self.assertTrue((output / "docs/search/14-sdk-reference.html").is_file())
            self.assertTrue((output / "docs/search/15-search-parameters.html").is_file())
            self.assertTrue((output / "changelog.html").is_file())
            self.assertTrue((output / "assets/falcon.png").is_file())
            for page in output.rglob("*.html"):
                parser = DocumentLinks()
                parser.feed(page.read_text(encoding="utf-8"))
                for url in parser.urls:
                    parsed = urlparse(url)
                    if parsed.scheme or url.startswith("//") or not parsed.path:
                        continue
                    target = (page.parent / unquote(parsed.path)).resolve()
                    self.assertTrue(target.is_relative_to(output.resolve()), f"{page}: {url}")
                    if target.is_dir():
                        target = target / "index.html"
                    self.assertTrue(target.exists(), f"{page}: {url}")

    def test_all_markdown_pages_have_a_unique_output_path(self):
        targets = [page.target for page in pages()]
        self.assertEqual(len(targets), len(set(targets)))


if __name__ == "__main__":
    unittest.main()
