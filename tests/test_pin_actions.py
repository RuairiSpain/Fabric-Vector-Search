import importlib.util
import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location("pin_actions", Path(__file__).parents[1] / "tools" / "pin_actions.py")
pin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin)

REPO = "fixture/action"
BASE = f"repos/{REPO}/git"
COMMIT = "1" * 40
TAG = "2" * 40
NESTED = "3" * 40


def target(kind, sha):
    return {"type": kind, "sha": sha}


class TestPinActionRefs(unittest.TestCase):
    def resolve(self, ref, *responses):
        http = Mock(side_effect=responses)
        sha = pin.gh_resolve(REPO, ref, get=http)
        return sha, [c.args[0] for c in http.call_args_list]

    def test_tag_precedence_and_nested_annotated_peeling(self):
        sha, paths = self.resolve("release/v3", (200, {"ref": "refs/tags/release/v3", "object": target("tag", TAG)}),
                                  (200, {"sha": TAG, "object": target("tag", NESTED)}),
                                  (200, {"sha": NESTED, "object": target("commit", COMMIT)}))
        self.assertEqual((sha, paths), (COMMIT, [f"{BASE}/ref/tags/release/v3", f"{BASE}/tags/{TAG}",
                                                 f"{BASE}/tags/{NESTED}"]))

    def test_branch_fallback_only_on_tag_lookup_404(self):
        branch = (200, {"ref": "refs/heads/main", "object": target("commit", COMMIT)})
        self.assertEqual(self.resolve("main", (404, None), branch),
                         (COMMIT, [f"{BASE}/ref/tags/main", f"{BASE}/ref/heads/main"]))
        self.assertEqual(self.resolve("refs/heads/main", branch), (COMMIT, [f"{BASE}/ref/heads/main"]))
        for status in (401, 403, 429, 500):
            http = Mock(return_value=(status, None))
            with self.subTest(status=status), self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                pin.gh_resolve(REPO, "main", get=http)
            http.assert_called_once_with(f"{BASE}/ref/tags/main")

    def test_wrong_ref_or_unresolved_tag_does_not_fall_back(self):
        for found in ("refs/tags/v10", "refs/tags/v1"):
            http = Mock(side_effect=[(200, {"ref": found, "object": target("tag", TAG)}), (404, None)])
            with self.assertRaises(RuntimeError):
                pin.gh_resolve(REPO, "v1", get=http)
            paths = [c.args[0] for c in http.call_args_list]
            self.assertEqual(paths, [f"{BASE}/ref/tags/v1"] + ([f"{BASE}/tags/{TAG}"] if found.endswith("/v1") else []))

    def test_cli_uses_http_status_from_headers(self):
        path = f"{BASE}/ref/tags/v1"
        for status, code in ((200, 0), (404, 1)):
            with patch.object(pin.subprocess, "run", return_value=CompletedProcess(
                    [], code, f"HTTP/2.0 {status}\r\nContent-Type: application/json\r\n\r\n" + json.dumps({"ok": True}), "")):
                self.assertEqual(pin._gh_get(path), (status, {"ok": True} if code == 0 else None))
