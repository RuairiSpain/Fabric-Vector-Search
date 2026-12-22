"""Packaging rules: one version everywhere, and a client that loads with the standard library only."""
import os
import re
import subprocess
import sys

import fabric_search

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _version(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return re.search(r'^version = "([^"]+)"', f.read(), re.M)[1]


def test_one_version():
    v = fabric_search.__version__
    assert _version("pyproject.toml") == _version("native", "pyproject.toml") == v
    assert _version("native", "Cargo.toml").replace("-beta.", "b") == v


def test_client_loads_without_third_party_packages():
    code = ("import sys, fabric_search, fabric_search.indexes, fabric_search.knowledgebases, fabric_search.aio; "
            "bad = {'numpy', 'pandas', 'azure', 'pyspark'} & set(sys.modules); assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
