"""Tests run against src/ unless FABRIC_SEARCH_TEST_INSTALLED=1, which tests the installed wheel."""
import os
import sys

if os.environ.get("FABRIC_SEARCH_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
