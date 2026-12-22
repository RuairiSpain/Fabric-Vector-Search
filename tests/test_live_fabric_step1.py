"""Local checks for the opt-in Fabric sample's rebuild observation."""
from types import SimpleNamespace

import pytest

from samples.live_fabric_step1 import NEW_SNAPSHOT, OLD_SNAPSHOT, _sample_rebuild_search


class Results:
    def __init__(self, snapshot, count=None):
        self.rows = [{"id": key, "text": value} for key, value in snapshot.items()]
        self.count = len(self.rows) if count is None else count

    def __iter__(self):
        return iter(self.rows)

    def get_count(self):
        return self.count


def sample(statuses, snapshot=OLD_SNAPSHOT, count=None):
    statuses = iter(statuses)
    indexes = SimpleNamespace(get_index_status=lambda name: {"build_running": next(statuses)})
    search = SimpleNamespace(search=lambda *args, **kwargs: Results(snapshot, count))
    return _sample_rebuild_search(indexes, search, "sample")


def test_rebuild_search_requires_running_status_before_and_after():
    assert sample([False]) is None
    assert sample([True, False]) is None
    assert sample([True, True]) == "old"
    assert sample([True, True], NEW_SNAPSHOT) == "new"


def test_rebuild_search_rejects_mixed_snapshot_and_incorrect_count():
    mixed = {**OLD_SNAPSHOT, "changing": NEW_SNAPSHOT["changing"]}
    with pytest.raises(AssertionError, match="mixed or incomplete"):
        sample([True], mixed)
    with pytest.raises(AssertionError, match="mixed or incomplete"):
        sample([True], OLD_SNAPSHOT, count=3)
