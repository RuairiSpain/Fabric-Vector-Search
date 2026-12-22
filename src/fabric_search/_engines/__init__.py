"""Search engines."""
from ..exceptions import FeatureNotSupportedError


def check_pipeline_target(engine):
    """The indexer replaces and deletes documents, so its target must apply a batch atomically."""
    if getattr(engine, "atomic_writes", False) is not True:
        raise FeatureNotSupportedError("indexer writes to this target",
                                       "The target must replace documents atomically; direct Eventhouse tables cannot.")
