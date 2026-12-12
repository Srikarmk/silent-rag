"""silent-rag: notice when a RAG system's retrieval quietly gets worse, with no labels."""

__version__ = "1.0.0"

# the public API, imported on first use so `silent-rag --version` stays instant
_MONITOR = ("Monitor", "WindowResult", "read_log", "make_log")


def __getattr__(name):
    if name in _MONITOR:
        from silent_rag import monitor

        return getattr(monitor, name)
    raise AttributeError(f"module 'silent_rag' has no attribute {name!r}")


__all__ = ["__version__", *_MONITOR]
