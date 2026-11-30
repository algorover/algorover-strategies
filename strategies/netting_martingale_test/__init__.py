"""NettingMartingaleTest: lazy native exports for source-only model tests."""
__all__ = ["NettingMartingaleTest", "NettingMartingaleTestConfig"]


def __getattr__(name):
    if name in __all__:
        from . import strategy
        return getattr(strategy, name)
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
