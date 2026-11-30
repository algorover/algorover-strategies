"""Single venue, multiple instruments; lazy native exports."""
__all__ = ["MultiInstrumentRotationTest", "MultiInstrumentRotationTestConfig"]


def __getattr__(name):
    if name in __all__:
        from . import strategy
        return getattr(strategy, name)
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
