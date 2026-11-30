"""Lazy package discovery; importing metadata does not load native trading code."""
__all__ = ['RoundGridMmV29', 'RoundGridMmV29Config']


def __getattr__(name):
    if name in __all__:
        from . import strategy
        return getattr(strategy, name)
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
