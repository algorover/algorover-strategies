"""Pure momentum ranking; ties preserve configured instrument order."""
from .model import ZERO


def strongest_positive(histories):
    selected, best = None, ZERO
    for instrument, history in histories.items():
        if len(history) < 2:
            return None
        oldest, newest = history[0][1], history[-1][1]
        if oldest <= ZERO or newest <= ZERO:
            raise ValueError('POSITIVE_PRICES_REQUIRED')
        change = newest / oldest - 1
        if change > best:
            selected, best = instrument, change
    return selected
