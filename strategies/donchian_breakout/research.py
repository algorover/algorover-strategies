"""Portable, side-effect-free Donchian research contract."""


def generate_positions(closes, config):
    period = max(2, int(config.get("slow", 15)))
    output = [0] * len(closes)
    for index in range(period, len(closes)):
        previous = closes[index - period:index]
        if closes[index] > max(previous):
            output[index] = 1
        elif closes[index] < min(previous):
            output[index] = -1
        else:
            output[index] = output[index - 1]
    return output
