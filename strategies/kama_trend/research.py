"""Portable adaptive moving-average research contract."""


def generate_positions(closes, config):
    period = max(2, int(config.get("slow", 15)))
    fast = 2.0 / (max(2, int(config.get("fast", 5))) + 1)
    slow = 2.0 / (period + 1)
    average = closes[0]
    output = [0] * len(closes)
    for index in range(1, len(closes)):
        start = max(0, index - period)
        change = abs(closes[index] - closes[start])
        volatility = sum(abs(closes[pos] - closes[pos - 1]) for pos in range(start + 1, index + 1))
        ratio = change / volatility if volatility else 0.0
        constant = (ratio * (fast - slow) + slow) ** 2
        previous = average
        average += constant * (closes[index] - average)
        output[index] = 1 if closes[index] > average and average > previous else 0
    return output
