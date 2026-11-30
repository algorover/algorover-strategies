"""Portable RSI mean-reversion research contract."""


def generate_positions(closes, config):
    trend = max(3, int(config.get("slow", 15)))
    output = [0] * len(closes)
    for index in range(2, len(closes)):
        gains = sum(max(0.0, closes[pos] - closes[pos - 1]) for pos in (index - 1, index))
        losses = sum(max(0.0, closes[pos - 1] - closes[pos]) for pos in (index - 1, index))
        rsi = 100.0 if losses == 0 else 100.0 - 100.0 / (1.0 + gains / losses)
        average = sum(closes[max(0, index - trend + 1):index + 1]) / min(trend, index + 1)
        if rsi < 10 and closes[index] > average:
            output[index] = 1
        elif rsi > 70:
            output[index] = 0
        else:
            output[index] = output[index - 1]
    return output
