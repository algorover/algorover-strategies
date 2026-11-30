import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_065_sma_atr_bracket import Fib065SmaAtrBracket, Fib065SmaAtrBracketConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Fib065SmaAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fibonacci_lookback=20,
            sma_length=30,
            atr_length=14,
        )
        strategy = Fib065SmaAtrBracket(config)
        self.assertEqual(strategy.config.fib_ratio, 0.65)

    def test_advance_synthetic_bars(self):
        config = Fib065SmaAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fibonacci_lookback=20,
            sma_length=30,
            atr_length=14,
        )
        strategy = Fib065SmaAtrBracket(config)
        for i in range(40):
            strategy._advance(_bar(100.0 + i * 0.2, i * 1_000_000_000), trade=False)


if __name__ == "__main__":
    unittest.main()
