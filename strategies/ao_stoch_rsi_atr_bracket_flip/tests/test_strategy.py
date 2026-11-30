import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ao_stoch_rsi_atr_bracket_flip import (
    AoStochRsiAtrBracketFlip,
    AoStochRsiAtrBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 8:.2f}"),
        low=Price.from_str(f"{close - 8:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AoStochRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AoStochRsiAtrBracketFlip(config)
        self.assertEqual(getattr(strategy.config, "ao_slow_length"), 34)

    def test_advance_synthetic_bars(self):
        config = AoStochRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AoStochRsiAtrBracketFlip(config)
        for i in range(60):
            strategy._advance(_bar(50000.0 + i * 5.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
