import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma30_rsi50_atr_bracket_flip import (
    Sma30Rsi50AtrBracketFlip,
    Sma30Rsi50AtrBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    spread = 200.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + spread:.1f}"),
        low=Price.from_str(f"{close - spread:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("80.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma30Rsi50AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.short_length, 10)

    def test_advance_numeric_path(self) -> None:
        config = Sma30Rsi50AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_length=5,
            long_length=10,
            rsi_length=5,
            atr_length=5,
        )
        strategy = Sma30Rsi50AtrBracketFlip(config)
        for i in range(40):
            close = 50000.0 + math.sin(i / 2.0) * 800.0
            result = strategy._advance(_bar(close, i + 1), trade=False)
            if i >= 20:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
