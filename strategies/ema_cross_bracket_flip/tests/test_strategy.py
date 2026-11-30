import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_bracket_flip import EmaCrossBracketFlip, EmaCrossBracketFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 50:.1f}"),
        low=Price.from_str(f"{close - 50:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaCrossBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        EmaCrossBracketFlip(config)

    def test_indicator_path_warms(self):
        config = EmaCrossBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaCrossBracketFlip(config)
        last = None
        for i in range(40):
            c = 90000.0 + math.sin(i / 4.0) * 2000.0
            last = strategy._advance(_bar(c, i + 1), trade=True)
        self.assertIsNotNone(last)
        self.assertIn("long", last)


if __name__ == "__main__":
    unittest.main()
