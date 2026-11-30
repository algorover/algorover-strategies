import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chandelier_alternate_signal_bracket import (
    ChandelierAlternateSignalBracket,
    ChandelierAlternateSignalBracketConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ChandelierAlternateSignalBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ChandelierAlternateSignalBracket(config)
        self.assertEqual(strategy.config.signal_expiry, 3)

    def test_advance_synthetic_bars(self):
        config = ChandelierAlternateSignalBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ChandelierAlternateSignalBracket(config)
        for i in range(60):
            strategy._advance(_bar(3000.0 + i * 5.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
