import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_above_open_tp_long import CloseAboveOpenTpLong, CloseAboveOpenTpLongConfig


def _bar(open_px: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    hi = max(open_px, close) + 1.0
    lo = min(open_px, close) - 1.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("5.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseAboveOpenTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CloseAboveOpenTpLong(config)
        self.assertEqual(strategy.config.take_profit_pct, 0.005)

    def test_advance_synthetic_bars(self):
        config = CloseAboveOpenTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CloseAboveOpenTpLong(config)
        for i in range(20):
            base = 50000.0 + i * 10.0
            strategy._advance(_bar(base - 5.0, base + 5.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
