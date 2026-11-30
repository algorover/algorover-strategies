import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cdc_action_zone_long_close import CdcActionZoneLongClose, CdcActionZoneLongCloseConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CdcActionZoneLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CdcActionZoneLongClose(config)
        self.assertEqual(strategy.config.mode, "long_only")

    def test_advance_synthetic_bars(self):
        config = CdcActionZoneLongCloseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CdcActionZoneLongClose(config)
        state = None
        for i in range(40):
            state = strategy._advance(_bar(100.0 + i * 0.5, i + 1))
        self.assertIsNotNone(state)
        assert state is not None
        self.assertIn("bullish", state)


if __name__ == "__main__":
    unittest.main()
