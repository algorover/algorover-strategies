import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_sma_linreg_cross_bracket import CloseSmaLinregCrossBracket, CloseSmaLinregCrossBracketConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    hi = Price.from_str(f"{close + 1.0:.2f}")
    lo = Price.from_str(f"{close - 1.0:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=hi,
        low=lo,
        close=px,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSmaLinregCrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSmaLinregCrossBracket(config)
        self.assertEqual(strategy.config.sma_period, 14)

    def test_advance_warmup_path(self):
        config = CloseSmaLinregCrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSmaLinregCrossBracket(config)
        for i in range(1, 20):
            strategy._advance(_bar(100.0 + i * 0.1, i), trade=False)
        long_sig, short_sig = strategy._advance(_bar(103.0, 20), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
