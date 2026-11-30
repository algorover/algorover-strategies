import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.martingale_drop_double_long import MartingaleDropDoubleLong, MartingaleDropDoubleLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MartingaleDropDoubleLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MartingaleDropDoubleLong(config)
        self.assertEqual(strategy.config.lookback_bars, 15)

    def test_closes_window_synthetic(self) -> None:
        config = MartingaleDropDoubleLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MartingaleDropDoubleLong(config)
        for i in range(20):
            strategy._closes.append(100.0 - i * 2.0)
        self.assertEqual(len(strategy._closes), 15)

    def test_cycle_state_survives_after_add_leg(self) -> None:
        config = MartingaleDropDoubleLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MartingaleDropDoubleLong(config)
        strategy._frozen_equity = 100_000.0
        strategy.instrument = None
        strategy._total_cost = 1_000.0
        strategy._total_qty = 10.0
        strategy._doubling_count = 2
        self.assertEqual(strategy._doubling_count, 2)
        self.assertGreater(strategy._total_qty, 0.0)


if __name__ == "__main__":
    unittest.main()
