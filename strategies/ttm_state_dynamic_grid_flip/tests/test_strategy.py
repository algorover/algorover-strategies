import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ttm_state_dynamic_grid_flip import TtmStateDynamicGridFlip, TtmStateDynamicGridFlipConfig
from strategies.ttm_state_dynamic_grid_flip.strategy import ttm_state


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TtmStateDynamicGridFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.grid_levels, 5)
        self.assertEqual(config.ttm_period, 6)
        self.assertLessEqual(config.leg_fraction * config.grid_levels, 0.1)

    def test_ttm_state_thresholds(self) -> None:
        self.assertEqual(ttm_state(close=110.0, low_ma=90.0, high_ma=100.0), 1)
        self.assertEqual(ttm_state(close=80.0, low_ma=90.0, high_ma=100.0), 0)
        self.assertEqual(ttm_state(close=95.0, low_ma=90.0, high_ma=100.0), -1)

    def test_grid_level_execution_state_starts_empty(self) -> None:
        strategy = TtmStateDynamicGridFlip(
            TtmStateDynamicGridFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            ),
        )

        self.assertEqual(strategy._triggered_levels, set())

    def test_advance_numeric_path(self) -> None:
        strategy = TtmStateDynamicGridFlip(
            TtmStateDynamicGridFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
                ttm_period=3,
            ),
        )
        bar_type = strategy.signal_bar_type
        price = 50000.0
        for index in range(20):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 100:.2f}"),
                low=Price.from_str(f"{price - 100:.2f}"),
                close=Price.from_str(f"{price + (index % 3 - 1) * 20:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=index * 60_000_000_000,
                ts_init=index * 60_000_000_000,
            )
            strategy._advance(bar, trade=index >= 10)
            price += 5.0


if __name__ == "__main__":
    unittest.main()
