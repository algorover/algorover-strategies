import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.test_kit.providers import TestInstrumentProvider

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.avg_stoch_cross_pyramid_flip import AvgStochCrossPyramidFlip, AvgStochCrossPyramidFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 100:.2f}"),
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = AvgStochCrossPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            period_k=5,
            smooth_k=2,
            period_d=2,
            initial_capital=100_000,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.strategy = AvgStochCrossPyramidFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_pyramids, 3)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 400.0 if index % 3 == 0 else -200.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertIsNone(result)
        result = self.strategy._advance(_bar(self.bar_type, close, 30), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("avg_k", result)

    def test_managed_leg_sizing_applies_leverage_and_cumulative_exposure(self) -> None:
        config = AvgStochCrossPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            leverage=2,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
        )
        strategy = AvgStochCrossPyramidFlip(config)
        strategy.instrument = TestInstrumentProvider.btcusdt_perp_binance()
        quantity = strategy._qty(50_000, current_gross_exposure=40_000)
        self.assertIsNotNone(quantity)
        assert quantity is not None
        self.assertAlmostEqual(quantity.as_double() * 50_000, 20_000)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=90001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=90001.0,
            )


if __name__ == "__main__":
    unittest.main()
