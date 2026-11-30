import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.bar_close_pct_cross import BarClosePctCross, BarClosePctCrossConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BarClosePctCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BarClosePctCross(config)
        self.assertEqual(strategy.config.lookback, 34)

    def test_reserved_opening_exposure_rejects_second_entry(self):
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=80000.0,
            )


if __name__ == "__main__":
    unittest.main()
