import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.barnacle import Barnacle, BarnacleConfig


class BarnacleManagedSizingTests(unittest.TestCase):
    def test_config_constructs_with_managed_fields(self):
        config = BarnacleConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.25,
            leverage=4.0,
            max_equivalent_leverage=5.0,
        )
        strategy = Barnacle(config)
        self.assertEqual(strategy.config.min_score, 5.0)

    def test_reserved_opening_exposure_rejects_second_entry(self):
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=4.0,
                order_fraction=0.25,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=5.0,
                price=3000.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=500000.0,
            )


if __name__ == "__main__":
    unittest.main()
