import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.baseline_cross_qualifier_atr_hma import BaselineCrossQualifierAtrHma
from strategies.baseline_cross_qualifier_atr_hma import BaselineCrossQualifierAtrHmaConfig
from strategies.baseline_cross_qualifier_atr_hma.strategy import hull_moving_average
from strategies.baseline_cross_qualifier_atr_hma.strategy import qualify_signal


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = BaselineCrossQualifierAtrHmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            baseline_length=20,
            pbcq_enabled=True,
            pbcq_bars_ago=3,
            atr_length=14,
            volatility_multiplier=2.0,
            range_multiplier=1.0,
            qualifier_multiplier=0.5,
            take_profit_type="1 Take Profit",
            hma_length=50,
            initial_capital=100000.0,
            order_fraction=0.1,
        )
        strategy = BaselineCrossQualifierAtrHma(config)
        self.assertEqual(strategy.config.baseline_length, 20)
        self.assertEqual(strategy.config.hma_length, 50)

    def test_pbcq_uses_historical_low_for_both_directions(self):
        long_signal, short_signal = qualify_signal(
            close=110.0,
            baseline=100.0,
            atr=10.0,
            hma=105.0,
            qualifier_multiplier=0.5,
            pbcq_enabled=True,
            pbcq_low=101.0,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        long_signal, short_signal = qualify_signal(
            close=90.0,
            baseline=100.0,
            atr=10.0,
            hma=95.0,
            qualifier_multiplier=0.5,
            pbcq_enabled=True,
            pbcq_low=101.0,
        )
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_hma_warmup_and_rising_value(self):
        values = [float(value) for value in range(1, 57)]
        self.assertIsNone(hull_moving_average(values[:-1], 50))
        value = hull_moving_average(values, 50)
        self.assertIsNotNone(value)
        self.assertGreater(value, 50.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = BaselineCrossQualifierAtrHmaConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        self.assertGreaterEqual(config.warmup_days, config.hma_length + 6)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertTrue(str(config.bar_type).startswith(market["instrument_id"] + "-"))

    def test_reserved_opening_exposure_rejects_second_entry(self):
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=3000.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=95000.0,
            )


if __name__ == "__main__":
    unittest.main()
