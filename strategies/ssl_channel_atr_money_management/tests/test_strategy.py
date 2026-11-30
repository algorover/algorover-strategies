import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ssl_channel_atr_money_management import SslChannelAtrMoneyManagement
from strategies.ssl_channel_atr_money_management import SslChannelAtrMoneyManagementConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return SslChannelAtrMoneyManagement(SslChannelAtrMoneyManagementConfig(**values))

    def test_source_defaults_construct_explicitly(self):
        strategy = self.make_strategy(
            ssl_period=16,
            atr_period=14,
            atr_stop_factor=1.5,
            atr_target_factor=1.0,
            two_digit=False,
            use_money_management=True,
            position_size=1000.0,
            risk_fraction=0.01,
        )
        self.assertEqual(strategy.config.ssl_period, 16)
        self.assertEqual(strategy.config.atr_period, 14)

    def test_ssl_state_only_signals_on_direct_reversal(self):
        strategy = self.make_strategy(ssl_period=2)
        self.assertEqual(strategy._advance_values(10.0, 8.0, 9.0), (False, False))
        self.assertEqual(strategy._advance_values(10.0, 8.0, 7.0), (False, False))
        self.assertEqual(strategy._advance_values(12.0, 10.0, 13.0), (True, False))
        self.assertEqual(strategy._advance_values(12.0, 10.0, 11.0), (False, False))
        self.assertEqual(strategy._advance_values(10.0, 8.0, 7.0), (False, True))

    def test_atr_exit_levels_are_fixed_from_signal_close(self):
        strategy = self.make_strategy()
        strategy._set_exit_levels(OrderSide.BUY, close=100.0, atr=4.0)
        self.assertEqual(strategy._stop_price, 94.0)
        self.assertEqual(strategy._target_price, 104.0)
        strategy._set_exit_levels(OrderSide.SELL, close=100.0, atr=4.0)
        self.assertEqual(strategy._stop_price, 106.0)
        self.assertEqual(strategy._target_price, 96.0)

    def test_source_money_management_formula(self):
        strategy = self.make_strategy()
        self.assertAlmostEqual(strategy._risk_quantity(50000.0, 100.0, 1.0), 10.0 / 3.0)
        fixed = self.make_strategy(use_money_management=False)
        self.assertEqual(fixed._risk_quantity(50000.0, 100.0, 1.0), 1000.0)
        two_digit = self.make_strategy(two_digit=True)
        self.assertAlmostEqual(two_digit._risk_quantity(50000.0, 100.0, 1.0), 1000.0 / 3.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = SslChannelAtrMoneyManagementConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, max(config.ssl_period, config.atr_period))


if __name__ == "__main__":
    unittest.main()
