import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.buy_low_or_high_volatility import BuyLowOrHighVolatility
from strategies.buy_low_or_high_volatility import BuyLowOrHighVolatilityConfig
from strategies.buy_low_or_high_volatility.strategy import is_buy_signal, should_close


class BuyLowOrHighVolatilityTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = BuyLowOrHighVolatilityConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            buy_high_volatility=False,
            volatility_target_ratio=1.0,
            atr_length=14,
            sell_after_n_bars_length=5,
        )
        strategy = BuyLowOrHighVolatility(config)
        self.assertFalse(strategy.config.buy_high_volatility)
        self.assertEqual(strategy.config.volatility_target_ratio, 1.0)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.sell_after_n_bars_length, 5)

    def test_signal_direction_matches_both_source_modes(self):
        self.assertTrue(is_buy_signal(0.9, 1.0, buy_high_volatility=False))
        self.assertFalse(is_buy_signal(1.1, 1.0, buy_high_volatility=False))
        self.assertTrue(is_buy_signal(1.1, 1.0, buy_high_volatility=True))
        self.assertFalse(is_buy_signal(0.9, 1.0, buy_high_volatility=True))
        self.assertFalse(is_buy_signal(1.0, 1.0, buy_high_volatility=False))
        self.assertFalse(is_buy_signal(1.0, 1.0, buy_high_volatility=True))

    def test_timed_exit_uses_strict_greater_than(self):
        self.assertFalse(should_close(5, 5))
        self.assertTrue(should_close(6, 5))
        self.assertTrue(should_close(1, 0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = BuyLowOrHighVolatilityConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days, config.atr_length * 6)

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.buy_low_or_high_volatility as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BuyLowOrHighVolatilityConfig.__bases__[0])
            and value is not BuyLowOrHighVolatilityConfig.__bases__[0]
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BuyLowOrHighVolatility.__bases__[0])
            and value is not BuyLowOrHighVolatility.__bases__[0]
        ]
        self.assertEqual(concrete_configs, [BuyLowOrHighVolatilityConfig])
        self.assertEqual(concrete_strategies, [BuyLowOrHighVolatility])


if __name__ == "__main__":
    unittest.main()
