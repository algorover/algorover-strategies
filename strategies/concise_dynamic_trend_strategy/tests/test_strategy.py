import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.concise_dynamic_trend_strategy import ConciseDynamicTrendStrategy
from strategies.concise_dynamic_trend_strategy import ConciseDynamicTrendStrategyConfig


class ConciseDynamicTrendStrategyTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "initial_capital": 100000,
            "order_fraction": 0.602747,
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return ConciseDynamicTrendStrategyConfig(**values)

    def test_explicit_fmz_defaults_construct(self):
        config = self.make_config(
            rsi_length=13,
            band_length=34,
            price_line_length=2,
            trade_signal_length=7,
            pac_length=5,
            oversold_level=22.0,
            overbought_level=78.0,
            strength_level=2,
            use_heikin_ashi=False,
            use_macd_filter=False,
            macd_fast_length=8,
            macd_slow_length=16,
            macd_signal_length=1,
            trade_type="BOTH",
            stop_loss_ticks=0,
            take_profit_ticks=0,
        )
        strategy = ConciseDynamicTrendStrategy(config)
        self.assertEqual(strategy.config.trade_type, "BOTH")
        self.assertEqual(strategy.config.strength_level, 2)
        self.assertFalse(strategy.config.use_macd_filter)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = ConciseDynamicTrendStrategyConfig(**strategy_values)
        ConciseDynamicTrendStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.rsi_length + config.band_length)

    def test_rsi_uses_wilder_initialization(self):
        strategy = ConciseDynamicTrendStrategy(self.make_config(rsi_length=3))
        self.assertIsNone(strategy._update_rsi(10.0))
        self.assertIsNone(strategy._update_rsi(11.0))
        self.assertIsNone(strategy._update_rsi(10.0))
        self.assertAlmostEqual(strategy._update_rsi(12.0), 75.0)
        self.assertAlmostEqual(strategy._update_rsi(11.0), 54.54545454545455)

    def test_heikin_ashi_is_recursive(self):
        strategy = ConciseDynamicTrendStrategy(self.make_config(use_heikin_ashi=True))
        first = strategy._heikin_ashi(10.0, 14.0, 8.0, 12.0)
        second = strategy._heikin_ashi(12.0, 16.0, 10.0, 14.0)
        self.assertEqual(first, (11.0, 14.0, 8.0, 11.0))
        self.assertEqual(second, (11.0, 16.0, 10.0, 13.0))

    def test_alert_requires_new_enabled_strength(self):
        check = ConciseDynamicTrendStrategy._is_new_alert
        self.assertTrue(check(1, 0, 2))
        self.assertTrue(check(2, 1, 2))
        self.assertFalse(check(2, 2, 2))
        self.assertFalse(check(3, 0, 2))
        self.assertFalse(check(0, 1, 2))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("concise_dynamic_trend_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, ConciseDynamicTrendStrategy)
        self.assertIs(descriptor.config_cls, ConciseDynamicTrendStrategyConfig)


if __name__ == "__main__":
    unittest.main()
