import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_box_percentage_tracking_strategy import (
    DynamicBoxPercentageTrackingConfig,
    DynamicBoxPercentageTrackingStrategy,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        }
        values.update(overrides)
        return DynamicBoxPercentageTrackingStrategy(
            DynamicBoxPercentageTrackingConfig(**values)
        )

    def test_fmz_numeric_defaults(self):
        config = DynamicBoxPercentageTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.risk_per_trade, 10000.0)
        self.assertEqual(config.ma_period, 50)
        self.assertEqual(config.up_box_pct, 10.0)
        self.assertEqual(config.down_box_pct, 10.0)

    def test_box_uses_delayed_high_and_low(self):
        strategy = self.make_strategy(ma_period=2)
        first = strategy._advance(high=101.0, low=99.0, close=100.0, record_only=True)
        strategy._advance(high=120.0, low=95.0, close=105.0, record_only=True)
        third = strategy._advance(high=108.0, low=80.0, close=106.0, record_only=True)
        fourth = strategy._advance(high=108.0, low=100.0, close=106.0, record_only=True)

        self.assertAlmostEqual(first["top"], 110.0)
        self.assertAlmostEqual(third["top"], 110.0)
        self.assertAlmostEqual(fourth["top"], 108.9)
        self.assertAlmostEqual(fourth["bottom"], 89.1)

    def test_entry_uses_previous_close_current_ma_and_cooldown(self):
        strategy = self.make_strategy(ma_period=2)
        strategy._advance(high=100.0, low=99.0, close=100.0, record_only=True)
        signal = strategy._advance(high=112.0, low=101.0, close=90.0, record_only=False)
        self.assertTrue(signal["enter"])

        blocked_strategy = self.make_strategy(ma_period=2)
        blocked_strategy._advance(
            high=100.0,
            low=99.0,
            close=100.0,
            record_only=True,
        )
        blocked_strategy._bars_since_entry = 0
        blocked = blocked_strategy._advance(
            high=112.0,
            low=101.0,
            close=90.0,
            record_only=False,
        )
        self.assertFalse(blocked["enter"])

    def test_stop_uses_bottom_from_two_bars_ago(self):
        strategy = self.make_strategy(ma_period=2)
        strategy._advance(high=100.0, low=99.0, close=100.0, record_only=True)
        strategy._advance(high=100.0, low=99.0, close=100.0, record_only=True)
        signal = strategy._advance(high=100.0, low=89.0, close=95.0, record_only=False)
        self.assertEqual(signal["stop_level"], 90.0)
        self.assertTrue(signal["stop_breached"])

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        config = DynamicBoxPercentageTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            risk_per_trade=strategy_config["risk_per_trade"],
            ma_period=strategy_config["ma_period"],
            up_box_pct=strategy_config["up_box_pct"],
            down_box_pct=strategy_config["down_box_pct"],
            warmup_days=strategy_config["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.ma_period)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dynamic_box_percentage_tracking_strategy"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DynamicBoxPercentageTrackingStrategy)
        self.assertIs(descriptor.config_cls, DynamicBoxPercentageTrackingConfig)


if __name__ == "__main__":
    unittest.main()
