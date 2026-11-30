import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_improved_strategy import RsiImprovedStrategy, RsiImprovedStrategyConfig
from strategies.rsi_improved_strategy.strategy import _bracket_prices, _signal_from_rsi


class RsiImprovedStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = RsiImprovedStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            reward_ticks=1600,
            risk_ticks=1600,
            rsi_length=5,
            oversold_input=30.0,
            overbought_input=70.0,
            ema_period=200,
            order_quantity=1.0,
            warmup_days=3,
        )
        strategy = RsiImprovedStrategy(config)
        self.assertEqual(strategy.config.reward_ticks, 1600)
        self.assertEqual(strategy.config.risk_ticks, 1600)
        self.assertEqual(strategy.config.rsi_length, 5)
        self.assertEqual(strategy.config.oversold_input, 30.0)
        self.assertEqual(strategy.config.overbought_input, 70.0)
        self.assertEqual(strategy.config.ema_period, 200)
        self.assertEqual(strategy.config.order_quantity, 1.0)

    def test_signal_preserves_source_direction_and_strict_boundaries(self):
        self.assertEqual(_signal_from_rsi(19.0, 18.0), 1)
        self.assertEqual(_signal_from_rsi(81.0, 82.0), -1)
        self.assertEqual(_signal_from_rsi(18.0, 19.0), 0)
        self.assertEqual(_signal_from_rsi(82.0, 81.0), 0)
        self.assertEqual(_signal_from_rsi(21.0, 20.0), 0)
        self.assertEqual(_signal_from_rsi(79.0, 80.0), 0)
        self.assertEqual(_signal_from_rsi(None, 18.0), 0)

    def test_declared_threshold_inputs_do_not_replace_active_fixed_levels(self):
        self.assertEqual(_signal_from_rsi(25.0, 24.0), 0)
        self.assertEqual(_signal_from_rsi(75.0, 76.0), 0)

    def test_tick_exit_distances_preserve_long_and_short_direction(self):
        self.assertEqual(_bracket_prices(OrderSide.BUY, 100.0, 0.01, 1600, 1600), (116.0, 84.0))
        self.assertEqual(_bracket_prices(OrderSide.SELL, 100.0, 0.01, 1600, 1600), (84.0, 116.0))

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = RsiImprovedStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        RsiImprovedStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("rsi_improved_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls, RsiImprovedStrategy)
        self.assertEqual(descriptor.config_cls, RsiImprovedStrategyConfig)


if __name__ == "__main__":
    unittest.main()
