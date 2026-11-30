import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_trailing_stop_loss_strategy import DynamicTrailingStopLossStrategy
from strategies.dynamic_trailing_stop_loss_strategy import DynamicTrailingStopLossStrategyConfig


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class DynamicTrailingStopLossStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DynamicTrailingStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            length=20,
            shift=0.0,
            allow_long=True,
            allow_short=False,
            warmup_days=2,
        )
        strategy = DynamicTrailingStopLossStrategy(config)
        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.shift, 0.0)
        self.assertTrue(strategy.config.allow_long)
        self.assertFalse(strategy.config.allow_short)

    def test_stop_ratchets_for_existing_positions(self):
        long_stop = DynamicTrailingStopLossStrategy.next_stop(
            highs=(110.0, 112.0),
            lows=(95.0, 97.0),
            shift=1.0,
            position=1,
            previous_stop=96.0,
            previous_position=1,
        )
        short_stop = DynamicTrailingStopLossStrategy.next_stop(
            highs=(108.0, 110.0),
            lows=(90.0, 92.0),
            shift=1.0,
            position=-1,
            previous_stop=112.0,
            previous_position=-1,
        )
        self.assertEqual(long_stop, 96.0)
        self.assertEqual(short_stop, 111.1)

    def test_enabled_opposite_direction_reverses_at_stop(self):
        self.assertEqual(
            DynamicTrailingStopLossStrategy.stop_action(
                position=1,
                active_stop=95.0,
                open_price=100.0,
                high_price=102.0,
                low_price=94.0,
                allow_long=True,
                allow_short=True,
            ),
            "short",
        )
        self.assertEqual(
            DynamicTrailingStopLossStrategy.stop_action(
                position=-1,
                active_stop=105.0,
                open_price=100.0,
                high_price=106.0,
                low_price=98.0,
                allow_long=True,
                allow_short=True,
            ),
            "long",
        )

    def test_disabled_short_direction_does_not_exit_long(self):
        action = DynamicTrailingStopLossStrategy.stop_action(
            position=1,
            active_stop=95.0,
            open_price=100.0,
            high_price=101.0,
            low_price=90.0,
            allow_long=True,
            allow_short=False,
        )
        self.assertEqual(action, "hold")

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        config = DynamicTrailingStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.length)

    def test_local_discovery(self):
        descriptor = resolve_strategy("dynamic_trailing_stop_loss_strategy")
        self.assertIs(descriptor.strategy_cls, DynamicTrailingStopLossStrategy)
        self.assertIs(descriptor.config_cls, DynamicTrailingStopLossStrategyConfig)


if __name__ == "__main__":
    unittest.main()
