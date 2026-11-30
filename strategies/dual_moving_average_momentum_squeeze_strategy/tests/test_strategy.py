from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_momentum_squeeze_strategy.strategy import (
    DualMovingAverageMomentumSqueezeStrategy,
)
from strategies.dual_moving_average_momentum_squeeze_strategy.strategy import (
    DualMovingAverageMomentumSqueezeStrategyConfig,
)
from strategies.dual_moving_average_momentum_squeeze_strategy.strategy import MomentumState
from strategies.dual_moving_average_momentum_squeeze_strategy.strategy import (
    linear_regression_last,
)
from strategies.dual_moving_average_momentum_squeeze_strategy.strategy import signal_direction


ROOT = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


class SignalTests(unittest.TestCase):
    def test_fmz_defaults_are_constructible(self) -> None:
        config = DualMovingAverageMomentumSqueezeStrategyConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            bb_length=20,
            bb_mult_factor=2.0,
            kc_length=20,
            kc_mult_factor=1.5,
            use_candle_color=True,
            use_body_filter=True,
            allow_long=True,
            allow_short=True,
            warmup_days=4,
        )
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.kc_length, 20)
        self.assertIsInstance(
            DualMovingAverageMomentumSqueezeStrategy(config),
            DualMovingAverageMomentumSqueezeStrategy,
        )

    def test_signal_preserves_counter_trend_candle_direction(self) -> None:
        common = {
            "body_ema": 3.0,
            "allow_long": True,
            "allow_short": True,
            "use_candle_color": True,
            "use_body_filter": True,
        }
        self.assertEqual(
            signal_direction(momentum=2.0, open_price=102.0, close=100.0, **common),
            "LONG",
        )
        self.assertEqual(
            signal_direction(momentum=-2.0, open_price=100.0, close=102.0, **common),
            "SHORT",
        )
        self.assertIsNone(
            signal_direction(momentum=2.0, open_price=100.0, close=102.0, **common),
        )

    def test_body_threshold_is_strict_and_filters_small_bars(self) -> None:
        common = {
            "momentum": 1.0,
            "body_ema": 3.0,
            "allow_long": True,
            "allow_short": True,
            "use_candle_color": True,
            "use_body_filter": True,
        }
        self.assertIsNone(signal_direction(open_price=101.0, close=100.0, **common))
        self.assertEqual(
            signal_direction(open_price=101.01, close=100.0, **common),
            "LONG",
        )

    def test_state_matches_rolling_linear_regression_construction(self) -> None:
        state = MomentumState(kc_length=2)
        bars = (
            (9.0, 11.0, 8.0, 10.0),
            (10.0, 13.0, 9.0, 12.0),
            (12.0, 15.0, 11.0, 14.0),
        )
        for key, (open_price, high, low, close) in enumerate(bars, 1):
            state.update(
                open_price=open_price,
                high=high,
                low=low,
                close=close,
                bar_key=key,
            )
        self.assertEqual(state.momentum, linear_regression_last(list(state.deviations)))
        self.assertEqual(len(state.deviations), 2)
        self.assertFalse(
            state.update(
                open_price=12.0,
                high=15.0,
                low=11.0,
                close=14.0,
                bar_key=3,
            ),
        )


class PackageTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DualMovingAverageMomentumSqueezeStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            preset["backtest"]["markets"][0]["instrument_id"],
            strategy["instrument_id"],
        )
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_marketplace_version_and_discovery(self) -> None:
        manifest = json.loads((ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        descriptor = resolve_strategy(
            "dual_moving_average_momentum_squeeze_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageMomentumSqueezeStrategy)
        self.assertIs(descriptor.config_cls, DualMovingAverageMomentumSqueezeStrategyConfig)


if __name__ == "__main__":
    unittest.main()
