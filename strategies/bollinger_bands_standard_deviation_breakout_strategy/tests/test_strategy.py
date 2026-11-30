from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bollinger_bands_standard_deviation_breakout_strategy import (
    BollingerBandsStandardDeviationBreakoutStrategy,
)
from strategies.bollinger_bands_standard_deviation_breakout_strategy import (
    BollingerBandsStandardDeviationBreakoutStrategyConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsStandardDeviationBreakoutStrategyTest(unittest.TestCase):
    def test_default_config_preserves_fmz_numeric_and_bar_defaults(self) -> None:
        config = BollingerBandsStandardDeviationBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=5.0,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.warmup_days, 2)

    def test_entry_signals_require_crossing_one_standard_deviation_band(self) -> None:
        signals = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            100.0, 110.0, 100.0, 90.0, 112.0, 111.0, 101.0, 91.0
        )
        self.assertEqual(signals, (True, False, False, True))

        signals = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            112.0, 111.0, 101.0, 91.0, 113.0, 112.0, 102.0, 92.0
        )
        self.assertEqual(signals, (False, False, False, False))

        signals = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            90.0, 110.0, 100.0, 90.0, 88.0, 109.0, 99.0, 89.0
        )
        self.assertEqual(signals, (False, True, False, False))

    def test_middle_band_crossings_emit_position_specific_exits(self) -> None:
        long_exit = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            101.0, 111.0, 100.0, 89.0, 98.0, 110.0, 99.0, 88.0
        )
        self.assertEqual(long_exit, (False, False, True, False))

        short_exit = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            98.0, 110.0, 99.0, 88.0, 101.0, 111.0, 100.0, 89.0
        )
        self.assertEqual(short_exit, (False, False, False, True))

    def test_first_ready_bar_cannot_emit_a_cross(self) -> None:
        signals = BollingerBandsStandardDeviationBreakoutStrategy._crossing_signals(
            None, None, None, None, 100.0, 110.0, 100.0, 90.0
        )
        self.assertEqual(signals, (False, False, False, False))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bollinger_bands_standard_deviation_breakout_strategy as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BollingerBandsStandardDeviationBreakoutStrategyConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, BollingerBandsStandardDeviationBreakoutStrategy)
        ]

        self.assertEqual(
            concrete_configs,
            [BollingerBandsStandardDeviationBreakoutStrategyConfig],
        )
        self.assertEqual(
            concrete_strategies,
            [BollingerBandsStandardDeviationBreakoutStrategy],
        )
        self.assertEqual(
            package.__all__,
            [
                "BollingerBandsStandardDeviationBreakoutStrategy",
                "BollingerBandsStandardDeviationBreakoutStrategyConfig",
            ],
        )

    def test_managed_sizing_and_exit_topology(self) -> None:
        import inspect

        source = inspect.getsource(BollingerBandsStandardDeviationBreakoutStrategy)
        self.assertIn("sizing_snapshot(self, close)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)

    def test_default_config_is_a_consistent_recommended_preset(self) -> None:
        defaults = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())

        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)


if __name__ == "__main__":
    unittest.main()
