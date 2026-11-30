from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_hull_moving_average_trading_strategy import DualHullMovingAverageStrategy
from strategies.dual_hull_moving_average_trading_strategy import DualHullMovingAverageStrategyConfig
from strategies.dual_hull_moving_average_trading_strategy.strategy import HullSlopeSignal
from strategies.dual_hull_moving_average_trading_strategy.strategy import hull_average
from strategies.dual_hull_moving_average_trading_strategy.strategy import select_source
from strategies.dual_hull_moving_average_trading_strategy.strategy import weighted_moving_average


class FormulaTest(unittest.TestCase):
    def test_weighted_average_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_all_hull_modes_preserve_constant_input(self) -> None:
        values = [7.0] * 120
        for mode in ("Hma", "Thma", "Ehma"):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(hull_average(values, 55, mode), 7.0)

    def test_source_variants_match_pine_formulas(self) -> None:
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hl2"), 3.5)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hlcc4"), 3.75)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "ohlc4"), 3.0)


class SignalTest(unittest.TestCase):
    def test_rising_hull_enters_long_and_falling_hull_exits_long(self) -> None:
        rising = HullSlopeSignal(length=9, mode="Hma")
        rising_intents = [rising.update(float(value)) for value in range(40)]
        self.assertEqual(next(intent for intent in rising_intents if intent is not None), "ENTER_LONG")

        falling = HullSlopeSignal(length=9, mode="Hma")
        falling_intents = [falling.update(float(value)) for value in range(40, 0, -1)]
        self.assertEqual(next(intent for intent in falling_intents if intent is not None), "EXIT_LONG")

    def test_equal_two_bar_hull_values_emit_no_intent(self) -> None:
        signal = HullSlopeSignal(length=9, mode="Hma")
        self.assertTrue(all(signal.update(10.0) is None for _ in range(40)))


class ConfigAndPackageTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_signal_defaults(self) -> None:
        config = DualHullMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.source, "close")
        self.assertEqual(config.mode, "Hma")
        self.assertEqual(config.length, 55)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualHullMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            source=strategy["source"],
            mode=strategy["mode"],
            length=strategy["length"],
            **{key: strategy[key] for key in (
                "stop_loss_pct", "initial_capital", "leverage", "order_fraction",
                "max_equivalent_leverage", "max_total_exposure_fraction",
            )},
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        self.assertEqual(config.bar_type.spec.timedelta, requested.spec.timedelta)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.dual_hull_moving_average_trading_strategy as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {DualHullMovingAverageStrategyConfig})
        self.assertEqual(strategy_types, {DualHullMovingAverageStrategy})


if __name__ == "__main__":
    unittest.main()
