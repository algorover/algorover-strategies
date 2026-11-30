from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_hma_monday_exit import DynamicHmaMondayExitStrategy
from strategies.dynamic_hma_monday_exit import DynamicHmaMondayExitStrategyConfig
from strategies.dynamic_hma_monday_exit.strategy import DynamicHmaMondayExitSignal
from strategies.dynamic_hma_monday_exit.strategy import hull_moving_average
from strategies.dynamic_hma_monday_exit.strategy import protective_exit
from strategies.dynamic_hma_monday_exit.strategy import source_conditions
from strategies.dynamic_hma_monday_exit.strategy import weighted_moving_average


class HmaTest(unittest.TestCase):
    def test_weighted_average_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_hma_requires_full_composed_warmup(self) -> None:
        self.assertIsNone(hull_moving_average([1.0] * 124, 115))
        self.assertEqual(hull_moving_average([7.0] * 125, 115), 7.0)

    def test_signal_uses_source_default_length(self) -> None:
        signal = DynamicHmaMondayExitSignal(115)
        values = [signal.update(7.0) for _ in range(125)]
        self.assertIsNone(values[-2])
        self.assertEqual(values[-1], 7.0)


class SourceBehaviorTest(unittest.TestCase):
    def test_monday_entry_direction_is_long_below_hma(self) -> None:
        monday = datetime(2026, 8, 17, 10, 0, tzinfo=timezone.utc)
        self.assertEqual(source_conditions(monday, 99.0, 100.0), (True, False))
        self.assertEqual(source_conditions(monday, 101.0, 100.0), (False, False))

    def test_wednesday_session_exits_without_an_entry(self) -> None:
        wednesday = datetime(2026, 8, 19, 11, 1, tzinfo=timezone.utc)
        self.assertEqual(source_conditions(wednesday, 99.0, 100.0), (False, True))
        outside = datetime(2026, 8, 19, 11, 2, tzinfo=timezone.utc)
        self.assertEqual(source_conditions(outside, 99.0, 100.0), (False, False))

    def test_source_default_protective_percentages(self) -> None:
        common = {
            "open_price": 100.0,
            "entry_price": 100.0,
            "stop_loss_pct": 0.8,
            "take_profit_pct": 1.5,
        }
        self.assertEqual(protective_exit(high=101.0, low=99.1, **common), "STOP_LOSS")
        self.assertEqual(protective_exit(high=101.6, low=99.5, **common), "TAKE_PROFIT")
        self.assertIsNone(protective_exit(high=101.4, low=99.3, **common))

    def test_dual_touch_uses_source_broker_path_assumption(self) -> None:
        self.assertEqual(
            protective_exit(
                open_price=100.0,
                high=102.0,
                low=99.0,
                entry_price=100.0,
                stop_loss_pct=0.8,
                take_profit_pct=1.5,
            ),
            "STOP_LOSS",
        )


class PackageTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicHmaMondayExitStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            hma_length=strategy["hma_length"],
            stop_loss_pct=strategy["stop_loss_pct"],
            take_profit_pct=strategy["take_profit_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days * 12, config.hma_length)
        self.assertIsInstance(DynamicHmaMondayExitStrategy(config), DynamicHmaMondayExitStrategy)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.dynamic_hma_monday_exit as package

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
        self.assertEqual(config_types, {DynamicHmaMondayExitStrategyConfig})
        self.assertEqual(strategy_types, {DynamicHmaMondayExitStrategy})


if __name__ == "__main__":
    unittest.main()
