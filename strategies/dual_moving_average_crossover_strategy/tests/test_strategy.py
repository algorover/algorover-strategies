import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dual_moving_average_crossover_strategy import (
    DualMovingAverageCrossoverStrategy,
)
from strategies.dual_moving_average_crossover_strategy import (
    DualMovingAverageCrossoverStrategyConfig,
)
from strategies.dual_moving_average_crossover_strategy.strategy import (
    _SimpleMovingAverage,
)
from strategies.dual_moving_average_crossover_strategy.strategy import (
    _crossover_signal,
)
from strategies.dual_moving_average_crossover_strategy.strategy import (
    _long_exit_prices,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class DualMovingAverageCrossoverStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            fast_ma_length=10,
            slow_ma_length=21,
            stop_loss_percent=1.0,
        )

        strategy = DualMovingAverageCrossoverStrategy(config)

        self.assertEqual(strategy.config.fast_ma_length, 10)
        self.assertEqual(strategy.config.slow_ma_length, 21)
        self.assertEqual(strategy.config.stop_loss_percent, 1.0)

    def test_simple_moving_average_uses_fixed_window(self) -> None:
        average = _SimpleMovingAverage(3)

        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(6.0), 11.0 / 3.0)

    def test_signal_preserves_crossover_direction(self) -> None:
        self.assertEqual(_crossover_signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(_crossover_signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(_crossover_signal(99.0, 100.0, 99.5, 100.0), 0)

    def test_long_exit_distances_preserve_pine_tick_units(self) -> None:
        stop_price, profit_price = _long_exit_prices(
            entry_price=100.0,
            close=100.0,
            price_increment=0.1,
            stop_loss_percent=1.0,
        )

        self.assertAlmostEqual(stop_price, 99.9)
        self.assertAlmostEqual(profit_price, 120.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ma_length=strategy_data["fast_ma_length"],
            slow_ma_length=strategy_data["slow_ma_length"],
            stop_loss_percent=strategy_data["stop_loss_percent"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertLess(config.fast_ma_length, config.slow_ma_length)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            strategy_data["instrument_id"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_crossover_strategy")

        self.assertIs(
            descriptor.strategy_cls,
            DualMovingAverageCrossoverStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DualMovingAverageCrossoverStrategyConfig,
        )

    def test_invalid_period_order_is_rejected(self) -> None:
        config = DualMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
            ),
            fast_ma_length=21,
            slow_ma_length=10,
        )

        with self.assertRaisesRegex(ValueError, "fast_ma_length"):
            DualMovingAverageCrossoverStrategy(config)


if __name__ == "__main__":
    unittest.main()
