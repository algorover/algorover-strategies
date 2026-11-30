import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.moving_average_breakout_filter_dynamic_stop import (
    MovingAverageBreakoutFilterDynamicStopStrategy,
)
from strategies.moving_average_breakout_filter_dynamic_stop import (
    MovingAverageBreakoutFilterDynamicStopStrategyConfig,
)
from strategies.moving_average_breakout_filter_dynamic_stop.strategy import (
    _entry_signal,
)
from strategies.moving_average_breakout_filter_dynamic_stop.strategy import (
    _exit_prices,
)
from strategies.moving_average_breakout_filter_dynamic_stop.strategy import (
    _MovingAverage,
)


class MovingAverageBreakoutFilterDynamicStopStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MovingAverageBreakoutFilterDynamicStopStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            ma_length=14,
            ma_type="SMA",
            take_profit_percent=1.0,
            filter_ma_length=50,
            filter_ma_type="SMA",
            use_dynamic_stop_loss=False,
            dynamic_stop_loss_percent=1.0,
        )

        strategy = MovingAverageBreakoutFilterDynamicStopStrategy(config)

        self.assertEqual(strategy.config.ma_length, 14)
        self.assertEqual(strategy.config.filter_ma_length, 50)
        self.assertFalse(strategy.config.use_dynamic_stop_loss)

    def test_signal_preserves_direction_and_filter(self) -> None:
        self.assertEqual(_entry_signal(99.0, 100.0, 102.0, 101.0, 100.5), 1)
        self.assertEqual(_entry_signal(101.0, 100.0, 98.0, 99.0, 99.5), -1)
        self.assertEqual(_entry_signal(99.0, 100.0, 101.0, 100.0, 102.0), 0)
        self.assertEqual(_entry_signal(101.0, 100.0, 99.0, 100.0, 98.0), 0)

    def test_static_exit_prices_use_previous_bar_extremes(self) -> None:
        self.assertEqual(_exit_prices(1, 100.0, 96.0, 104.0, 1.0, False, 1.0), (101.0, 96.0))
        self.assertEqual(_exit_prices(-1, 100.0, 96.0, 104.0, 1.0, False, 1.0), (99.0, 104.0))

    def test_dynamic_exit_prices_use_entry_close_percentages(self) -> None:
        self.assertEqual(_exit_prices(1, 100.0, 96.0, 104.0, 1.0, True, 2.0), (101.0, 98.0))
        self.assertEqual(_exit_prices(-1, 100.0, 96.0, 104.0, 1.0, True, 2.0), (99.0, 102.0))

    def test_moving_average_variants(self) -> None:
        sma = _MovingAverage(3, "SMA")
        wma = _MovingAverage(3, "WMA")
        ema = _MovingAverage(3, "EMA")
        for value in (1.0, 2.0):
            self.assertIsNone(sma.update(value))
            self.assertIsNone(wma.update(value))
            self.assertIsNone(ema.update(value))
        self.assertEqual(sma.update(3.0), 2.0)
        self.assertEqual(wma.update(3.0), 14.0 / 6.0)
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MovingAverageBreakoutFilterDynamicStopStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ma_length=strategy_data["ma_length"],
            ma_type=strategy_data["ma_type"],
            take_profit_percent=strategy_data["take_profit_percent"],
            filter_ma_length=strategy_data["filter_ma_length"],
            filter_ma_type=strategy_data["filter_ma_type"],
            use_dynamic_stop_loss=strategy_data["use_dynamic_stop_loss"],
            dynamic_stop_loss_percent=strategy_data["dynamic_stop_loss_percent"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertIn(config.ma_type, {"SMA", "EMA", "WMA"})
        self.assertIn(config.filter_ma_type, {"SMA", "EMA", "WMA"})
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            strategy_data["instrument_id"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("moving_average_breakout_filter_dynamic_stop", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(
            descriptor.strategy_cls,
            MovingAverageBreakoutFilterDynamicStopStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            MovingAverageBreakoutFilterDynamicStopStrategyConfig,
        )

    def test_invalid_average_type_is_rejected(self) -> None:
        config = MovingAverageBreakoutFilterDynamicStopStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            ma_type="HMA",
        )

        with self.assertRaisesRegex(ValueError, "ma_type"):
            MovingAverageBreakoutFilterDynamicStopStrategy(config)


if __name__ == "__main__":
    unittest.main()
