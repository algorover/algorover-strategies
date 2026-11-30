import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_moving_average_crossover import (
    DoubleMovingAverageCrossover,
    DoubleMovingAverageCrossoverConfig,
)
from strategies.double_moving_average_crossover.strategy import (
    _SourceMovingAverages,
    _exit_prices,
    _ohlc4,
    _trade_signal,
)



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])

class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DoubleMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(int(config.fast_ma_length), 15)
        self.assertEqual(int(config.slow_ma_length), 21)
        self.assertFalse(config.invert_trade_direction)
        self.assertEqual(int(config.take_profit_units), 100)
        self.assertEqual(int(config.stop_loss_units), 100)
        self.assertEqual(int(config.trailing_stop_units), 0)
        self.assertEqual(int(config.trailing_offset_units), 0)

    def test_ohlc4_and_moving_average_definitions(self) -> None:
        self.assertEqual(_ohlc4(8.0, 12.0, 6.0, 10.0), 9.0)
        averages = _SourceMovingAverages(2, 3)
        self.assertFalse(averages.update(1.0))
        self.assertFalse(averages.update(2.0))
        self.assertTrue(averages.update(3.0))
        self.assertAlmostEqual(averages.fast, 2.5555555555555554)
        self.assertEqual(averages.slow, 2.0)

    def test_direction_and_equality_match_source(self) -> None:
        self.assertEqual(_trade_signal(9.0, 10.0, 10.0, 10.0, inverted=False), 1)
        self.assertEqual(_trade_signal(10.0, 10.0, 9.0, 10.0, inverted=False), -1)
        self.assertEqual(_trade_signal(9.0, 10.0, 10.0, 10.0, inverted=True), -1)
        self.assertEqual(_trade_signal(10.0, 10.0, 9.0, 10.0, inverted=True), 1)

    def test_exit_units_match_source_formulas(self) -> None:
        long_take_profit, long_stop_loss = _exit_prices(100.0, 100, 100, is_long=True)
        short_take_profit, short_stop_loss = _exit_prices(100.0, 100, 100, is_long=False)
        self.assertAlmostEqual(long_take_profit, 110.0)
        self.assertAlmostEqual(long_stop_loss, 90.0)
        self.assertAlmostEqual(short_take_profit, 90.0)
        self.assertAlmostEqual(short_stop_loss, 110.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DoubleMovingAverageCrossoverConfig(**strategy_values)
        self.assertLess(int(config.fast_ma_length), int(config.slow_ma_length))
        self.assertGreaterEqual(int(config.take_profit_units), 0)
        self.assertGreaterEqual(int(config.stop_loss_units), 1)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("double_moving_average_crossover")
        self.assertIs(descriptor.strategy_cls, DoubleMovingAverageCrossover)
        self.assertIs(descriptor.config_cls, DoubleMovingAverageCrossoverConfig)


if __name__ == "__main__":
    unittest.main()
