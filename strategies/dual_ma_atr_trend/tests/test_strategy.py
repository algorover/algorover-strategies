import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_atr_trend import DualMaAtrTrend, DualMaAtrTrendConfig
from strategies.dual_ma_atr_trend.strategy import (
    _bullish_crossover,
    _take_profit_price,
    _trailing_stop_price,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMaAtrTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(int(config.fast_ma_length), 21)
        self.assertEqual(int(config.slow_ma_length), 49)
        self.assertEqual(config.take_profit_mode, "percentage")
        self.assertEqual(float(config.take_profit_percent), 7.0)
        self.assertEqual(float(config.take_profit_pips), 50.0)
        self.assertFalse(config.trailing_take_profit_enabled)

    def test_only_bullish_crossover_opens_a_position(self) -> None:
        self.assertTrue(_bullish_crossover(99.0, 100.0, 101.0, 100.0))
        self.assertFalse(_bullish_crossover(101.0, 100.0, 99.0, 100.0))
        self.assertFalse(_bullish_crossover(101.0, 100.0, 102.0, 101.0))

    def test_source_exit_formulas(self) -> None:
        self.assertEqual(_take_profit_price(100.0, "percentage", 7.0, 50.0, 0.1), 107.0)
        self.assertEqual(_take_profit_price(100.0, "pips", 7.0, 50.0, 0.1), 105.0)
        self.assertEqual(_trailing_stop_price(110.0, 50.0, 0.1), 105.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualMaAtrTrendConfig(**strategy_values)
        self.assertLess(int(config.fast_ma_length), int(config.slow_ma_length))
        self.assertGreater(float(config.take_profit_percent), 0.0)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_ma_atr_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMaAtrTrend)
        self.assertIs(descriptor.config_cls, DualMaAtrTrendConfig)


if __name__ == "__main__":
    unittest.main()
