import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.double_inside_bar_trend import DoubleInsideBarTrend, DoubleInsideBarTrendConfig
from strategies.double_inside_bar_trend.strategy import double_inside_bar, hull_moving_average



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])

class DoubleInsideBarTrendTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DoubleInsideBarTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_length=45,
            atr_length=50,
            atr_factor=2.5,
            take_profit_ratio=2.0,
            stop_loss_type="ATR",
            fixed_stop_loss_pips=10.0,
            fixed_take_profit_pips=20.0,
            use_risk_management=True,
            risk_percent=1.0,
        )
        strategy = DoubleInsideBarTrend(config)
        self.assertEqual(strategy.config.ma_length, 45)
        self.assertEqual(strategy.config.atr_length, 50)

    def test_double_inside_bar_matches_strict_source_pattern(self):
        self.assertTrue(double_inside_bar([12.0, 11.0, 10.0], [5.0, 6.0, 7.0]))
        self.assertFalse(double_inside_bar([12.0, 12.0, 10.0], [5.0, 6.0, 7.0]))
        self.assertFalse(double_inside_bar([12.0, 11.0, 10.0], [5.0, 5.0, 7.0]))

    def test_hma_warmup_and_latest_value(self):
        values = [float(value) for value in range(1, 8)]
        self.assertIsNone(hull_moving_average(values[:5], 5))
        self.assertAlmostEqual(hull_moving_average(values, 5), 7.333333333333333)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DoubleInsideBarTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("double_inside_bar_trend")
        self.assertIs(descriptor.config_cls, DoubleInsideBarTrendConfig)
        self.assertIs(descriptor.strategy_cls, DoubleInsideBarTrend)


if __name__ == "__main__":
    unittest.main()
