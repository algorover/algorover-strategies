from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_pmax_explorer_jn9h import TvPmaxExplorerJn9h
from strategies.tv_pmax_explorer_jn9h import TvPmaxExplorerJn9hConfig
from strategies.tv_pmax_explorer_jn9h.strategy import PmaxExplorerSignalState
from strategies.tv_pmax_explorer_jn9h.strategy import _timestamp_ns


class PmaxExplorerSignalTests(unittest.TestCase):
    def test_default_parameters_match_source(self) -> None:
        config = TvPmaxExplorerJn9hConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        strategy = TvPmaxExplorerJn9h(config)
        self.assertEqual(strategy.config.ma_type, "EMA")
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.atr_multiplier, 3.0)
        self.assertEqual(strategy.config.moving_average_length, 10)
        self.assertTrue(strategy.config.change_atr)

    def test_ma_pmax_cross_emits_long_and_short(self) -> None:
        state = PmaxExplorerSignalState(
            ma_type="EMA",
            moving_average_length=1,
            atr_period=1,
            atr_multiplier=1.0,
            change_atr=True,
        )
        outputs = [
            state.update(11.0, 9.0, 10.0),
            state.update(12.0, 10.0, 11.0),
            state.update(8.0, 6.0, 7.0),
            state.update(14.0, 12.0, 13.0),
        ]
        self.assertEqual(outputs[2][:2], (False, True))
        self.assertEqual(outputs[3][:2], (True, False))

    def test_hl2_source_ignores_close_for_average(self) -> None:
        first = PmaxExplorerSignalState(
            ma_type="EMA", moving_average_length=1, atr_period=1, atr_multiplier=1.0, change_atr=True,
        )
        second = PmaxExplorerSignalState(
            ma_type="EMA", moving_average_length=1, atr_period=1, atr_multiplier=1.0, change_atr=True,
        )
        first_result = first.update(12.0, 8.0, 9.0)
        second_result = second.update(12.0, 8.0, 11.0)
        self.assertAlmostEqual(first.moving_average._ema.value, 10.0)  # type: ignore[attr-defined]
        self.assertAlmostEqual(second.moving_average._ema.value, 10.0)  # type: ignore[attr-defined]
        self.assertEqual(first_result[2], second_result[2])

    def test_timerange_parses_pine_defaults(self) -> None:
        start = _timestamp_ns("2005-01-01T00:00:00+00:00")
        end = _timestamp_ns("9999-01-01T23:59:59+00:00")
        self.assertLess(start, end)


class PresetAndPackageTests(unittest.TestCase):
    def test_preset_aligns_with_backtest_market(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload["strategy"]
        config = TvPmaxExplorerJn9hConfig(
            **{
                **raw,
                "instrument_id": InstrumentId.from_str(raw["instrument_id"]),
                "bar_type": BarType.from_str(raw["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.tv_pmax_explorer_jn9h as package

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
        self.assertEqual(config_types, {TvPmaxExplorerJn9hConfig})
        self.assertEqual(strategy_types, {TvPmaxExplorerJn9h})


if __name__ == "__main__":
    unittest.main()
