import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_golden_cross import (
    DualMovingAverageGoldenCross,
    DualMovingAverageGoldenCrossConfig,
)
from strategies.dual_moving_average_golden_cross.strategy import (
    _SourceSignal,
    _pine_round,
    _trade_decision,
    _volume_weighted_average,
    _weighted_average,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageGoldenCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(int(config.hull_ma_length), 420)
        self.assertEqual(int(config.hull_cross_length), 3)
        self.assertEqual(int(config.vwma_length), 14)

    def test_source_rounding_and_weighted_averages(self) -> None:
        self.assertEqual(_pine_round(1.5), 2)
        self.assertEqual(_pine_round(2.5), 3)
        self.assertAlmostEqual(_weighted_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)
        self.assertAlmostEqual(
            _volume_weighted_average([10.0, 20.0], [1.0, 3.0], 2),
            17.5,
        )

    def test_signal_direction_tracks_hull_slope(self) -> None:
        signal = _SourceSignal(hull_cross_length=3, vwma_length=1)
        outputs = [signal.update(close, 1.0) for close in [10.0, 9.0, 8.0, 9.0, 10.0]]
        ready = [value for value in outputs if value is not None]
        self.assertEqual([value[0] for value in ready], [0, 1])
        self.assertGreater(ready[-1][1], ready[-2][1])

    def test_position_lifecycle_and_filter_match_source(self) -> None:
        self.assertEqual(
            _trade_decision(1, 90.0, 100.0, is_long=False, is_short=True),
            (True, 1),
        )
        self.assertEqual(
            _trade_decision(1, 110.0, 100.0, is_long=False, is_short=True),
            (True, 0),
        )
        self.assertEqual(
            _trade_decision(-1, 110.0, 100.0, is_long=True, is_short=False),
            (True, -1),
        )
        self.assertEqual(
            _trade_decision(-1, 90.0, 100.0, is_long=True, is_short=False),
            (True, 0),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualMovingAverageGoldenCrossConfig(**strategy_values)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.hull_ma_length) + 3)
        self.assertGreater(int(config.hull_cross_length), 0)
        self.assertGreater(int(config.vwma_length), 0)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_golden_cross")
        self.assertIs(descriptor.strategy_cls, DualMovingAverageGoldenCross)
        self.assertIs(descriptor.config_cls, DualMovingAverageGoldenCrossConfig)


if __name__ == "__main__":
    unittest.main()
