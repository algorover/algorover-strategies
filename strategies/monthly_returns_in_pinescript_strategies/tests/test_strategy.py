import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.monthly_returns_in_pinescript_strategies import MonthlyReturnsPivotReversal
from strategies.monthly_returns_in_pinescript_strategies import MonthlyReturnsPivotReversalConfig
from strategies.monthly_returns_in_pinescript_strategies.strategy import PivotReversalState


class PivotReversalStateTests(unittest.TestCase):
    def test_fmz_defaults_construct(self) -> None:
        config = MonthlyReturnsPivotReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL"),
            left_bars=2,
            right_bars=2,
            return_precision=2,
            order_fraction=0.25,
            warmup_days=5,
        )
        self.assertIsInstance(MonthlyReturnsPivotReversal(config), MonthlyReturnsPivotReversal)

    def test_pivot_flags_persist_until_their_levels_break(self) -> None:
        state = PivotReversalState(left_bars=1, right_bars=1)
        self.assertEqual((False, False), self._flags(state.update(1.0, 0.5)))
        self.assertEqual((False, False), self._flags(state.update(3.0, 1.5)))
        self.assertEqual((True, False), self._flags(state.update(2.0, 1.0)))
        self.assertEqual((True, True), self._flags(state.update(2.5, 2.0)))
        self.assertEqual((False, True), self._flags(state.update(3.5, 1.2)))
        self.assertEqual((False, False), self._flags(state.update(4.0, 0.7)))

    def test_asymmetric_pivot_confirmation_uses_both_wings(self) -> None:
        state = PivotReversalState(left_bars=2, right_bars=1)
        state.update(1.0, 3.0)
        state.update(2.0, 2.0)
        state.update(5.0, 1.0)
        signals = state.update(4.0, 2.0)
        self.assertEqual((True, True), self._flags(signals))

    @staticmethod
    def _flags(signals) -> tuple[bool, bool]:
        return signals.long_enabled, signals.short_enabled


class DefaultPresetTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = MonthlyReturnsPivotReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            left_bars=strategy_data["left_bars"],
            right_bars=strategy_data["right_bars"],
            return_precision=strategy_data["return_precision"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.left_bars, 0)
        self.assertGreater(config.right_bars, 0)
        self.assertGreater(config.warmup_days, 0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)


if __name__ == "__main__":
    unittest.main()
