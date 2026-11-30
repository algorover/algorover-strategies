import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.pivot_reversal.strategy import PivotReversalConfig
from strategies.pivot_reversal.strategy import PivotReversalSignalState


class PivotReversalSignalStateTest(unittest.TestCase):
    def test_explicit_fmz_defaults_are_accepted(self) -> None:
        config = PivotReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            left_bars=4,
            right_bars=2,
        )

        self.assertEqual(config.left_bars, 4)
        self.assertEqual(config.right_bars, 2)

    def test_confirmed_pivots_arm_one_tick_beyond_the_level(self) -> None:
        state = PivotReversalSignalState(left_bars=2, right_bars=1)
        bars = [
            (8.0, 5.0),
            (9.0, 4.0),
            (12.0, 2.0),
            (10.0, 3.0),
        ]

        signals = [state.update(high, low, 0.5) for high, low in bars]

        self.assertEqual(signals[-1].pivot_high, 12.0)
        self.assertEqual(signals[-1].pivot_low, 2.0)
        self.assertEqual(signals[-1].long_trigger, 12.5)
        self.assertEqual(signals[-1].short_trigger, 1.5)

    def test_crossed_trigger_disarms_only_its_direction(self) -> None:
        state = PivotReversalSignalState(left_bars=2, right_bars=1)
        for high, low in [(8.0, 5.0), (9.0, 4.0), (12.0, 2.0), (10.0, 3.0)]:
            state.update(high, low, 0.5)

        signal = state.update(12.5, 2.5, 0.5)

        self.assertIsNone(signal.long_trigger)
        self.assertEqual(signal.short_trigger, 1.5)


class DefaultPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = PivotReversalConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            left_bars=strategy["left_bars"],
            right_bars=strategy["right_bars"],
            notional_fraction=strategy["notional_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.left_bars, 0)
        self.assertGreater(config.right_bars, 0)
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
