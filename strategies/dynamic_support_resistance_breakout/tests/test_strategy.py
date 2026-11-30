import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_support_resistance_breakout.strategy import DynamicBreakoutSignalState
from strategies.dynamic_support_resistance_breakout.strategy import DynamicSupportResistanceBreakoutConfig


class DynamicBreakoutSignalStateTest(unittest.TestCase):
    def test_explicit_fmz_defaults_are_accepted(self) -> None:
        config = DynamicSupportResistanceBreakoutConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            pivot_length=5,
            zone_offset_percent=0.1,
            moving_average_length=200,
            risk_percent=0.01,
            reward_risk_ratio=2.0,
            warmup_days=9,
        )

        self.assertEqual(config.pivot_length, 5)
        self.assertEqual(config.zone_offset_percent, 0.1)
        self.assertEqual(config.moving_average_length, 200)
        self.assertEqual(config.initial_capital * config.risk_percent, 100.0)
        self.assertEqual(config.reward_risk_ratio, 2.0)

    def test_confirmed_resistance_breakout_enters_long(self) -> None:
        state = DynamicBreakoutSignalState(pivot_length=1, moving_average_length=2)
        state.update(6.0, 10.0, 5.0, 7.0)
        state.update(7.0, 12.0, 6.0, 8.0)
        state.update(8.0, 10.0, 4.0, 7.0)
        state.update(11.0, 14.0, 9.0, 13.0)

        signal = state.update(13.0, 15.0, 12.0, 14.0)

        self.assertTrue(signal.enter_long)
        self.assertFalse(signal.enter_short)
        self.assertEqual(signal.stop_price, 9.0)

    def test_confirmed_support_breakout_enters_short(self) -> None:
        state = DynamicBreakoutSignalState(pivot_length=1, moving_average_length=2)
        state.update(6.0, 10.0, 5.0, 7.0)
        state.update(5.0, 9.0, 3.0, 5.0)
        state.update(5.0, 8.0, 5.0, 6.0)
        state.update(4.0, 8.0, 2.0, 2.0)

        signal = state.update(2.0, 7.0, 1.0, 1.0)

        self.assertFalse(signal.enter_long)
        self.assertTrue(signal.enter_short)
        self.assertEqual(signal.stop_price, 8.0)

    def test_open_position_suppresses_entry(self) -> None:
        state = DynamicBreakoutSignalState(pivot_length=1, moving_average_length=2)
        state.update(6.0, 10.0, 5.0, 7.0)
        state.update(7.0, 12.0, 6.0, 8.0)
        state.update(8.0, 10.0, 4.0, 7.0)
        state.update(11.0, 14.0, 9.0, 13.0)

        signal = state.update(13.0, 15.0, 12.0, 14.0, is_flat=False)

        self.assertFalse(signal.enter_long)
        self.assertFalse(signal.enter_short)
        self.assertIsNone(signal.stop_price)


class DefaultPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package = Path(__file__).parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text(encoding="utf-8"))
        metadata = json.loads((package / "marketplace.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = DynamicSupportResistanceBreakoutConfig.parse(json.dumps(strategy))

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.pivot_length, 0)
        self.assertGreater(config.moving_average_length, 0)
        self.assertGreater(config.warmup_days * 24, config.moving_average_length)
        self.assertEqual(metadata["slug"], "dynamic-support-resistance-breakout")


if __name__ == "__main__":
    unittest.main()
