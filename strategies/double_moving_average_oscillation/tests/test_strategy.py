import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_moving_average_oscillation import (
    DoubleMovingAverageOscillation,
    DoubleMovingAverageOscillationConfig,
)
from strategies.double_moving_average_oscillation.strategy import _SignalState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalStateTests(unittest.TestCase):
    def test_default_parameters_match_fmz_source(self):
        config = DoubleMovingAverageOscillationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(config.ema_length, 14)
        self.assertEqual(config.apz_period, 20)
        self.assertEqual(config.band_pct, 2.0)
        self.assertFalse(config.reverse)
        self.assertEqual(config.trade_start_ns, 1_104_537_600_000_000_000)

    def test_components_must_agree(self):
        state = _SignalState(ema_length=14, apz_period=20, band_pct=2.0)
        state.ema_position = 1
        state.apz_position = -1
        state.previous_high = 100.0
        state.previous_low = 99.0
        state.previous_close = 100.0
        self.assertEqual(state.update(100.0, 99.0, 100.0), 0)

    def test_apz_state_persists_without_a_new_band_break(self):
        state = _SignalState(ema_length=14, apz_period=20, band_pct=2.0)
        state.apz_position = 1
        state.update(101.0, 99.0, 100.0)
        self.assertEqual(state.apz_position, 1)

    def test_matching_bearish_states_produce_short_signal(self):
        state = _SignalState(ema_length=14, apz_period=20, band_pct=2.0)
        state.ema_position = -1
        state.apz_position = -1
        state.previous_high = 100.0
        state.previous_low = 99.0
        state.previous_close = 100.0
        self.assertEqual(state.update(100.0, 99.0, 100.0), -1)


class PackageTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        config = DoubleMovingAverageOscillationConfig(**strategy_values)
        DoubleMovingAverageOscillation(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_marketplace_version_and_slug(self):
        payload = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(payload["slug"], "double-moving-average-oscillation")


if __name__ == "__main__":
    unittest.main()
