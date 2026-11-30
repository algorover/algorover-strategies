import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_momentum_breakout import (
    DualMaMomentumBreakout,
    DualMaMomentumBreakoutConfig,
)
from strategies.dual_ma_momentum_breakout.strategy import _entry_signals, _initial_stop


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_are_representable(self) -> None:
        config = DualMaMomentumBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.converging_length, 100)
        self.assertEqual(config.increment, 10.0)
        self.assertEqual(config.fast_length, 10)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_smoothing, 5)
        self.assertEqual(config.rsi_threshold, 10.0)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_multiplier, 0.3)
        self.assertEqual(config.order_fraction, 0.00075065)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        strategy_payload["instrument_id"] = InstrumentId.from_str(strategy_payload["instrument_id"])
        strategy_payload["bar_type"] = BarType.from_str(strategy_payload["bar_type"])
        config = DualMaMomentumBreakoutConfig(**strategy_payload)
        strategy = DualMaMomentumBreakout(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertGreater(config.warmup_days, 0)

    def test_threshold_crosses_keep_source_direction(self) -> None:
        long_signal = _entry_signals(
            smoothed_rsi=61.0,
            previous_smoothed_rsi=59.0,
            threshold=10.0,
            fast_ma=102.0,
            converging_ma=100.0,
        )
        short_signal = _entry_signals(
            smoothed_rsi=39.0,
            previous_smoothed_rsi=41.0,
            threshold=10.0,
            fast_ma=98.0,
            converging_ma=100.0,
        )
        self.assertEqual(long_signal, (True, False, True, False))
        self.assertEqual(short_signal, (False, True, False, True))

    def test_entries_only_fire_on_threshold_transition(self) -> None:
        repeated = _entry_signals(
            smoothed_rsi=65.0,
            previous_smoothed_rsi=64.0,
            threshold=10.0,
            fast_ma=102.0,
            converging_ma=100.0,
        )
        self.assertEqual(repeated, (False, False, True, False))

    def test_atr_stops_are_captured_from_entry_bar_extremes(self) -> None:
        self.assertAlmostEqual(
            _initial_stop(long=True, high=105.0, low=99.0, atr=4.0, multiplier=0.3),
            97.8,
        )
        self.assertAlmostEqual(
            _initial_stop(long=False, high=105.0, low=99.0, atr=4.0, multiplier=0.3),
            106.2,
        )


if __name__ == "__main__":
    unittest.main()
