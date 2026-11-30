import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_percent_r_reversal import DailyPercentRReversal
from strategies.daily_percent_r_reversal import DailyPercentRReversalConfig
from strategies.daily_percent_r_reversal.strategy import _bar_action
from strategies.daily_percent_r_reversal.strategy import _percent_r
from strategies.daily_percent_r_reversal.strategy import _should_enter_long


class DailyPercentRReversalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DailyPercentRReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            low_marker=-87,
            high_marker=-20,
            length=3,
            source="close",
            order_fraction=0.1,
            warmup_days=1,
        )
        strategy = DailyPercentRReversal(config)
        self.assertEqual(strategy.config.low_marker, -87)
        self.assertEqual(strategy.config.high_marker, -20)
        self.assertEqual(strategy.config.length, 3)
        self.assertEqual(strategy.config.source, "close")

    def test_percent_r_uses_current_source_and_high_low_window(self):
        value = _percent_r(
            highs=[110.0, 120.0, 115.0],
            lows=[90.0, 100.0, 95.0],
            sources=[100.0, 105.0, 102.0],
            length=3,
        )
        self.assertAlmostEqual(value, -60.0)

    def test_signal_preserves_strict_marker_boundaries(self):
        self.assertTrue(_should_enter_long(-60.0, -87, -20))
        self.assertFalse(_should_enter_long(-87.0, -87, -20))
        self.assertFalse(_should_enter_long(-20.0, -87, -20))
        self.assertFalse(_should_enter_long(None, -87, -20))

    def test_flat_window_has_no_signal(self):
        self.assertIsNone(_percent_r([10.0] * 3, [10.0] * 3, [10.0] * 3, 3))

    def test_open_position_closes_without_same_bar_reentry(self):
        self.assertEqual(_bar_action(is_long=True, is_non_flat=True, has_signal=True), "close")
        self.assertEqual(_bar_action(is_long=False, is_non_flat=True, has_signal=True), "enter")

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DailyPercentRReversalConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            low_marker=values["low_marker"],
            high_marker=values["high_marker"],
            length=values["length"],
            source=values["source"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertLess(config.low_marker, config.high_marker)
        self.assertGreater(config.length, 0)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_actual_handler_closes_without_new_signal():
    strategy = SimpleNamespace(signal_bar_type='bar', instrument=object(),
        config=SimpleNamespace(instrument_id='id', low_marker=-87, high_marker=-20),
        portfolio=SimpleNamespace(is_net_long=lambda _: True),
        _update_window=lambda _: None, _has_pending=lambda: False,
        close_all_positions=Mock(), _enter_long=Mock())
    scalar = lambda v: SimpleNamespace(as_double=lambda: v)
    bar = SimpleNamespace(bar_type='bar', low=scalar(90), high=scalar(100))
    DailyPercentRReversal.on_bar(strategy, bar)
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._enter_long.assert_not_called()
