import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.demark_reversal_points_cc import DemarkReversalPointsCc
from strategies.demark_reversal_points_cc import DemarkReversalPointsCcConfig
from strategies.demark_reversal_points_cc.strategy import _DemarkState


class DemarkStateTests(unittest.TestCase):
    def test_descending_and_ascending_windows_emit_single_crosses(self):
        state = _DemarkState(length=9, lookback_length=4)

        signals = [state.update(100.0) for _ in range(14)]
        signals.extend(state.update(float(price)) for price in range(99, 79, -1))
        self.assertEqual(signals.count(1), 1)
        self.assertEqual(signals.count(-1), 0)

        signals = [state.update(float(price)) for price in range(80, 111)]
        self.assertEqual(signals.count(-1), 1)

    def test_current_close_is_not_used_until_the_next_bar(self):
        state = _DemarkState(length=1, lookback_length=1)
        self.assertEqual(state.update(10.0), 0)
        self.assertEqual(state.update(10.0), 0)
        self.assertEqual(state.update(1.0), 0)
        self.assertEqual(state.update(1.0), 1)

    def test_reset_clears_signal_history(self):
        state = _DemarkState(length=1, lookback_length=1)
        state.update(2.0)
        state.update(1.0)
        state.update(1.0)
        state.reset()
        self.assertEqual(state.update(3.0), 0)


class PackageTests(unittest.TestCase):
    def test_config_constructs_with_source_defaults(self):
        config = DemarkReversalPointsCcConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemarkReversalPointsCc(config)
        self.assertEqual(strategy.config.length, 9)
        self.assertEqual(strategy.config.lb_length, 4)
        self.assertEqual(strategy.config.warmup_days, 3)

    def test_fraction_above_envelope_is_rejected(self):
        config = DemarkReversalPointsCcConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            order_fraction=0.61,
            max_total_exposure_fraction=0.6,
        )
        with self.assertRaisesRegex(ValueError, "order_fraction exceeds exposure envelope"):
            DemarkReversalPointsCc(config)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_exit_without_new_demark_cross_and_with_pending():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=42),
        signal_bar_type='bar',instrument=object(),_state=SimpleNamespace(update=Mock(return_value=0)),_held_bars=41,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    obj._holding_limit_reached=lambda:DemarkReversalPointsCc._holding_limit_reached(obj)
    DemarkReversalPointsCc.on_bar(obj,SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:100)))
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)
    obj._enter.assert_not_called()
