import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.delta_rsi_signal_cross_flip import DeltaRsiSignalCrossFlip, DeltaRsiSignalCrossFlipConfig
from strategies.delta_rsi_signal_cross_flip.strategy import _poly_diff


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DeltaRsiSignalCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DeltaRsiSignalCrossFlip(config)
        self.assertEqual(strategy.config.frame_length, 50)

    def test_poly_diff_matches_pine_window_order(self):
        ascending = [float(30 + i) for i in range(50)]
        descending = [float(70 - i) for i in range(50)]
        self.assertGreater(_poly_diff(ascending, 50, 3), 0.0)
        self.assertLess(_poly_diff(descending, 50, 3), 0.0)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def test_holding_limit_exit_precedes_signal_readiness_and_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=168),
        signal_bar_type='bar',instrument=object(),_advance=lambda _:None,_held_bars=167,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DeltaRsiSignalCrossFlip._holding_limit_reached(strategy)
    DeltaRsiSignalCrossFlip.on_bar(strategy,SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:100)))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()


def test_polynomial_derivative_scales_with_rsi_units():
    values=[.3+.001*i+.0001*i*i for i in range(50)]
    assert _poly_diff([100*v for v in values],50,3)==pytest.approx(100*_poly_diff(values,50,3))
