import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.delta_sma_yearly_threshold_long import (
    DeltaSmaYearlyThresholdLong,
    DeltaSmaYearlyThresholdLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DeltaSmaYearlyThresholdLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DeltaSmaYearlyThresholdLong(config)
        self.assertEqual(strategy.config.lookback_bars, 365)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_without_sell_signal_despite_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=(False,False)),_held_bars=83,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DeltaSmaYearlyThresholdLong._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DeltaSmaYearlyThresholdLong.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
