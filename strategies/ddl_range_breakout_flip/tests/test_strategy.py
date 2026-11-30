import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ddl_range_breakout_flip import DdlRangeBreakoutFlip, DdlRangeBreakoutFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DdlRangeBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DdlRangeBreakoutFlip(config)
        self.assertEqual(strategy.config.signal_long_pct, -3.0)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_timeout_precedes_levels_and_pending():
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _:False),_held_bars=29,_update_levels=Mock(),
        _lastbull=0,_lastbear=0,_has_pending=lambda:True,cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DdlRangeBreakoutFlip._holding_limit_reached,strategy)
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    bar=SimpleNamespace(bar_type='bar',close=scalar(90),open=scalar(100))
    DdlRangeBreakoutFlip.on_bar(strategy,bar)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._update_levels.assert_called_once_with(bar)
