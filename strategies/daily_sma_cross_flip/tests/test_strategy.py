import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_sma_cross_flip import DailySmaCrossFlip, DailySmaCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailySmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailySmaCrossFlip(config)
        self.assertEqual(strategy.config.sma_length, 50)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_timeout_updates_indicator_and_closes_before_pending():
    strategy = SimpleNamespace(signal_bar_type='bar', instrument=object(),
        config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _: False), _held_bars=29,
        _prev_close=99, _prev_sma=100, sma=SimpleNamespace(value=101,update_raw=Mock()),
        _has_pending=lambda: True, cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DailySmaCrossFlip._holding_limit_reached,strategy)
    DailySmaCrossFlip.on_bar(strategy,SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:102)))
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.sma.update_raw.assert_called_once_with(102)
    assert strategy._prev_close == 102 and strategy._prev_sma == 101
