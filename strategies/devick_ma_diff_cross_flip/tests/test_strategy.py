import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.devick_ma_diff_cross_flip import DevickMaDiffCrossFlip, DevickMaDiffCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DevickMaDiffCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DevickMaDiffCrossFlip(config)
        self.assertEqual(strategy.config.period, 21)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_daily_exit_precedes_pending_and_retries_next_hour():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',close_hour=17),
        signal_bar_type='bar',instrument=object(),_advance=lambda _:None,_exit_pending=False,
        portfolio=SimpleNamespace(is_net_long=lambda _:True,is_net_short=lambda _:False),
        cancel_all_orders=Mock(),close_all_positions=Mock(),_has_pending=lambda:True,_enter=Mock())
    bar=SimpleNamespace(bar_type='bar',ts_event=17*3600*10**9)
    DevickMaDiffCrossFlip.on_bar(obj,bar)
    bar.ts_event=18*3600*10**9
    DevickMaDiffCrossFlip.on_bar(obj,bar)
    assert obj._exit_pending and obj.close_all_positions.call_count==2
    obj._enter.assert_not_called()
