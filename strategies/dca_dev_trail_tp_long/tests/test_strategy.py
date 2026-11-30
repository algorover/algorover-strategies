import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dca_dev_trail_tp_long import DcaDevTrailTpLong, DcaDevTrailTpLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DcaDevTrailTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DcaDevTrailTpLong(config)
        self.assertEqual(strategy.config.take_profit_pct, 0.6)
        self.assertEqual(strategy.config.max_dca_orders, 10)

    def test_advance_synthetic_bars(self):
        config = DcaDevTrailTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DcaDevTrailTpLong(config)
        price = 60000.0
        for i in range(12):
            strategy._advance(_bar(price, i + 1).close.as_double(), trade=False)
            price *= 0.985
        first = strategy._advance(60000.0, trade=True)
        self.assertTrue(first["add"])
        self.assertFalse(first["hit_trail"])
        strategy._last_buy_price = 60000.0
        strategy._buy_count = 1
        dip = strategy._advance(59000.0, trade=True)
        self.assertTrue(dip["add"])
        strategy._last_buy_price = 59000.0
        rally = strategy._advance(59500.0, trade=True)
        self.assertFalse(rally["add"])
        self.assertIsNotNone(rally["trail"])


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_timeout_preserves_cycle_until_actual_flat():
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_net_long=lambda _:True),_held_bars=29,_exit_pending=False,_buy_count=10,
        _advance=lambda *a,**kw:dict(hit_trail=False,add=False,trail=None),_has_pending=lambda:True,
        cancel_all_orders=Mock(),close_all_positions=Mock(),_reset_cycle=Mock())
    bar=SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:50))
    DcaDevTrailTpLong.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy._buy_count==10
    strategy._reset_cycle.assert_not_called()
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
