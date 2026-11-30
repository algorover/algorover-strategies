import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_market_dca_long import DailyMarketDcaLong, DailyMarketDcaLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, day: int) -> Bar:
    dt = datetime(2026, 1, day, tzinfo=timezone.utc)
    ts = int(dt.timestamp() * 1_000_000_000)
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyMarketDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyMarketDcaLong(config)
        self.assertEqual(strategy.config.initial_capital * strategy.config.order_fraction, 1000.0)

    def test_warmup_does_not_consume_calendar_day(self):
        config = DailyMarketDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyMarketDcaLong(config)
        strategy._maybe_invest(_make_bar(100000.0, day=1), trade=False)
        strategy._maybe_invest(_make_bar(100100.0, day=1), trade=False)
        self.assertIsNone(strategy._last_invest_date)

    def test_calendar_day_dedup(self):
        config = DailyMarketDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyMarketDcaLong(config)
        strategy._last_invest_date = "2026-01-01"
        strategy._maybe_invest(_make_bar(100100.0, day=1), trade=True)
        self.assertEqual(strategy._last_invest_date, "2026-01-01")


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_exit_precedes_pending_order_and_retries_until_flat():
    strategy = SimpleNamespace(signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id='id', max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _: False), _held_bars=29, _exit_pending=False,
        _has_pending=lambda: True, _maybe_invest=Mock(), cancel_all_orders=Mock(),
        close_all_positions=Mock())
    DailyMarketDcaLong.on_bar(strategy, _make_bar(100, day=1))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._maybe_invest.assert_not_called()
    assert strategy._exit_pending
    DailyMarketDcaLong.on_bar(strategy, _make_bar(100, day=2))
    assert strategy.close_all_positions.call_count == 2
    strategy.portfolio.is_flat = lambda _: True
    DailyMarketDcaLong.on_bar(strategy, _make_bar(100, day=3))
    strategy._maybe_invest.assert_not_called()
    strategy._has_pending = lambda: False
    DailyMarketDcaLong.on_bar(strategy, _make_bar(100, day=4))
    assert strategy._held_bars == 0 and not strategy._exit_pending
    strategy._maybe_invest.assert_called_once()


def test_daily_contribution_dedup_uses_managed_entry():
    strategy = SimpleNamespace(_last_invest_date=None, _has_pending=lambda: False,
        _submit_entry=Mock())
    bar = _make_bar(100, day=1)
    DailyMarketDcaLong._maybe_invest(strategy, bar, trade=True)
    DailyMarketDcaLong._maybe_invest(strategy, bar, trade=True)
    strategy._submit_entry.assert_called_once_with(100)
