import unittest
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_quote_dca_pct_tp_long import DailyQuoteDcaPctTpLong, DailyQuoteDcaPctTpLongConfig
from strategies.daily_quote_dca_pct_tp_long.strategy import buy_condition, take_profit_hit


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyQuoteDcaPctTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyQuoteDcaPctTpLong(config)
        self.assertEqual(strategy.config.initial_capital * strategy.config.order_fraction, 100.0)
        self.assertEqual(strategy.config.take_profit_pct, 0.1)

    def test_buy_condition_weekly_mode(self):
        self.assertTrue(buy_condition(position_change=0.0, investment_period="W"))
        self.assertTrue(buy_condition(position_change=1.0, investment_period="W"))
        self.assertFalse(buy_condition(position_change=-1.0, investment_period="W"))

    def test_take_profit_hit(self):
        self.assertTrue(take_profit_hit(100.2, 100.0, 0.1))
        self.assertFalse(take_profit_hit(100.05, 100.0, 0.1))

    def test_advance_noop_without_trade(self):
        config = DailyQuoteDcaPctTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=1,
        )
        strategy = DailyQuoteDcaPctTpLong(config)
        bar_type = config.bar_type
        base_ts = 1_692_566_400_000_000_000
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("50000.0"),
            high=Price.from_str("51000.0"),
            low=Price.from_str("49000.0"),
            close=Price.from_str("50500.0"),
            volume=Quantity.from_str("100"),
            ts_event=base_ts,
            ts_init=base_ts,
        )
        strategy._advance(bar, trade=False)
        self.assertEqual(strategy._prev_position_qty, 0.0)

    def test_advance_trade_path_runs(self):
        config = DailyQuoteDcaPctTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=1,
        )
        strategy = DailyQuoteDcaPctTpLong(config)
        bar_type = config.bar_type
        base_ts = 1_692_566_400_000_000_000
        with patch.object(strategy, "_open_position", return_value=None):
            with patch.object(strategy, "_has_pending", return_value=False):
                with patch.object(strategy, "_submit_buy"):
                    for i in range(12):
                        close = 50000.0 + i * 10.0
                        ts = base_ts + i * 86_400_000_000_000
                        bar = Bar(
                            bar_type=bar_type,
                            open=Price.from_str(f"{close - 5.0}"),
                            high=Price.from_str(f"{close + 5.0}"),
                            low=Price.from_str(f"{close - 10.0}"),
                            close=Price.from_str(f"{close}"),
                            volume=Quantity.from_str("100"),
                            ts_event=ts,
                            ts_init=ts,
                        )
                        strategy._advance(bar, trade=True)
        self.assertEqual(strategy._entry_layers, 1)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('price', [99., 101.])
def test_loss_or_profit_exit_precedes_pending_and_contribution(price):
    strategy = SimpleNamespace(config=SimpleNamespace(instrument_id='id', stop_loss_pct=.2, take_profit_pct=.1),
        _open_position=lambda: SimpleNamespace(avg_px_open=100, signed_qty=2),
        _position_qty=lambda p: p.signed_qty, _prev_position_qty=2, _exit_pending=False,
        _has_pending=lambda: True, _entry_layers=3, _submit_buy=Mock(),
        cancel_all_orders=Mock(), close_all_positions=Mock())
    DailyQuoteDcaPctTpLong._advance(strategy, SimpleNamespace(close=SimpleNamespace(as_double=lambda: price)), trade=True)
    assert strategy._exit_pending and strategy._entry_layers == 3
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._submit_buy.assert_not_called()


def test_sizing_rejection_does_not_consume_layer():
    strategy = SimpleNamespace(config=SimpleNamespace(instrument_id='id', investment_period='W', max_pyramiding=5),
        _open_position=lambda: None, _position_qty=lambda p: 0, _prev_position_qty=0,
        _exit_pending=False, _has_pending=lambda: False, _entry_layers=0,
        _submit_buy=Mock(return_value=False))
    DailyQuoteDcaPctTpLong._advance(strategy, SimpleNamespace(close=SimpleNamespace(as_double=lambda: 100)), trade=True)
    assert strategy._entry_layers == 0
