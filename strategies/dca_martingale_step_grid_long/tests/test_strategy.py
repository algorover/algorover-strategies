import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dca_martingale_step_grid_long import (
    DcaMartingaleStepGridLong,
    DcaMartingaleStepGridLongConfig,
)
from strategies.dca_martingale_step_grid_long.strategy import (
    next_safety_price,
    safety_order_fraction,
)


class DcaMartingaleStepGridLongTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DcaMartingaleStepGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DcaMartingaleStepGridLong(config)
        self.assertEqual(strategy.config.amount_multiplier, 2.0)

    def test_martingale_helpers(self) -> None:
        self.assertAlmostEqual(safety_order_fraction(0.005, 2.0, 2), 0.02)
        self.assertAlmostEqual(
            next_safety_price(
                next_order_price=100.0,
                price_step_pct=0.01,
                step_multiplier=1.5,
                safety_count=1,
            ),
            98.5,
        )

    def test_rsi_update_numeric_path(self) -> None:
        config = DcaMartingaleStepGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DcaMartingaleStepGridLong(config)
        close = 100.0
        for index in range(20):
            close += 0.5 if index % 2 == 0 else -0.3
            strategy._update_rsi(close)
        self.assertIsNotNone(strategy._prev_rsi)
        self.assertTrue(strategy._rsi.initialized)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_cycle_close_keeps_state_until_position_and_orders_are_gone():
    from strategies.dca_martingale_step_grid_long import DcaMartingaleStepGridLong
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),_cycle_active=True,_exit_pending=False,
        _avg_price=100,_safety_count=3,_next_order_price=90,_entry_price=110,
        portfolio=SimpleNamespace(is_net_long=lambda _:True),cancel_all_orders=Mock(),close_all_positions=Mock())
    DcaMartingaleStepGridLong._close_cycle(strategy)
    assert strategy._exit_pending and strategy._cycle_active and strategy._safety_count==3
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)

import pytest


@pytest.mark.parametrize('accepted', [False,True])
def test_safety_count_and_average_follow_actual_state(accepted):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',id='s',
        config=SimpleNamespace(instrument_id='id',take_profit_pct=10,stop_loss_enabled=False,
            max_safety_orders=5,order_fraction=.01,safety_order_ratio=.5,amount_multiplier=2,price_step_pct=1,step_multiplier=1.5),
        _prev_rsi=None,_update_rsi=lambda _:None,_exit_pending=False,_cycle_active=True,
        _avg_price=999,_safety_count=0,_next_order_price=95,
        cache=SimpleNamespace(positions_open=lambda **_:[SimpleNamespace(avg_px_open=100)]),
        _has_pending=lambda:False,_buy=Mock(return_value=accepted),_close_cycle=Mock())
    bar=SimpleNamespace(bar_type='bar',close=scalar(96),high=scalar(99),low=scalar(94))
    DcaMartingaleStepGridLong.on_bar(strategy,bar)
    strategy._buy.assert_called_once_with(.01,96)
    assert strategy._avg_price==100
    assert strategy._safety_count==int(accepted)
    assert strategy._next_order_price==(95*.985 if accepted else 95)
    strategy._close_cycle.assert_not_called()


def test_actual_average_loss_stop_precedes_pending():
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',id='s',
        config=SimpleNamespace(instrument_id='id',take_profit_pct=10,stop_loss_enabled=True,stop_loss_pct=5),
        _prev_rsi=None,_update_rsi=lambda _:None,_exit_pending=False,_cycle_active=True,_avg_price=999,
        cache=SimpleNamespace(positions_open=lambda **_:[SimpleNamespace(avg_px_open=100)]),
        _has_pending=lambda:True,_close_cycle=Mock())
    DcaMartingaleStepGridLong.on_bar(strategy,SimpleNamespace(bar_type='bar',close=scalar(94),high=scalar(99),low=scalar(93)))
    assert strategy._avg_price==100
    strategy._close_cycle.assert_called_once()


def test_largest_safety_leg_obeys_remaining_cap():
    from unittest.mock import patch
    from strategies.dca_martingale_step_grid_long import strategy as module
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',initial_capital=100000,leverage=1,
        order_fraction=.01,max_equivalent_leverage=1,max_total_exposure_fraction=.32),portfolio=object(),cache=object(),
        instrument=SimpleNamespace(multiplier=1,min_quantity=None,min_notional=None,make_qty=lambda v,round_down:v))
    snapshot=SimpleNamespace(current_equity=100000,current_gross_exposure=100000,reserved_open_order_exposure=0)
    with patch.object(module,'account_exposure_snapshot',return_value=snapshot):
        assert DcaMartingaleStepGridLong._qty(strategy,100,fraction=.16) is None
