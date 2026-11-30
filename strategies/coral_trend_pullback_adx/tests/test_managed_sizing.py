"""Exercise the strategy sizing boundary without a running trading account."""
from types import SimpleNamespace
from unittest.mock import patch
import json
import pytest

from strategies.coral_trend_pullback_adx.strategy import CoralTrendPullbackAdx

MODULE = 'strategies.coral_trend_pullback_adx.strategy'


def strategy_double():
    return SimpleNamespace(
        config=SimpleNamespace(initial_capital=1000., leverage=1., order_fraction=.3,
            max_total_exposure_fraction=.3, max_equivalent_leverage=1., instrument_id='TEST'),
        portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2., min_quantity=.01, min_notional=1.,
            make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def run_sizing(strategy, *, equity=1000., gross=0., reserved=0.):
    snapshot=SimpleNamespace(current_equity=equity, current_gross_exposure=gross,
        reserved_open_order_exposure=reserved)
    with patch(MODULE+'.account_exposure_snapshot', return_value=snapshot) as reader:
        quantity=CoralTrendPullbackAdx._qty(strategy, 100.)
        reader.assert_called_once_with(strategy.portfolio, strategy.cache, ['TEST'], fallback_price=100.)
    return quantity


def event(capsys):
    line=capsys.readouterr().out.strip()
    assert line.startswith('EDGE_EVENT ')
    return json.loads(line.removeprefix('EDGE_EVENT '))


@pytest.mark.parametrize('gross,reserved',[(1000.,0.),(0.,1000.)])
def test_existing_exposure_blocks_second_target(gross,reserved,capsys):
    assert run_sizing(strategy_double(),gross=gross,reserved=reserved) is None
    result=event(capsys)
    assert result['error']['code']=='order_sizing_exposure_limit_exceeded'
    assert result['error']['effect']=='known_no_effect'
    assert result['error']['retry_safe'] is False
    assert result['error']['recovery']=='correct_input'


def test_current_equity_loss_scales_budget_and_retains_cap(capsys):
    assert run_sizing(strategy_double(),equity=900.) == pytest.approx(1.35)
    assert event(capsys)['event']=='order_sizing.approved'
    assert run_sizing(strategy_double(),equity=900.,gross=900.) is None
    assert event(capsys)['error']['code']=='order_sizing_exposure_limit_exceeded'


def test_contract_multiplier_and_leverage(capsys):
    strategy=strategy_double()
    assert run_sizing(strategy)==1.5
    assert event(capsys)['event']=='order_sizing.approved'
    strategy.config.leverage=2.
    assert run_sizing(strategy)==3.
    assert event(capsys)['context']['target_notional']==600.


def test_minimum_and_precision_errors_remain_distinct(capsys):
    strategy=strategy_double(); strategy.instrument.min_quantity=2.
    assert run_sizing(strategy) is None
    assert event(capsys)['error']['code']=='order_size_below_minimum'
    def invalid(raw,round_down):
        raise ValueError('private instrument detail')
    strategy.instrument.make_qty=invalid
    assert run_sizing(strategy) is None
    result=event(capsys)
    assert result['error']['code']=='order_quantity_invalid'
    assert 'private instrument detail' not in json.dumps(result)


def test_unrelated_failure_is_not_relabelled():
    strategy=strategy_double()
    with patch(MODULE+'.account_exposure_snapshot',side_effect=RuntimeError('unexpected')):
        with pytest.raises(RuntimeError,match='unexpected'):
            CoralTrendPullbackAdx._qty(strategy,100.)
