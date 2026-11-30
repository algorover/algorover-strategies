"""Strategy Refactor V3 contract tests for dynamic_momentum_strategy."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_momentum_strategy import strategy as module
from strategies.dynamic_momentum_strategy.strategy import (
    DynamicMomentumStrategy,
    DynamicMomentumStrategyConfig,
    SignalDirection,
)

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text())


def _last_event(capsys):
    line = capsys.readouterr().out.strip().splitlines()[-1]
    return json.loads(line.removeprefix("EDGE_EVENT "))


def _sizer(**overrides):
    cfg = dict(PRESET, **overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.001, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 1000) / 1000),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicMomentumStrategy._qty(strategy, price)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=price)
    return result


@pytest.mark.parametrize("leverage", [1.0, 5.0, 10.0])
def test_approval_is_linear_in_leverage_with_multiplier(leverage, capsys):
    strategy = _sizer(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(_size(strategy)) == pytest.approx(expected, abs=0.01)
    event = _last_event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_exposure_beyond_current_equity_cap(kind, capsys):
    strategy = _sizer()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    error = _last_event(capsys)["error"]
    assert error["code"] == "order_sizing_exposure_limit_exceeded"
    assert error["effect"] == "known_no_effect"
    assert error["retry_safe"] is False
    assert error["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _scalar(value):
    return SimpleNamespace(as_double=lambda: value)


def _runtime(*, long=False, short=False, avg=100.0, pending=False, direction=None, positions=None):
    open_positions = positions if positions is not None else (
        [SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
    fake = SimpleNamespace(
        config=SimpleNamespace(**dict(PRESET, instrument_id="id", bar_type="bar")),
        instrument=object(), id="s", _exit_pending=False, _deferred_entry=None,
        tracker=SimpleNamespace(update=lambda close: direction),
        portfolio=SimpleNamespace(is_net_long=lambda _: long, is_net_short=lambda _: short),
        cache=SimpleNamespace(positions_open=lambda **_: open_positions,
                              orders_open=lambda **_: [1] if pending else [],
                              orders_inflight=lambda **_: []),
        cancel_all_orders=Mock(), close_all_positions=Mock(), submit_order=Mock(),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    for name in ("_enter_or_reverse", "_latch_exit", "_stop_hit", "_is_flat",
                 "_has_pending_orders", "_submit_entry"):
        setattr(fake, name, MethodType(getattr(DynamicMomentumStrategy, name), fake))
    fake._qty = Mock(return_value=1.5)
    return fake


def _bar(close, high=None, low=None):
    return SimpleNamespace(bar_type="bar", close=_scalar(close),
                           high=_scalar(high or close), low=_scalar(low or close))


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    fake = _runtime(long=True, avg=100.0, direction=SignalDirection.LONG)
    stop = 100.0 * (100.0 - PRESET["stop_loss_pct"]) / 100.0
    DynamicMomentumStrategy.on_bar(fake, _bar(stop + 1, low=stop))
    fake.close_all_positions.assert_called_once_with("id", reduce_only=True)
    fake.cancel_all_orders.assert_called_with("id")
    assert fake._exit_pending
    fake.submit_order.assert_not_called()
    # Still pending an order: keep latched, no entry even on a fresh cross.
    fake.portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
    fake.cache.positions_open = lambda **_: []
    fake.cache.orders_open = lambda **_: [1]
    DynamicMomentumStrategy.on_bar(fake, _bar(stop))
    assert fake._exit_pending
    fake.submit_order.assert_not_called()
    fake.cache.orders_open = lambda **_: []
    DynamicMomentumStrategy.on_bar(fake, _bar(stop))
    assert not fake._exit_pending


def test_stop_boundary_is_exact_and_short_side_uses_high():
    fake = _runtime(short=True, avg=100.0)
    pct = PRESET["stop_loss_pct"]
    assert fake._stop_hit(100.0 * (100.0 + pct) / 100.0, 90.0, is_long=False)
    assert not fake._stop_hit(100.0 * (100.0 + pct) / 100.0 - 0.01, 90.0, is_long=False)


def test_reversal_closes_first_and_opens_only_when_flat():
    fake = _runtime(short=True, avg=100.0, direction=SignalDirection.LONG)
    DynamicMomentumStrategy.on_bar(fake, _bar(99.0))
    fake.close_all_positions.assert_called_once_with("id", reduce_only=True)
    fake.submit_order.assert_not_called()
    assert fake._deferred_entry == (SignalDirection.LONG, 99.0)
    # Position closed event while still short (e.g. another position) does not open.
    event = SimpleNamespace(instrument_id="id")
    DynamicMomentumStrategy.on_position_closed(fake, event)
    fake.submit_order.assert_not_called()
    fake._deferred_entry = (SignalDirection.LONG, 99.0)
    fake.cache.positions_open = lambda **_: []
    DynamicMomentumStrategy.on_position_closed(fake, event)
    fake._qty.assert_called_once_with(99.0)
    assert fake.submit_order.call_args.args[0]["order_side"] == OrderSide.BUY


def test_invalid_configs_are_rejected():
    base = dict(PRESET, instrument_id=InstrumentId.from_str(PRESET["instrument_id"]),
                bar_type=BarType.from_str(PRESET["bar_type"]))
    for bad in ({"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.05},
                {"stop_loss_pct": 0.05}, {"fast_period": 30}):
        with pytest.raises(ValueError):
            DynamicMomentumStrategy(DynamicMomentumStrategyConfig(**dict(base, **bad)))
    DynamicMomentumStrategy(DynamicMomentumStrategyConfig(**base))
