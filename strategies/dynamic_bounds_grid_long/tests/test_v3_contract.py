"""Strategy Refactor V3 contract tests for dynamic_bounds_grid_long."""
from __future__ import annotations

import ast
import json
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_bounds_grid_long import strategy as module
from strategies.dynamic_bounds_grid_long.strategy import (
    DynamicBoundsGridLong,
    DynamicBoundsGridLongConfig,
)

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text())


class Q(float):
    def as_double(self) -> float:
        return float(self)


def _make_qty(raw, round_down=True):
    return Q(int(raw * 100) / 100)


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0, make_qty=_make_qty)


def _last_event(capsys):
    line = capsys.readouterr().out.strip().splitlines()[-1]
    return json.loads(line.removeprefix("EDGE_EVENT "))


def _sizer(**overrides):
    return SimpleNamespace(config=SimpleNamespace(**dict(PRESET, **overrides)),
                           portfolio=object(), cache=object(), instrument=_instrument())


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicBoundsGridLong._qty(strategy, price)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=price)
    return result


@pytest.mark.parametrize("leverage", [1.0, 2.0, 5.0])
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


def _bar(close, low=None):
    return SimpleNamespace(bar_type="bar", close=_scalar(close), low=_scalar(low or close))


def _runtime(*, net=0.0, avg=100.0, **overrides):
    # Window 100..140: bounds 140*1.15=161 / 100*0.85=85, grid_qty 8 -> width 10.857.
    cfg = dict(PRESET, instrument_id="id", bar_type="bar", bound_lookback=5, **overrides)
    submitted = []
    fake = SimpleNamespace(
        config=SimpleNamespace(**cfg), instrument=_instrument(), id="s", signal_bar_type="bar",
        _closes=deque([100.0, 110.0, 120.0, 130.0, 140.0], maxlen=5),
        _order_open=[False] * int(cfg["grid_qty"]), _exit_pending=False, submitted=submitted,
        portfolio=SimpleNamespace(is_net_long=lambda _: net > 0, net_position=lambda _: net),
        cache=SimpleNamespace(positions_open=lambda **_: [SimpleNamespace(avg_px_open=avg)] if net else [],
                              orders_open=lambda **_: [], orders_inflight=lambda **_: []),
        cancel_all_orders=Mock(), close_all_positions=Mock(),
        submit_order=submitted.append, order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    for name in ("_bounds", "_buy_leg", "_close_one_leg", "_net_position", "_stop_hit",
                 "_latch_exit", "_qty", "_has_pending"):
        setattr(fake, name, MethodType(getattr(DynamicBoundsGridLong, name), fake))
    return fake


def _engine_snapshot(fake, equity):
    """Engine semantics: earlier same-bar opening orders are reserved exactly once."""
    def reader(portfolio, cache, ids, fallback_price):
        reserved = sum(float(o["quantity"]) * fallback_price * 2.0 for o in fake.submitted
                       if o["order_side"] == OrderSide.BUY)
        return SimpleNamespace(current_equity=equity, current_gross_exposure=0.0,
                               reserved_open_order_exposure=reserved)
    return reader


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    fake = _runtime()
    # Explicit hard cap isolates the boundary from the recommended preset.
    fake.config.max_equivalent_leverage = fake.config.order_fraction * 7.1
    with patch.object(module, "account_exposure_snapshot",
                      side_effect=_engine_snapshot(fake, PRESET["initial_capital"] + 1.0)):
        # The lowest line sits below the window low (which includes the close), so one
        # bar can open at most grid_qty - 2 = 6 legs, each seeing earlier legs reserved.
        DynamicBoundsGridLong.on_bar(fake, _bar(50.0))
        assert len(fake.submitted) == 6
        assert fake._order_open == [False, True, True, True, True, True, True, False]
        seventh = fake._qty(50.0)  # max_legs_per_cycle x order_fraction still fits
        assert seventh is not None
        fake.submitted.append({"order_side": OrderSide.BUY, "quantity": seventh})
        assert fake._qty(50.0) is None  # an eighth leg does not fit the envelope
    assert _last_event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_max_legs_per_cycle_bounds_same_bar_entries():
    fake = _runtime(max_legs_per_cycle=4)
    with patch.object(module, "account_exposure_snapshot",
                      side_effect=_engine_snapshot(fake, PRESET["initial_capital"])):
        DynamicBoundsGridLong.on_bar(fake, _bar(50.0))
    assert len(fake.submitted) == 4 and sum(fake._order_open) == 4


def test_rejected_leg_stops_the_ladder_and_leaves_no_ghost_slot():
    fake = _runtime()
    # Explicit hard cap isolates the boundary from the recommended preset.
    fake.config.max_equivalent_leverage = fake.config.order_fraction * 3.5
    with patch.object(module, "account_exposure_snapshot",
                      side_effect=_engine_snapshot(fake, PRESET["initial_capital"] * 0.5)):
        DynamicBoundsGridLong.on_bar(fake, _bar(50.0))
    assert len(fake.submitted) == 3
    assert sum(fake._order_open) == 3


def test_leg_exit_sells_actual_position_share_reduce_only():
    fake = _runtime(net=3.0, avg=90.0)
    fake._order_open = [True, True, True, False, False, False, False, False]
    fake._qty = Mock(return_value=None)
    # Close 125 is above lines 1..3 (95.86, 106.71, 117.57): three leg exits.
    DynamicBoundsGridLong.on_bar(fake, _bar(125.0))
    sells = [o for o in fake.submitted if o["order_side"] == OrderSide.SELL]
    assert [float(o["quantity"]) for o in sells] == [1.0, 1.0, 1.0]
    assert all(o["reduce_only"] for o in sells)
    assert not any(fake._order_open[:3])


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stop = 100.0 * (100.0 - PRESET["stop_loss_pct"]) / 100.0
    fake = _runtime(net=2.0, avg=100.0)
    fake._order_open[0] = True
    fake._qty = Mock()
    DynamicBoundsGridLong.on_bar(fake, _bar(stop + 1.0, low=stop))
    fake.close_all_positions.assert_called_once_with("id", reduce_only=True)
    assert fake._exit_pending and not any(fake._order_open)
    fake._qty.assert_not_called()
    assert not fake._stop_hit(stop + 0.01)
    # Flat but an order is still pending: latch holds, no entry.
    fake.portfolio = SimpleNamespace(is_net_long=lambda _: False, net_position=lambda _: 0.0)
    fake.cache.orders_inflight = lambda **_: [1]
    DynamicBoundsGridLong.on_bar(fake, _bar(50.0))
    assert fake._exit_pending
    fake._qty.assert_not_called()


def test_invalid_configs_are_rejected():
    base = dict(PRESET, instrument_id=InstrumentId.from_str(PRESET["instrument_id"]),
                bar_type=BarType.from_str(PRESET["bar_type"]))
    for bad in ({"order_fraction": 0.15}, {"max_total_exposure_fraction": 1.5},
                {"stop_loss_pct": 0.05}, {"grid_qty": 2}):
        with pytest.raises(ValueError):
            DynamicBoundsGridLong(DynamicBoundsGridLongConfig(**dict(base, **bad)))
    DynamicBoundsGridLong(DynamicBoundsGridLongConfig(**base))
    assert PRESET["order_fraction"] * PRESET["max_legs_per_cycle"] <= PRESET["max_total_exposure_fraction"] <= 1
