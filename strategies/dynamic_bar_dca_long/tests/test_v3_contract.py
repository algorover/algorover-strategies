"""Strategy Refactor V3 contract tests for dynamic_bar_dca_long."""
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

from strategies.dynamic_bar_dca_long import strategy as module
from strategies.dynamic_bar_dca_long.strategy import DynamicBarDcaLong, DynamicBarDcaLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text())


def _make_qty(raw, round_down=True):
    return int(raw * 100) / 100


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0, make_qty=_make_qty)


def _last_event(capsys):
    line = capsys.readouterr().out.strip().splitlines()[-1]
    return json.loads(line.removeprefix("EDGE_EVENT "))


def _sizer(**overrides):
    return SimpleNamespace(config=SimpleNamespace(**dict(PRESET, **overrides)),
                           portfolio=object(), cache=object(), instrument=_instrument())


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicBarDcaLong._qty(strategy, price, **kwargs)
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
    share = cfg.dca_allocation_pct / 100.0
    assert float(_size(strategy, size_multiplier=share)) == pytest.approx(expected * share, abs=0.01)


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


def _runtime(*, net=0.0, avg=100.0, prev=100.0, remaining=1.0):
    submitted = []
    fake = SimpleNamespace(
        config=SimpleNamespace(**dict(PRESET, instrument_id="id", bar_type="bar")),
        instrument=_instrument(), id="s", signal_bar_type="bar", _prev_close=prev,
        _remaining_budget=remaining, _exit_pending=False, submitted=submitted,
        portfolio=SimpleNamespace(is_net_long=lambda _: net > 0),
        cache=SimpleNamespace(positions_open=lambda **_: [SimpleNamespace(avg_px_open=avg)] if net else [],
                              orders_open=lambda **_: [], orders_inflight=lambda **_: []),
        cancel_all_orders=Mock(), close_all_positions=Mock(),
        submit_order=submitted.append, order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    for name in ("_stop_hit", "_latch_exit", "_qty", "_has_pending"):
        setattr(fake, name, MethodType(getattr(DynamicBarDcaLong, name), fake))
    return fake


def _snapshot(equity=None):
    return SimpleNamespace(current_equity=equity or PRESET["initial_capital"],
                           current_gross_exposure=0.0, reserved_open_order_exposure=0.0)


def test_leg_uses_adjusted_share_of_budget_and_spends_ledger():
    fake = _runtime()
    with patch.object(module, "account_exposure_snapshot", return_value=_snapshot()):
        DynamicBarDcaLong.on_bar(fake, _bar(99.0))  # -1% bar -> 4% of budget
    share = (PRESET["dca_allocation_pct"] - 1.0) / 100.0
    expected = PRESET["initial_capital"] * PRESET["order_fraction"] * share / (99.0 * 2.0)
    assert float(fake.submitted[0]["quantity"]) == pytest.approx(expected, abs=0.01)
    assert fake.submitted[0]["order_side"] == OrderSide.BUY
    assert fake._remaining_budget == pytest.approx(1.0 - share)


def test_last_budget_leg_succeeds_and_next_leg_is_not_sent():
    fake = _runtime(remaining=0.02)
    with patch.object(module, "account_exposure_snapshot", return_value=_snapshot()):
        DynamicBarDcaLong.on_bar(fake, _bar(99.0))  # wants 4%, only 2% of budget left
        assert len(fake.submitted) == 1
        assert fake._remaining_budget == 0.0
        DynamicBarDcaLong.on_bar(fake, _bar(95.0))
    assert len(fake.submitted) == 1


def test_rejected_leg_keeps_budget():
    fake = _runtime()
    with patch.object(module, "account_exposure_snapshot", return_value=_snapshot(equity=10.0)):
        DynamicBarDcaLong.on_bar(fake, _bar(99.0))
    assert fake.submitted == [] and fake._remaining_budget == 1.0


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stop = 100.0 * (100.0 - PRESET["stop_loss_pct"]) / 100.0
    fake = _runtime(net=5.0, avg=100.0)
    fake._qty = Mock()
    DynamicBarDcaLong.on_bar(fake, _bar(stop + 1.0, low=stop))
    fake.close_all_positions.assert_called_once_with("id", reduce_only=True)
    fake.cancel_all_orders.assert_called_with("id")
    assert fake._exit_pending
    fake._qty.assert_not_called()
    assert not fake._stop_hit(stop + 0.01)
    fake.portfolio = SimpleNamespace(is_net_long=lambda _: False)
    fake.cache.orders_inflight = lambda **_: [1]
    DynamicBarDcaLong.on_bar(fake, _bar(stop))
    assert fake._exit_pending
    fake._qty.assert_not_called()
    fake.cache.orders_inflight = lambda **_: []
    fake._qty = Mock(return_value=None)
    DynamicBarDcaLong.on_bar(fake, _bar(stop))
    assert not fake._exit_pending


def test_invalid_configs_are_rejected():
    base = dict(PRESET, instrument_id=InstrumentId.from_str(PRESET["instrument_id"]),
                bar_type=BarType.from_str(PRESET["bar_type"]))
    for bad in ({"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5},
                {"stop_loss_pct": 0.05}, {"dca_allocation_pct": 150.0}):
        with pytest.raises(ValueError):
            DynamicBarDcaLong(DynamicBarDcaLongConfig(**dict(base, **bad)))
    DynamicBarDcaLong(DynamicBarDcaLongConfig(**base))
