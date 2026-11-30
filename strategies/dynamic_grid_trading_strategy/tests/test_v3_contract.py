"""Strategy Refactor V3 contract tests for dynamic_grid_trading_strategy."""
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

from strategies.dynamic_grid_trading_strategy import strategy as module
from strategies.dynamic_grid_trading_strategy.strategy import (
    DynamicGridTradingStrategy,
    DynamicGridTradingStrategyConfig,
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
        result = DynamicGridTradingStrategy._qty(strategy, price)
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


def _runtime(*, grid_count=3, order_fraction=0.01, envelope=0.0300001, net=0.0, avg=100.0,
             closes=(100.0, 100.0, 100.0)):
    cfg = dict(PRESET, instrument_id="id", bar_type="bar", moving_average_length=len(closes),
               grid_deviation=0.10, grid_count=grid_count, order_fraction=order_fraction,
               max_total_exposure_fraction=envelope, initial_capital=10000.0)
    submitted = []
    fake = SimpleNamespace(
        config=SimpleNamespace(**cfg), instrument=_instrument(), id="s", signal_bar_type="bar",
        _closes=deque(closes[:-1], maxlen=len(closes)), _active=[False] * grid_count,
        _leg_qty=[0.0] * grid_count, _exit_pending=False, submitted=submitted,
        portfolio=SimpleNamespace(is_net_long=lambda _: net > 0, net_position=lambda _: net),
        cache=SimpleNamespace(positions_open=lambda **_: [SimpleNamespace(avg_px_open=avg)] if net else [],
                              orders_open=lambda **_: [], orders_inflight=lambda **_: []),
        cancel_all_orders=Mock(), close_all_positions=Mock(),
        submit_order=submitted.append, order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    for name in ("_net_position", "_reset_ledger", "_stop_hit", "_latch_exit", "_has_pending", "_qty"):
        setattr(fake, name, MethodType(getattr(DynamicGridTradingStrategy, name), fake))
    return fake


def _snapshot_from_submitted(fake, equity):
    """Engine semantics: each earlier same-bar opening order is reserved exactly once."""
    def reader(portfolio, cache, ids, fallback_price):
        reserved = sum(float(o["quantity"]) * fallback_price * 2.0 for o in fake.submitted
                       if o["order_side"] == OrderSide.BUY)
        return SimpleNamespace(current_equity=equity, current_gross_exposure=0.0,
                               reserved_open_order_exposure=reserved)
    return reader


def test_same_bar_legs_last_allowed_succeeds_next_rejected(capsys):
    # SMA 80 gives grid lines 72/80/88; close 40 sits below all three: three same-bar entries.
    fake = _runtime(closes=(100.0, 100.0, 100.0))
    # Explicit hard cap isolates the boundary from the recommended preset.
    fake.config.max_equivalent_leverage = fake.config.order_fraction * 3.1
    fake._closes = deque([100.0, 100.0], maxlen=3)
    with patch.object(module, "account_exposure_snapshot", side_effect=_snapshot_from_submitted(fake, 10000.0)):
        DynamicGridTradingStrategy.on_bar(fake, SimpleNamespace(bar_type="bar", close=_scalar(40.0), low=_scalar(40.0)))
        assert [o["order_side"] for o in fake.submitted] == [OrderSide.BUY] * 3
        assert fake._active == [True, True, True]
        # 10000 x 0.01 / (40 x 2) = 1.25 per leg; the third leg saw two reserved legs.
        assert fake._leg_qty == [1.25, 1.25, 1.25]
        assert fake._qty(40.0) is None  # a fourth leg exceeds order_fraction x grid_count
    assert _last_event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_rejected_leg_releases_its_slot_and_blocks_later_entries():
    fake = _runtime()
    # Explicit hard cap isolates the boundary from the recommended preset.
    fake.config.max_equivalent_leverage = fake.config.order_fraction * 2.5
    fake._closes = deque([100.0, 100.0], maxlen=3)
    # Equity only fits two legs: 2 x 100 <= 6700 x 0.0300001 < 3 x 100.
    with patch.object(module, "account_exposure_snapshot", side_effect=_snapshot_from_submitted(fake, 6700.0)):
        DynamicGridTradingStrategy.on_bar(fake, SimpleNamespace(bar_type="bar", close=_scalar(40.0), low=_scalar(40.0)))
    assert len(fake.submitted) == 2
    assert fake._active == [True, True, False]
    assert fake._leg_qty[2] == 0.0


def test_leg_close_is_reduce_only_and_clamped_to_actual_position():
    fake = _runtime(net=0.5, avg=100.0)
    fake._closes = deque([100.0, 100.0], maxlen=3)
    fake._active = [True, False, False]
    fake._leg_qty = [1.25, 0.0, 0.0]
    fake._qty = Mock(return_value=None)
    DynamicGridTradingStrategy.on_bar(fake, SimpleNamespace(bar_type="bar", close=_scalar(105.0), low=_scalar(104.0)))
    sells = [o for o in fake.submitted if o["order_side"] == OrderSide.SELL]
    assert len(sells) == 1 and sells[0]["reduce_only"] is True
    assert float(sells[0]["quantity"]) == 0.5
    assert fake._active[0] is False and fake._leg_qty[0] == 0.0


def test_stop_loss_closes_reduce_only_clears_ledger_and_latches():
    fake = _runtime(net=1.0, avg=100.0)
    fake._active = [True, True, False]
    fake._leg_qty = [0.5, 0.5, 0.0]
    fake._qty = Mock()
    stop = 100.0 * (100.0 - PRESET["stop_loss_pct"]) / 100.0
    DynamicGridTradingStrategy.on_bar(fake, SimpleNamespace(bar_type="bar", close=_scalar(stop), low=_scalar(stop)))
    fake.close_all_positions.assert_called_once_with("id", reduce_only=True)
    fake.cancel_all_orders.assert_called_with("id")
    assert fake._exit_pending and fake._active == [False] * 3
    fake._qty.assert_not_called()
    assert fake.submitted == []
    # One cent above the stop does not trigger.
    other = _runtime(net=1.0, avg=100.0)
    assert not other._stop_hit(stop + 0.01)
    assert other._stop_hit(stop)


def test_latch_holds_entries_while_orders_pending():
    fake = _runtime()
    fake._exit_pending = True
    fake.cache.orders_open = lambda **_: [1]
    fake._qty = Mock()
    DynamicGridTradingStrategy.on_bar(fake, SimpleNamespace(bar_type="bar", close=_scalar(40.0), low=_scalar(40.0)))
    assert fake._exit_pending
    fake._qty.assert_not_called()


def test_invalid_configs_are_rejected():
    base = dict(PRESET, instrument_id=InstrumentId.from_str(PRESET["instrument_id"]),
                bar_type=BarType.from_str(PRESET["bar_type"]))
    for bad in ({"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.5},
                {"stop_loss_pct": 0.05}, {"grid_count": 16}):
        with pytest.raises(ValueError):
            DynamicGridTradingStrategy(DynamicGridTradingStrategyConfig(**dict(base, **bad)))
    DynamicGridTradingStrategy(DynamicGridTradingStrategyConfig(**base))
    assert PRESET["order_fraction"] * PRESET["grid_count"] <= PRESET["max_total_exposure_fraction"] <= 1
