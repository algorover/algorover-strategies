import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema300_pullback_limit_bracket_long import (
    Ema300PullbackLimitBracketLong,
    Ema300PullbackLimitBracketLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, *, index: int, low: float | None = None) -> Bar:
    ts = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    lo = low if low is not None else close - 50.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema300PullbackLimitBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        Ema300PullbackLimitBracketLong(config)

    def test_advance_warmup_path(self) -> None:
        config = Ema300PullbackLimitBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_length=3,
            slow_ema_length=5,
            warmup_days=30,
        )
        strategy = Ema300PullbackLimitBracketLong(config)
        for idx in range(5):
            state = strategy._advance(_bar(100.0 + idx, index=idx), trade=False)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertIn("long_filter", state)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import FunctionType as _FunctionType
from unittest.mock import Mock as _Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema300_pullback_limit_bracket_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.Ema300PullbackLimitBracketLong
V3_CONFIG = strategy_module.Ema300PullbackLimitBracketLongConfig
SIZING = V3_CLASS._qty
SLUG = "ema300-pullback-limit-bracket-long"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, open_=100.0, low=100.0, high=110.0, close=105.0, volume=1.0):
    return SimpleNamespace(
        bar_type="signal",
        open=SimpleNamespace(as_double=lambda: open_),
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
        volume=SimpleNamespace(as_double=lambda: volume),
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, positions=[], orders=list(open_orders))
    if long or short:
        state.positions.append(
            SimpleNamespace(quantity=1.0, is_long=long, is_short=short, avg_px_open=avg)
        )
    cfg = {**_preset()["strategy"], **config, "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value, multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    for name, value in (attrs or {}).items():
        setattr(stub, name, value)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long = state.short = False
    state.positions = []


from nautilus_trader.model.enums import TimeInForce


def _limit_harness(*, fast=100.0, long_filter=True, **kwargs):
    counter = {"n": 0}

    def limit(**kw):
        counter["n"] += 1
        return SimpleNamespace(kind="limit", client_order_id=f"L-{counter['n']}", is_closed=False, **kw)

    signal = {"fast_ema": fast, "slow_ema": 50.0, "long_filter": long_filter}
    attrs = {"_advance": lambda *args, **kw: dict(signal), "_exit_pending": False,
             "_entry_order": None, "_replace_price": None, "_vol_stop": 0.0,
             "_take_profit_price": 0.0,
             "_fast_ema": SimpleNamespace(initialized=True, value=fast)}
    stub, calls, state = _harness(attrs=attrs, **kwargs)
    stub.order_factory = SimpleNamespace(limit=limit)
    return stub, calls, state, signal


def test_v3_limit_entry_sized_once_at_limit_price_and_not_re_reserved():
    stub, calls, state, _ = _limit_harness(fast=100.0)
    stub.on_bar(_v3_bar(close=110.0))
    sizer = getattr(stub, SIZING.__name__)
    sizer.assert_called_once_with(100.0)  # sized at the limit price, not the close
    order = _submitted(calls)[0]
    assert order.kind == "limit" and order.price == 100.0
    assert order.time_in_force == TimeInForce.GTC and order.order_side == OrderSide.BUY
    state.orders = [order]
    stub.on_bar(_v3_bar(close=111.0))  # same limit: keep it, never size on top of it
    sizer.assert_called_once()
    assert len(_submitted(calls)) == 1 and not [c for c in calls if c[0] == "cancel_order"]


def test_v3_repricing_cancels_first_and_sizes_after_cancel_confirmed():
    stub, calls, state, signal = _limit_harness(fast=100.0)
    stub.on_bar(_v3_bar(close=110.0))
    first = _submitted(calls)[0]
    state.orders = [first]
    signal["fast_ema"] = 101.0
    stub.on_bar(_v3_bar(close=112.0))
    sizer = getattr(stub, SIZING.__name__)
    assert calls[-1] == ("cancel_order", first)
    sizer.assert_called_once_with(100.0)  # replacement not sized while the old one is reserved
    assert len(_submitted(calls)) == 1
    first.is_closed = True
    state.orders = []
    stub.on_order_canceled(SimpleNamespace(client_order_id=first.client_order_id))
    assert sizer.call_count == 2 and sizer.call_args.args == (101.0,)
    replacement = _submitted(calls)[-1]
    assert replacement.price == 101.0 and replacement.client_order_id != first.client_order_id


def test_v3_cancel_without_replacement_or_while_long_does_not_open():
    stub, calls, state, signal = _limit_harness(fast=100.0)
    stub.on_bar(_v3_bar(close=110.0))
    first = _submitted(calls)[0]
    state.orders = [first]
    signal["long_filter"] = False
    stub.on_bar(_v3_bar(close=40.0))
    assert calls[-1] == ("cancel_order", first)
    first.is_closed = True
    state.orders = []
    stub.on_order_canceled(SimpleNamespace(client_order_id=first.client_order_id))
    assert len(_submitted(calls)) == 1
    stub2, calls2, state2, signal2 = _limit_harness(fast=100.0)
    stub2.on_bar(_v3_bar(close=110.0))
    order = _submitted(calls2)[0]
    state2.orders = [order]
    signal2["fast_ema"] = 102.0
    stub2.on_bar(_v3_bar(close=110.0))
    state2.long, state2.orders = True, []
    order.is_closed = True
    stub2.on_order_canceled(SimpleNamespace(client_order_id=order.client_order_id))
    assert len(_submitted(calls2)) == 1


def test_v3_long_cancels_remaining_entry_and_bracket_stop_latches():
    stub, calls, state, _ = _limit_harness(fast=100.0)
    stub.on_bar(_v3_bar(close=110.0))
    order = _submitted(calls)[0]
    state.long = True
    state.positions = [SimpleNamespace(quantity=1.0, is_long=True, is_short=False, avg_px_open=100.0)]
    stub.on_bar(_v3_bar(low=96.0, high=104.0, close=101.0))
    assert ("cancel_order", order) in calls and stub._exit_pending is False
    assert stub._vol_stop == pytest.approx(95.0)
    calls.clear()
    stub.on_bar(_v3_bar(low=95.0, high=101.0, close=96.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    calls.clear()
    stub.on_bar(_v3_bar(close=120.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    calls.clear()
    stub.on_bar(_v3_bar(close=120.0))
    assert stub._exit_pending is False and _submitted(calls) == []
    assert getattr(stub, SIZING.__name__).call_count == 1


def test_v3_rejected_sizing_submits_nothing_and_shutdown_cancels():
    stub, calls, _, _ = _limit_harness(fast=100.0)
    setattr(stub, SIZING.__name__, _Mock(return_value=None))
    stub.on_bar(_v3_bar(close=110.0))
    assert _submitted(calls) == [] and stub._entry_order is None
    stub.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()


def test_v3_restart_without_indicator_state_anchors_bracket_on_actual_fill():
    stub, calls, _ = _harness(long=True, avg=100.0, attrs={
        "_advance": lambda *args, **kw: None, "_exit_pending": False, "_entry_order": None,
        "_replace_price": None, "_vol_stop": 0.0, "_take_profit_price": 0.0})
    stub.on_bar(_v3_bar(low=96.0, high=104.0))
    assert calls == [] and stub._vol_stop == pytest.approx(95.0)
    stub.on_bar(_v3_bar(low=95.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_fill_backstop_latches_even_when_ema_bracket_trails_below():
    stub, calls, state, _ = _limit_harness(fast=80.0)
    state.long = True
    state.positions = [SimpleNamespace(quantity=1.0, is_long=True, is_short=False, avg_px_open=100.0)]
    pct = stub.config.fill_stop_loss_pct
    stub.on_bar(_v3_bar(low=100.0 - pct + 0.01, high=87.0, close=86.0))
    assert ("close", "TEST", True) not in calls and stub._exit_pending is False
    calls.clear()
    stub.on_bar(_v3_bar(low=100.0 - pct, high=87.0, close=86.0))  # EMA stop 76 / TP 88 not hit
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(fill_stop_loss_pct=0.05))
