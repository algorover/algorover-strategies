"""Strategy Refactor V3 contract tests (managed sizing, exposure gate, exits)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_macd_dynamic_tp_sl import strategy as strategy_module
from strategies.ema_rsi_macd_dynamic_tp_sl.strategy import EmaRsiMacdDynamicTpSlStrategy, EmaRsiMacdDynamicTpSlStrategyConfig


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.ema_rsi_macd_dynamic_tp_sl.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-rsi-macd-dynamic-tp-sl"
SIZING = "_qty"
FLIP = True
LEGACY_PRODUCT = 0.0007513
INVALID = [{"order_fraction": 0.0001}, {"max_total_exposure_fraction": 1.2}]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaRsiMacdDynamicTpSlStrategyConfig(**cfg)


INSTRUMENT = _config().instrument_id
BAR = _config().bar_type


# --- managed sizing -----------------------------------------------------------------


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(EmaRsiMacdDynamicTpSlStrategy, SIZING)(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    capital = 100.0 / fraction  # target notional 100 x leverage at price 100 and multiplier 2
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(capital * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", INVALID)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaRsiMacdDynamicTpSlStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaRsiMacdDynamicTpSlStrategy(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.leverage * cfg.order_fraction == pytest.approx(LEGACY_PRODUCT)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.max_equivalent_leverage >= cfg.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name or "loss" in name:
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])
    if FLIP:
        assert profile["shorting_required"] is True
        assert manifest["taxonomy"]["directionality"] == "long_short"


# --- behaviour on bars ------------------------------------------------------------------


def _bar(high=100.01, low=99.99, close=100.0, open_=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close if open_ is None else open_),
                           high=value(high), low=value(low), close=value(close),
                           volume=value(1.0), ts_event=1)


def _base_stub(helpers, *, long=False, short=False, pending=False, avg_px_open=100.0,
               open_positions=None, config=None):
    """Real strategy state with portfolio/cache/order calls recorded."""
    calls = []
    cfg = config or _config()
    real = EmaRsiMacdDynamicTpSlStrategy(cfg)
    positions = [SimpleNamespace(avg_px_open=avg_px_open,
                                 quantity=SimpleNamespace(as_double=lambda: 1.0))] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(**vars(real))
    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=cfg,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"],
                                  is_flat=lambda i: not (state["long"] or state["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *args, **kwargs: calls.append(("enter", side)),
    )
    for name in helpers:
        setattr(stub, name, MethodType(getattr(EmaRsiMacdDynamicTpSlStrategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


HELPERS = ("_has_protective_stop", "_latch_exit", "_has_position", "_position_is_opposite",
           "_submit_entry")
CLS = EmaRsiMacdDynamicTpSlStrategy


def _stub(monkeypatch, *, signal=None, stop_order=True, orders_pending=False, **kwargs):
    stub, calls, state = _base_stub(HELPERS, **kwargs)
    working = [SimpleNamespace(order_type=strategy_module.OrderType.STOP_MARKET)] if stop_order else []
    state["orders"] = working
    stub.cache.orders_open = lambda **kw: state["orders"]
    stub.cache.orders_inflight = lambda **kw: []
    stub._has_pending_orders = lambda: orders_pending or bool(state["orders"])
    stub._update_indicators = lambda bar: 100.0
    stub._ready = lambda: True
    stub.instrument = SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                      make_price=lambda p: round(p, 2))
    stub._qty = lambda price: 1.0
    stub.order_factory = SimpleNamespace(bracket=lambda **kw: kw)
    stub.submit_order_list = lambda order_list: calls.append(("bracket", order_list))
    side = {"long": OrderSide.BUY, "short": OrderSide.SELL}.get(signal)
    monkeypatch.setattr(strategy_module, "signal_direction", lambda *a: side)
    return stub, calls, state


def test_entry_submits_sized_bracket_from_signal_close(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, signal="long", stop_order=False)
    CLS.on_bar(stub, _bar(close=100.0))
    assert len(calls) == 1 and calls[0][0] == "bracket"
    order = calls[0][1]
    assert order["order_side"] == OrderSide.BUY and order["quantity"] == 1.0
    assert order["sl_trigger_price"] == pytest.approx(99.85)
    assert order["tp_price"] == pytest.approx(100.15)


def test_rejected_sizing_submits_nothing(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, signal="long", stop_order=False)
    stub._qty = lambda price: None
    CLS.on_bar(stub, _bar())
    assert calls == []


def test_protected_position_holds(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, long=True, signal="long")
    CLS.on_bar(stub, _bar())
    assert calls == []


def test_restarted_position_without_protective_stop_is_closed_and_latched(monkeypatch):
    stub, calls, state = _stub(monkeypatch, long=True, stop_order=False, signal="long")
    CLS.on_bar(stub, _bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    state["long"] = False
    CLS.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1][0] == "bracket"


def test_latch_holds_while_orders_pending(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, signal="long", stop_order=False, orders_pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _bar())
    assert stub._exit_pending is True and calls == [("cancel",)]


def test_opposite_signal_cancels_and_closes_without_opening(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, short=True, signal="long")
    CLS.on_bar(stub, _bar())
    assert calls == [("cancel",), ("close", True)]


def test_no_entry_while_orders_pending(monkeypatch):
    stub, calls, _ = _stub(monkeypatch, signal="short", stop_order=False, orders_pending=True)
    CLS.on_bar(stub, _bar())
    assert calls == []
