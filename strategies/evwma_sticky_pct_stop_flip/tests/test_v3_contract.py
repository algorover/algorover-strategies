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

from strategies.evwma_sticky_pct_stop_flip import strategy as strategy_module
from strategies.evwma_sticky_pct_stop_flip.strategy import EvwmaStickyPctStopFlip, EvwmaStickyPctStopFlipConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "evwma-sticky-pct-stop-flip"
SIZING = "_qty"
FLIP = True
LEGACY_PRODUCT = 0.3
INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 0.0005}, {"stop_loss_pct": 1.0}]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EvwmaStickyPctStopFlipConfig(**cfg)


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
        result = getattr(EvwmaStickyPctStopFlip, SIZING)(stub, price)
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
    assert float(two) == pytest.approx(capital * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) >= float(one)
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
        EvwmaStickyPctStopFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EvwmaStickyPctStopFlip(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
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
        if ("stop" in name or "loss" in name) and definition["value_type"] in ("number", "integer"):
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])
    if FLIP:
        assert profile["shorting_required"] is True
        assert manifest["taxonomy"]["directionality"] == "long_short"


# --- behaviour on bars ------------------------------------------------------------------


def _bar(high=100.01, low=99.99, close=100.0, open_=None, ts=1):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close if open_ is None else open_),
                           high=value(high), low=value(low), close=value(close),
                           volume=value(1.0), ts_event=ts)


def _base_stub(helpers, *, long=False, short=False, pending=False, avg_px_open=100.0,
               open_positions=None, config=None):
    """Real strategy state with portfolio/cache/order calls recorded."""
    calls = []
    cfg = config or _config()
    real = EvwmaStickyPctStopFlip(cfg)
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
        setattr(stub, name, MethodType(getattr(EvwmaStickyPctStopFlip, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


CLS = EvwmaStickyPctStopFlip


def _helpers():
    return ("_latch_exit", "_is_flat", "on_position_closed") + globals().get("EXTRA_HELPERS", ("_stop_hit",))


def _stub(*, signal=None, **kwargs):
    stub, calls, state = _base_stub(_helpers(), **kwargs)
    _set_signal(stub, signal)
    return stub, calls, state


def _closed(stub):
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def _pct():
    return _preset()["strategy"]["stop_loss_pct"]


def test_stop_from_actual_average_fill_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(high=100.0, low=100.0 - _pct(), close=100.0 - _pct() + 0.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_stop_boundary_just_inside_holds():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(high=100.0, low=100.0 - _pct() + 0.01, close=100.0))
    assert not [c for c in calls if c[0] in ("close", "cancel")]


def test_short_stop_from_actual_average_fill():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(high=100.0 + _pct(), low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restarted_position_is_protected_from_average_fill_without_local_state():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    assert not stub._exit_pending
    CLS.on_bar(stub, _bar(high=200.0, low=200.0 * (1 - _pct() / 100.0) - 0.5, close=190.0))
    assert calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    CLS.on_bar(stub, _bar())
    assert ("close", True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal="long")
    stub._exit_pending = True
    CLS.on_bar(stub, _bar())
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    _set_signal(stub, "long")
    CLS.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


def test_long_entry_from_flat():
    stub, calls, _ = _stub(signal="long")
    CLS.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.BUY)]


def test_short_entry_from_flat():
    stub, calls, _ = _stub(signal="short")
    CLS.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.SELL)]


def test_no_entry_while_opening_order_pending():
    stub, calls, _ = _stub(pending=True, signal="long")
    CLS.on_bar(stub, _bar())
    assert not _entries(calls)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, signal="long")
    CLS.on_bar(stub, _bar())
    assert calls == [("close", True)]
    state["positions"], state["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY) and len(_entries(calls)) == 1


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(short=True, signal="long")
    CLS.on_bar(stub, _bar())
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, state2 = _stub(short=True, signal="long")
    CLS.on_bar(stub2, _bar())
    state2["positions"], state2["pending"] = [], True
    _closed(stub2)
    assert not _entries(calls2)


def test_deferred_flip_expires_at_next_bar():
    stub, calls, state = _stub(short=True, signal="long")
    CLS.on_bar(stub, _bar())
    _set_signal(stub, None)
    CLS.on_bar(stub, _bar())
    state["positions"], state["short"] = [], False
    _closed(stub)
    assert not _entries(calls)


def _set_signal(stub, signal):
    result = None if signal is None else {
        "long": signal == "long", "short": signal == "short",
        "long_flip": False, "short_flip": False, "atr": None,
    }
    stub._advance = lambda *a, **k: result


def _pct():
    return _preset()["strategy"]["stop_loss_pct"] * 100.0


def test_atr_stop_level_used_when_recorded_and_pct_fallback_after_restart():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, config=_config(use_atr_stop=True))
    stub._long_stop = 99.0
    CLS.on_bar(stub, _bar(high=100.0, low=99.0, close=99.5))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, config=_config(use_atr_stop=True))
    assert stub._long_stop is None
    CLS.on_bar(stub, _bar(high=100.0, low=100.0 - _pct(), close=95.0))
    assert calls == [("cancel",), ("close", True)]


def test_stale_opposite_stop_level_cleared():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0, config=_config(use_atr_stop=True))
    stub._long_stop = 1000.0
    CLS.on_bar(stub, _bar())
    assert stub._long_stop is None and calls == []


def test_disabled_side_stance_closes_without_entry():
    stub, calls, _ = _stub(long=True, signal="short", config=_config(use_shorts=False))
    CLS.on_bar(stub, _bar())
    assert calls == [("close", True)]
