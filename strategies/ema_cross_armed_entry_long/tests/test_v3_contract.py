"""Strategy Refactor V3 contract tests (managed sizing, exposure gate, exits, restart)."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cross_armed_entry_long import strategy as strategy_module
from strategies.ema_cross_armed_entry_long.strategy import EmaCrossArmedEntryLong, EmaCrossArmedEntryLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-cross-armed-entry-long"
FLIP = False
DIRECTION = "long_only"
BAR = BarType.from_str(json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]["bar_type"])
STUBBED = ("on_bar", "on_position_closed")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaCrossArmedEntryLongConfig(**cfg)


# --- managed sizing -----------------------------------------------------------------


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
        result = EmaCrossArmedEntryLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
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


# --- behaviour on bars ------------------------------------------------------------------


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
          open_positions=None, armed=True, **config_overrides):
    calls = []
    config = _config(**config_overrides)
    real = EmaCrossArmedEntryLong(config)
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(**vars(real))
    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=config,
        portfolio=SimpleNamespace(
            is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
            is_flat=lambda i: not (state["long"] or state["short"]),
        ),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *a, **k: calls.append(("enter", side)) or True,
    )
    for name, attr in vars(EmaCrossArmedEntryLong).items():
        if name.startswith("__") or name in stub.__dict__ or name in STUBBED:
            continue
        if isinstance(attr, staticmethod):
            setattr(stub, name, attr.__func__)
        elif callable(attr):
            setattr(stub, name, MethodType(attr, stub))
    _prepare(stub)
    _set_signal(stub, signal)
    if armed and (long or short):
        _arm(stub, long)
    return stub, calls, state


def _bar(high=100.01, low=99.99, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


BREACH_LONG = _bar(high=100.01, low=94.99, close=96.0)
BREACH_SHORT = None
INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}, {"fast_length": 55}]
STOP_PARAMS = ("stop_loss_pct",)


def _prepare(stub):
    pass


def _set_signal(stub, signal):
    result = (signal == "long", signal == "short")
    stub._advance = lambda *args, **kwargs: result


def _arm(stub, is_long):
    pass


def test_stop_boundary_uses_actual_average_entry_price():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    # 5% below 200 is 190: a low of 190.01 holds, a low of exactly 190 exits.
    EmaCrossArmedEntryLong.on_bar(stub, _bar(high=200.0, low=190.01, close=195.0))
    assert calls == []
    EmaCrossArmedEntryLong.on_bar(stub, _bar(high=200.0, low=190.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open_without_local_state():
    # A fresh instance has no entry state; the stop is derived from the recorded average.
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    EmaCrossArmedEntryLong.on_bar(stub, _bar(high=101.0, low=96.0, close=97.0))
    assert calls == []
    EmaCrossArmedEntryLong.on_bar(stub, _bar(high=97.0, low=94.0, close=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_crossover_arms_and_enters_long_from_flat():
    stub, calls, _ = _stub(signal="long")
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.BUY)]
    assert stub._ready_to_enter is False


def test_armed_entry_waits_for_pending_then_enters():
    stub, calls, state = _stub(signal="long", pending=True)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert not _entries(calls) and stub._ready_to_enter is True
    state["pending"] = False
    _set_signal(stub, None)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.BUY)]


def test_crossunder_closes_long_reduce_only():
    stub, calls, _ = _stub(long=True, signal="short")
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert calls == [("close", True)]


def _flat_event(stub):
    return SimpleNamespace(instrument_id=stub.config.instrument_id)


def test_risk_exit_cancels_closes_reduce_only_and_latches():
    long = DIRECTION != "short_only"
    stub, calls, _ = _stub(long=long, short=not long, signal=None)
    EmaCrossArmedEntryLong.on_bar(stub, BREACH_LONG if long else BREACH_SHORT)
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True
    assert not _entries(calls)


def test_net_position_without_position_record_is_closed():
    long = DIRECTION != "short_only"
    stub, calls, _ = _stub(long=long, short=not long, open_positions=[], armed=False)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert ("close", True) in calls and stub._exit_pending is True
    assert not _entries(calls)


def test_quiet_bar_holds_position():
    long = DIRECTION != "short_only"
    stub, calls, _ = _stub(long=long, short=not long)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    entry = "short" if DIRECTION == "short_only" else "long"
    stub, calls, state = _stub(pending=True, signal=entry)
    stub._exit_pending = True
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    _set_signal(stub, entry)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == (OrderSide.SELL if entry == "short" else OrderSide.BUY)


def test_no_entry_while_same_side_position_open():
    long = DIRECTION != "short_only"
    stub, calls, _ = _stub(long=long, short=not long, signal="long" if long else "short")
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert not _entries(calls)


def test_no_entry_while_pending_order():
    entry = "short" if DIRECTION == "short_only" else "long"
    stub, calls, _ = _stub(pending=True, signal=entry)
    EmaCrossArmedEntryLong.on_bar(stub, _bar())
    assert not _entries(calls)


if FLIP:
    def test_flip_closes_first_and_opens_only_after_position_closed():
        stub, calls, state = _stub(short=True, signal="long")
        EmaCrossArmedEntryLong.on_bar(stub, _bar())
        assert calls == [("close", True)]
        state["positions"], state["short"] = [], False
        EmaCrossArmedEntryLong.on_position_closed(stub, _flat_event(stub))
        assert calls[-1] == ("enter", OrderSide.BUY)
        assert len(_entries(calls)) == 1

    def test_deferred_flip_not_opened_while_still_exposed_or_pending():
        stub, calls, _ = _stub(short=True, signal="long")
        EmaCrossArmedEntryLong.on_bar(stub, _bar())
        EmaCrossArmedEntryLong.on_position_closed(stub, _flat_event(stub))
        assert not _entries(calls)
        stub2, calls2, state2 = _stub(long=True, signal="short")
        EmaCrossArmedEntryLong.on_bar(stub2, _bar())
        state2["positions"], state2["long"], state2["pending"] = [], False, True
        EmaCrossArmedEntryLong.on_position_closed(stub2, _flat_event(stub2))
        assert not _entries(calls2)

    def test_short_entry_from_flat():
        stub, calls, _ = _stub(signal="short")
        EmaCrossArmedEntryLong.on_bar(stub, _bar())
        assert calls == [("enter", OrderSide.SELL)]


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", INVALID)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossArmedEntryLong(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCrossArmedEntryLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.max_equivalent_leverage >= cfg.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    if DIRECTION == "long_only":
        assert profile["shorting_required"] is False
        assert manifest["taxonomy"]["directionality"] == "long_only"
    else:
        assert profile["shorting_required"] is True
        assert profile["benchmark_directionality"] == "long_short"
        assert manifest["taxonomy"]["directionality"] == "long_short"
