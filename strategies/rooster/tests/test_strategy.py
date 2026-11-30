import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rooster import Rooster, RoosterConfig
from strategies.rooster.strategy import _session_phase


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RoosterConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = Rooster(config)
        self.assertEqual(strategy.config.pre_open_minutes, 45)

    def test_session_phase_detects_pre_open_window(self):
        self.assertEqual(_session_phase(12 * 60 + 50, ["13:30"], 45)[0], "pre_open")
        self.assertEqual(_session_phase(3 * 60, ["13:30"], 45)[0], "idle")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rooster import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Rooster
_CFG = _module.RoosterConfig
_SLUG = "rooster"
_SIZER = "_position_quantity"
_LEGACY_NOTIONAL = 0.36
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


from collections import deque as _deque  # noqa: E402
from datetime import datetime as _dt, timezone as _tz  # noqa: E402

_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_PRE_OPEN = int(_dt(2026, 1, 5, 12, 50, tzinfo=_tz.utc).timestamp() * 1_000_000_000)
_IDLE = int(_dt(2026, 1, 5, 3, 0, tzinfo=_tz.utc).timestamp() * 1_000_000_000)


def _stub(*, long=False, pending=False, avg_px_open=100.0, record=True, thesis=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg_px_open, is_long=True)] if long and record else []}
    bar_type = _market_bar().bar_type
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**{k: getattr(cfg, k) for k in cfg.__struct_fields__}, "instrument_id": _INSTRUMENT,
                      "bar_type": bar_type}),
        trend_bar_type=_BarType.from_str(_INSTRUMENT + "-4-HOUR-LAST-EXTERNAL"), trend_composite_bar_type=None,
        portfolio=_NS(is_flat=lambda i: not state["long"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _signal_bars=_deque([object()] * 30, maxlen=60), _trend_bars=_deque(maxlen=6),
        _session_opens=["13:30", "08:00"], _fired_sessions=set(), _entry_session_open=None, _entry_side=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_is_trend_bar", "_is_signal_bar", "_update_history", "_latch_exit", "_has_pending",
                 "_manage_open_position", "_clear_entry_state"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._build_thesis = lambda minutes, open_minute: thesis
    stub._enter = lambda side, price: calls.append(("enter", side, price)) or True
    return stub, calls, state


_LONG = {"direction": "LONG", "score": 9.0}


def test_v3_pre_open_entry_only_from_flat_once_per_session():
    stub, calls, _ = _stub(thesis=_LONG)
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert len(_orders(calls)) == 1  # session already fired
    stub, calls, _ = _stub(long=True, thesis=_LONG)
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, thesis=_LONG)
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert calls == []


def test_v3_stop_uses_actual_average_entry_close_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True)
    _CLS.on_bar(stub, _market_bar(close=edge + 0.01, low=edge - 5.0, ts_event=_IDLE))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(close=edge, low=edge - 5.0, ts_event=_IDLE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_hard_timeout_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True)
    stub._entry_session_open = _dt(2026, 1, 4, 13, 30, tzinfo=_tz.utc)
    _CLS.on_bar(stub, _market_bar(ts_event=_IDLE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_session_open is None


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(close=200.0 * (100.0 - _STOP_PCT) / 100.0, ts_event=_IDLE))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, record=False)
    _CLS.on_bar(stub2, _market_bar(ts_event=_IDLE))
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, thesis=_LONG)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(ts_event=_PRE_OPEN))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_research_preset_loads_with_managed_fields():
    research = _json.loads((_PACKAGE / "configs/research.json").read_text())["strategy"]
    assert set(research) == set(_preset()["strategy"])
    for key in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
                "max_total_exposure_fraction"):
        assert research[key] == _preset()["strategy"][key]
    cfg = {**research}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    assert _CLS(_CFG(**cfg)).config.allow_short is True
