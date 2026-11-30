import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma915_ema200_reentry_flip import (
    Sma915Ema200ReentryFlip,
    Sma915Ema200ReentryFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Sma915Ema200ReentryFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Sma915Ema200ReentryFlip(config)
        self.assertEqual(strategy.config.fast_length, 9)

    def test_advance_synthetic_bars(self):
        config = Sma915Ema200ReentryFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Sma915Ema200ReentryFlip(config)
        for i in range(260):
            strategy._advance(_bar(100.0 + i * 0.1, i * 1_000_000_000), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sma915_ema200_reentry_flip import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Sma915Ema200ReentryFlip
_CFG = _module.Sma915Ema200ReentryFlipConfig
_SLUG = "sma915-ema200-reentry-flip"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"leverage": 0.5}]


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


_SIG_LONG = {"long": True, "short": False, "close_long": False, "close_short": False}
_SIG_SHORT = {"long": False, "short": True, "close_long": False, "close_short": False}
_SIG_NONE = {"long": False, "short": False, "close_long": False, "close_short": False}
_IID = _config().instrument_id


def _stub(*, side=0, pending=False, avg=100.0, sig=_SIG_NONE):
    calls = []
    state = {"side": side, "pending": pending, "sig": sig}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type=cfg.bar_type,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=0, _last_close=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_average_entry", "_stop_hit", "_latch_exit", "_reverse_to",
                 "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda *a, **k: state["sig"]
    stub._submit_entry = lambda target, price: calls.append(("enter", target, price))
    return stub, calls, state


def _vbar(**kw):
    return _market_bar(**{**{}, **kw})


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(sig=_SIG_LONG)
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls) == [("enter", 1, 100.0)]
    stub, calls, _ = _stub(sig=_SIG_SHORT)
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls) == [("enter", -1, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=-1, sig=_SIG_LONG)
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == 1
    _CLS.on_position_closed(stub, None)  # still short: nothing opens
    assert not [c for c in calls if c[0] == "enter"]
    state["side"], state["pending"] = 0, True
    _CLS.on_position_closed(stub, None)  # flat but an order is pending
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", 1, 100.0) and stub._pending_reversal == 0


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _stub(side=1, avg=100.0)
    _CLS.on_bar(stub, _vbar(low=90.01, close=90.5, high=91.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _vbar(low=90.0, close=90.5, high=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, avg=100.0, sig=_SIG_LONG)
    _CLS.on_bar(stub, _vbar(high=110.0, close=109.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._pending_reversal == 0


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0)
    assert stub._exit_pending is False and stub._pending_reversal == 0
    _CLS.on_bar(stub, _vbar(low=89.0, close=90.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=None)
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, pending=True, sig=_SIG_LONG)
    stub._exit_pending = True
    _CLS.on_bar(stub, _vbar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _vbar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls)[-1] == ("enter", 1, 100.0)


def test_v3_opposite_cross_close_waits_for_flat_before_entry():
    sig = {"long": False, "short": True, "close_long": True, "close_short": False}
    stub, calls, _ = _stub(side=1, sig=sig)
    _CLS.on_bar(stub, _vbar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == 0


if __name__ == "__main__":
    unittest.main()
