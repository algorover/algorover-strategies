import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sha_reverse_close_trend_bracket import (
    ShaReverseCloseTrendBracket,
    ShaReverseCloseTrendBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ShaReverseCloseTrendBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ShaReverseCloseTrendBracket(config)
        self.assertEqual(strategy.config.smoothing_period, 2)

    def test_advance_warmup_path(self):
        config = ShaReverseCloseTrendBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ShaReverseCloseTrendBracket(config)
        for index in range(1, 6):
            strategy._advance(bar=_make_bar(100.0 + index * 0.5, index=index), trade=False)
        result = strategy._advance(bar=_make_bar(103.0, index=6), trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sha_reverse_close_trend_bracket import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.ShaReverseCloseTrendBracket
_CFG = _module.ShaReverseCloseTrendBracketConfig
_SLUG = "sha-reverse-close-trend-bracket"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = ["long_stop_loss_pct", "short_stop_loss_pct"]
_INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"long_stop_loss_pct": 0.0005}, {"short_stop_loss_pct": 1.0}, {"leverage": 0.5}]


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
def _stub(*, side=0, pending=False, avg=100.0, prior=True, cross=0, stop_side=None, stop=0.0):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type=cfg.bar_type,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=0, _last_close=None,
        _stop_side=side if stop_side is None else stop_side, _stop_price=stop,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_average_entry", "_stop_triggered", "_set_stop", "_latch_exit",
                 "_reverse_to", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    # cross=1: close crosses above the line; cross=-1: below.
    stub._snapshot_line = lambda: ({"close": 100.0, "line": 100.0} if prior else None)
    stub._advance = lambda bar, trade: {"line": 100.0 - cross}
    stub._submit_entry = lambda target, price: calls.append(("enter", target, price))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_crossover_opens_through_sizing_path():
    stub, calls, _ = _stub(cross=1)
    _CLS.on_bar(stub, _market_bar(close=100.5))
    assert _orders(calls) == [("enter", 1, 100.5)]


def test_v3_entry_records_source_stop_from_signal_close(capsys):
    stub = _NS(config=_config(), _stop_side=0, _stop_price=0.0,
               _quantity=lambda price: None)
    stub._set_stop = _MethodType(_CLS._set_stop, stub)
    _CLS._submit_entry(stub, 1, 100.0)
    assert stub._stop_side == 0  # rejected sizing records nothing
    _CLS._set_stop(stub, -1, 100.0)
    assert stub._stop_price == _pytest.approx(101.0)


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=1, avg=100.0, cross=-1, stop=90.0)
    _CLS.on_bar(stub, _market_bar(close=99.5))
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == -1
    _CLS.on_position_closed(stub, None)  # still long: nothing opens
    assert not [c for c in calls if c[0] == "enter"]
    state["side"], state["pending"] = 0, True
    _CLS.on_position_closed(stub, None)  # flat but an order is pending
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", -1, 99.5) and stub._pending_reversal == 0


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _stub(side=1, stop=99.0, cross=1)
    _CLS.on_bar(stub, _market_bar(close=99.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(close=99.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, stop=101.0, cross=-1)
    _CLS.on_bar(stub, _market_bar(close=101.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(side=1, avg=100.0, stop_side=0, prior=False)
    _CLS.on_bar(stub, _market_bar(close=99.5))
    assert _orders(calls) == [] and stub._stop_side == 1
    assert stub._stop_price == _pytest.approx(99.0)
    _CLS.on_bar(stub, _market_bar(close=98.9))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=-1, avg=100.0, stop_side=0, prior=False)
    _CLS.on_bar(stub, _market_bar(close=100.5))
    assert _orders(calls) == [] and stub._stop_price == _pytest.approx(101.0)
    stub, calls, _ = _stub(side=1, avg=None, stop_side=0)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, pending=True, cross=1)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", 1, 100.0)

if __name__ == "__main__":
    unittest.main()
