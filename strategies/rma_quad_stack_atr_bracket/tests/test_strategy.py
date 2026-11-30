import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rma_quad_stack_atr_bracket import RmaQuadStackAtrBracket, RmaQuadStackAtrBracketConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 30:.2f}"),
        low=Price.from_str(f"{close - 30:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RmaQuadStackAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RmaQuadStackAtrBracket(config)
        self.assertEqual(strategy.config.ma1_length, 5)

    def test_update_synthetic_bars(self) -> None:
        config = RmaQuadStackAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma1_length=2,
            ma2_length=3,
            ma3_length=4,
            ma4_length=5,
            atr_length=3,
            atr_sma_length=3,
            atr_filter_on=False,
        )
        strategy = RmaQuadStackAtrBracket(config)
        price = 50000.0
        state = None
        for i in range(12):
            price += 40.0
            state = strategy._update(_bar(price, i + 1))
        self.assertIsNotNone(state)
        self.assertIn("stack_long", state)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.rma_quad_stack_atr_bracket import strategy as _module
from strategies.rma_quad_stack_atr_bracket.strategy import RmaQuadStackAtrBracket as _Strategy
from strategies.rma_quad_stack_atr_bracket.strategy import RmaQuadStackAtrBracketConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rma-quad-stack-atr-bracket"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'sl_atr_multiplier': 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('sl_atr_multiplier',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_METHODS = ("on_bar", "_open", "_flip", "on_position_closed", "_ensure_stop", "_set_brackets", "_refresh_stop",
            "_stop_hit", "_take_partial", "_average_entry", "_clear_brackets", "_latch_exit", "_is_flat",
            "_has_pending")


def _stack(**kw):
    base = {"stack_long": False, "stack_short": False, "open_long": False, "open_short": False, "atr": 2.0}
    base.update(kw)
    return base


def _stub(**kw):
    stub, calls, state = _base_stub(_METHODS, _stop_price=0.0, _take_profit_price=0.0, _entry_atr=0.0,
                                    _partial_taken=False, _prev_stack_long=False, _prev_stack_short=False,
                                    submit_order=lambda order: calls.append(("submit", order)),
                                    order_factory=_NS(market=lambda **k: k), **kw)
    stub._st = _stack()
    stub._update = lambda bar: stub._st
    return stub, calls, state


def test_flat_stack_entry_arms_atr_stop():
    stub, calls, _ = _stub()
    stub._st = _stack(stack_long=True, open_long=True)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == pytest.approx(94.0) and stub._take_profit_price == pytest.approx(110.8)


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    stub._st = _stack(stack_long=True, open_long=True)
    stub.on_bar(_vbar())
    assert not [c for c in calls if c[0] == "enter"]


def test_atr_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(long=True, avg=100.0)
    stub._st = _stack(stack_long=True)
    stub._prev_stack_long = True
    stub.on_bar(_vbar(low=94.01))
    assert calls == [] and stub._stop_price == pytest.approx(94.0)
    stub._st = _stack(stack_long=True, open_long=True)
    stub.on_bar(_vbar(low=94.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_partial_take_profit_is_reduce_only_from_actual_position():
    stub, calls, _ = _stub(long=True, avg=100.0)
    stub._st = _stack(stack_long=True)
    stub._prev_stack_long = True
    stub.on_bar(_vbar(high=110.8, low=99.0))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1 and submits[0]["reduce_only"] is True
    assert submits[0]["order_side"] == _Side.SELL and float(submits[0]["quantity"]) == pytest.approx(5.0)
    stub.on_bar(_vbar(high=111.0, low=99.0))
    assert len([c for c in calls if c[0] == "submit"]) == 1


def test_short_atr_stop():
    stub, calls, _ = _stub(short=True, avg=100.0)
    stub._st = _stack(stack_short=True)
    stub._prev_stack_short = True
    stub.on_bar(_vbar(high=106.0, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True, avg=100.0)
    stub.config.allow_short = False  # no stack-break close path; entry against the short flips
    stub._st = _stack(stack_long=True, open_long=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0, 2.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY) and stub._stop_price == pytest.approx(94.0)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub._st = _stack(stack_long=True)
    stub._prev_stack_long = True
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub._st = _stack(stack_long=True)
    stub._prev_stack_long = True
    stub.on_bar(_vbar(low=194.01, high=200.5, close=200.0))
    assert calls == [] and stub._stop_price == pytest.approx(194.0)
    stub.on_bar(_vbar(low=194.0, high=200.5, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True)
    stub._st = _stack(stack_long=True, open_long=True)
    stub._prev_stack_long = True
    stub.on_bar(_vbar())
    assert calls == []
