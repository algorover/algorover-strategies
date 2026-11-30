import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.pivot_high_low_breakout_flip import (
    PivotHighLowBreakoutFlip,
    PivotHighLowBreakoutFlipConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    open_ = min(max(close, low), high)
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = PivotHighLowBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.order_direction, "long_only")
        self.assertEqual(config.pivot_left_high, 3)

    def test_advance_warms_pivot_path(self) -> None:
        strategy = PivotHighLowBreakoutFlip(
            PivotHighLowBreakoutFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
                pivot_left_high=1,
                pivot_right_high=1,
                pivot_left_low=1,
                pivot_right_low=1,
            )
        )
        signals = None
        for i in range(12):
            base = 100.0 + i * 0.2
            high = base + 2.0
            low = base - 1.0
            close = base + (0.5 if i % 3 == 1 else -0.3)
            signals = strategy._advance(_bar(high, low, close, i + 1), trade=True)
        if signals is not None:
            self.assertIn("enter_long", signals)
            self.assertIn("close_long", signals)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.pivot_high_low_breakout_flip import strategy as _module
from strategies.pivot_high_low_breakout_flip.strategy import PivotHighLowBreakoutFlip as _Strategy
from strategies.pivot_high_low_breakout_flip.strategy import PivotHighLowBreakoutFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "pivot-high-low-breakout-flip"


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


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'order_direction': 'both'},
])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal (stubbed engine) -------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, **overrides):
    calls = []
    position = _NS(avg_px_open=avg, unrealized_pnl=lambda price: _NS(as_double=lambda: 0.0))
    state = {"long": long, "short": short, "pending": pending,
             "positions": [position] if (long or short) and record else []}
    real = _Strategy(_v3_config(**overrides))
    full = real.config
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(**vars(real))
    stub.__dict__.update(
        id="S-1", config=cfg, signal_bar_type="BT",
        instrument=_NS(multiplier=1.0, price_increment=_NS(as_double=lambda: 0.01)),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        log=_NS(warning=lambda *a: None, error=lambda *a: None, info=lambda *a: None),
    )
    for name, member in vars(_Strategy).items():
        if name.startswith("__"):
            continue
        if isinstance(member, staticmethod):
            setattr(stub, name, getattr(_Strategy, name))
        elif callable(member):
            setattr(stub, name, _MethodType(member, stub))
    stub._enter = lambda *args: calls.append(("enter", args[0])) or True
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10)


def _signals(enter_long=False, enter_short=False, close_long=False, close_short=False):
    return {"enter_long": enter_long, "enter_short": enter_short,
            "close_long": close_long, "close_short": close_short}


def _run(stub, direction, bar=None):
    signals = {1: _signals(enter_long=True), -1: _signals(enter_short=True), 0: _signals()}
    stub._advance = lambda bar, trade: signals[direction]
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_flat_short_signal_enters_short():
    stub, calls, _ = _stub()
    _run(stub, -1)
    assert calls == [("enter", _Side.SELL)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True)
    _run(stub, 1)
    assert calls == []


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=92.01))
    assert calls == []
    _run(stub, 1, _vbar(low=92.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=108.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=184.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=184.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_long_only_low_break_closes_long():
    stub, calls, _ = _stub(long=True)
    stub._advance = lambda bar, trade: _signals(close_long=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]


def test_long_only_double_break_when_flat_enters_like_source():
    stub, calls, _ = _stub()
    stub._advance = lambda bar, trade: _signals(enter_long=True, close_long=True)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


@pytest.mark.parametrize("held,expected_entry", [({"long": True}, _Side.SELL), ({"short": True}, None)])
def test_long_short_double_break_keeps_source_net_result(held, expected_entry):
    stub, calls, _ = _stub(**held, order_direction="long_short")
    stub._advance = lambda bar, trade: _signals(enter_long=True, enter_short=True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)]
    assert (stub._deferred_entry[0] if stub._deferred_entry else None) == expected_entry


def test_long_short_double_break_flat_stays_flat():
    stub, calls, _ = _stub(order_direction="long_short")
    stub._advance = lambda bar, trade: _signals(enter_long=True, enter_short=True)
    stub.on_bar(_vbar())
    assert calls == []
