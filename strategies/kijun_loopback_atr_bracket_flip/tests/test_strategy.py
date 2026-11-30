import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.kijun_loopback_atr_bracket_flip import (
    KijunLoopbackAtrBracketFlip,
    KijunLoopbackAtrBracketFlipConfig,
)


def _bar(open_: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    hi = max(open_, close) + 1.0
    lo = min(open_, close) - 1.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = KijunLoopbackAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KijunLoopbackAtrBracketFlip(config)
        self.assertEqual(strategy.config.kijun_period, 20)

    def test_advance_synthetic_bars(self):
        config = KijunLoopbackAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KijunLoopbackAtrBracketFlip(config)
        for i in range(60):
            base = 100.0 + i * 0.2
            strategy._advance(_bar(base - 0.5, base, i + 1), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.kijun_loopback_atr_bracket_flip import strategy as _module
from strategies.kijun_loopback_atr_bracket_flip.strategy import KijunLoopbackAtrBracketFlip as _Strategy
from strategies.kijun_loopback_atr_bracket_flip.strategy import KijunLoopbackAtrBracketFlipConfig as _Config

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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "kijun-loopback-atr-bracket-flip"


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
    {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4},
    {'max_total_exposure_fraction': 1.5},
    {'atr_stop_mult': 0.05},
    {'equity_protect_pct': 0.05},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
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
    assert definitions["atr_stop_mult"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- bracket exits, restart and latch ---------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, pnl=0.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    pos = _NS(avg_px_open=avg, unrealized_pnl=lambda px: _NS(as_double=lambda: state.get("pnl", pnl)))
    state["positions"] = [pos] if (long or short) and record else []
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": "X.BINANCE"})
    stub = _NS(
        id="S-1", config=cfg, signal_bar_type="BT",
        instrument=_NS(make_price=lambda v: v),
        _atr=_NS(initialized=True, value=2.0),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0,
    )
    stub._enter = lambda side, price: calls.append(("enter", side))
    for name in ("on_bar", "_ensure_bracket", "_latch_exit", "_equity_stopout", "_has_pending",
                 "_set_bracket", "_reset_bracket"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _run(stub, bar=None, kijun=100.0, base_long=False, base_short=False):
    stub._advance = lambda b, trade: (kijun, base_long, base_short)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, base_long=True)
    assert calls == [("enter", _Side.BUY)]


def test_atr_stop_latches_reduce_only_close_and_blocks_entry_until_flat():
    stub, calls, state = _stub(long=True)
    stub._stop_price, stub._take_profit_price = 97.0, 104.0
    _run(stub, _vbar(low=97.01, close=100.5), kijun=99.0)
    assert calls == []
    _run(stub, _vbar(low=97.0, close=100.5), kijun=99.0, base_long=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, base_long=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, base_long=True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0)
    _run(stub, _vbar(high=202.9, low=199.0, close=199.5), kijun=201.0)
    assert calls == [] and stub._stop_price == 203.0 and stub._take_profit_price == 196.0
    _run(stub, _vbar(high=203.0, low=199.0, close=199.5), kijun=201.0)
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_equity_protector_uses_initial_capital():
    stub, calls, _ = _stub(long=True, pnl=-30000.0)
    stub._stop_price, stub._take_profit_price = 1.0, 1000.0
    _run(stub, kijun=50.0)
    assert calls == []
    stub2, calls2, _ = _stub(long=True, pnl=-30001.0)
    stub2._stop_price, stub2._take_profit_price = 1.0, 1000.0
    _run(stub2, kijun=50.0)
    assert calls2 == [("cancel",), ("close", True)]


def test_open_position_never_adds_or_reverses():
    stub, calls, _ = _stub(long=True)
    stub._stop_price, stub._take_profit_price = 90.0, 110.0
    _run(stub, kijun=99.0, base_short=True, base_long=True)
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, base_long=True)
    assert calls == []
