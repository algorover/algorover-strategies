import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.super_ichi_pullback_pct_bracket import (
    SuperIchiPullbackPctBracket,
    SuperIchiPullbackPctBracketConfig,
)
from strategies.super_ichi_pullback_pct_bracket.strategy import _SuperIchiEngine


class SuperIchiPullbackPctBracketTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = SuperIchiPullbackPctBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = SuperIchiPullbackPctBracket(config)
        self.assertEqual(strategy.config.tenkan_len, 9)

    def test_engine_numeric_path(self) -> None:
        engine = _SuperIchiEngine(
            tenkan_len=9,
            tenkan_mult=2.0,
            kijun_len=26,
            kijun_mult=4.0,
            span_b_len=52,
            span_b_mult=6.0,
            displacement=26,
            pullback_length=5,
            swing_length=15,
            atr_length=14,
            atr_multiplier=1,
            use_atr_override=True,
            profit_factor=2.0,
        )
        close = 100.0
        result = None
        for index in range(120):
            close += 0.4 if index % 5 else -0.15
            result = engine.update(
                open_=close - 0.1,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
            )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsInstance(result.long_entry, bool)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.super_ichi_pullback_pct_bracket import strategy as _module
from strategies.super_ichi_pullback_pct_bracket.strategy import SuperIchiPullbackPctBracket as _Strategy
from strategies.super_ichi_pullback_pct_bracket.strategy import SuperIchiPullbackPctBracketConfig as _Config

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
    assert event["strategy_slug"] == "super-ichi-pullback-pct-bracket"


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
    {'leverage': 0.5},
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- bracket exit, deferred re-entry, reversal, restart and latch behaviour ----------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _state(long=False, short=False):
    return _NS(long_entry=long, short_entry=short, long_stop=90.0, long_tp=120.0,
               short_stop=110.0, short_tp=80.0)


def _stub(*, long=False, short=False, pending=False, state=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "state": state or _state()}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: [object()] if live["long"] or live["short"] else []),
        _exit_pending=False, _deferred_entry=None,
        _long_stop=0.0, _long_tp=0.0, _short_stop=0.0, _short_tp=0.0,
        _advance=lambda bar: live["state"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_open"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _closed():
    return _NS(instrument_id=_INSTR)


def test_flat_entry_sets_bracket_and_enters():
    stub, calls, _ = _stub(state=_state(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]
    assert (stub._long_stop, stub._long_tp) == (90.0, 120.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, state=_state(long=True))
    stub._long_stop, stub._long_tp = 50.0, 200.0
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, state=_state(long=True))
    stub._short_stop, stub._short_tp = 150.0, 50.0
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    assert not stub._exit_pending
    entry = stub._deferred_entry
    _Strategy.on_position_closed(stub, _closed())  # still short
    assert not [c for c in calls if c[0] == "enter"]
    live.update(short=False, pending=True)
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._long_stop == 90.0


def test_long_bracket_stop_latches_and_defers_same_bar_reentry():
    stub, calls, live = _stub(long=True, state=_state(long=True))
    stub._long_stop, stub._long_tp = 95.0, 120.0
    _Strategy.on_bar(stub, _mbar(low=95.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._deferred_entry[0] == _Side.BUY and stub._long_stop == 0.0
    entry = stub._deferred_entry
    live.update(long=False, pending=True)
    _Strategy.on_position_closed(stub, _closed())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub._deferred_entry = entry
    _Strategy.on_position_closed(stub, _closed())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_latch_keeps_closing_until_flat_without_entry():
    stub, calls, live = _stub(long=True, state=_state(long=True))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]
    live.update(long=False, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_short_bracket_target_closes():
    stub, calls, _ = _stub(short=True)
    stub._short_stop, stub._short_tp = 105.0, 90.0
    _Strategy.on_bar(stub, _mbar(high=104.99, low=90.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry is None


def test_restart_position_without_bracket_state_is_closed():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, state=_state(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
