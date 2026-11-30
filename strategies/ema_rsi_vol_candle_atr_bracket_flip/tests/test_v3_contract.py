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

from strategies.ema_rsi_vol_candle_atr_bracket_flip import strategy as strategy_module
from strategies.ema_rsi_vol_candle_atr_bracket_flip.strategy import (
    EmaRsiVolCandleAtrBracketFlip as Cls,
    EmaRsiVolCandleAtrBracketFlipConfig as ConfigCls,
)

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-rsi-vol-candle-atr-bracket-flip"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
HELPERS = ("_latch_exit", "_is_flat", "_exit_hit", "_set_brackets", "_clear_brackets",
           "_open", "on_position_closed")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return ConfigCls(**cfg)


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert float(one) == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    submits = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr == "submit_order"]
    assert len(submits) == 1


# --- behaviour on bars ------------------------------------------------------------------


def _stub(*, long=False, short=False, pending=False, signal=None, open_positions=None,
          armed=True, enter_ok=True, atr=1.0):
    calls = []
    real = Cls(_config())
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(**vars(real))

    def enter(side, price):
        calls.append(("enter", side))
        return enter_ok

    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=_config(),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=enter,
        _atr=SimpleNamespace(value=atr),
    )
    for name in HELPERS:
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    _set_signal(stub, signal)
    if armed and (long or short):
        stub._stop_price = 90.0 if long else 110.0
        stub._take_profit_price = 1e9 if long else 1.0
        stub._trail_extreme = 100.0
        stub._trail_stop = 80.0 if long else 120.0
    return stub, calls, state


def _bar(high=100.01, low=99.99, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


def _set_signal(stub, signal):
    result = (signal == "long", signal == "short")
    stub._advance = lambda *args, **kwargs: result


def _closed(stub):
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_entry_arms_atr_brackets_from_signal_close():
    stub, calls, _ = _stub(signal="long")
    Cls.on_bar(stub, _bar(close=100.0))
    assert calls == [("enter", OrderSide.BUY)]
    assert stub._stop_price == pytest.approx(98.5) and stub._take_profit_price == pytest.approx(103.0)


def test_rejected_entry_leaves_no_stale_brackets():
    stub, calls, _ = _stub(signal="short", enter_ok=False)
    Cls.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.SELL)]
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def test_atr_stop_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, signal="short")
    Cls.on_bar(stub, _bar(high=100.01, low=89.0, close=89.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_boundary_uses_frozen_bracket():
    stub, calls, _ = _stub(short=True, atr=50.0)
    Cls.on_bar(stub, _bar(high=109.99, low=99.0))
    assert calls == []
    Cls.on_bar(stub, _bar(high=110.0, low=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_brackets_or_record_is_closed():
    stub, calls, _ = _stub(long=True, armed=False)
    Cls.on_bar(stub, _bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub2, calls2, _ = _stub(short=True, open_positions=[], armed=False)
    Cls.on_bar(stub2, _bar())
    assert ("close", True) in calls2


def test_quiet_bar_holds_position():
    stub, calls, _ = _stub(long=True)
    Cls.on_bar(stub, _bar())
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal="long")
    stub._exit_pending = True
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


def test_no_entry_while_same_side_position_open():
    stub, calls, _ = _stub(long=True, signal="long")
    Cls.on_bar(stub, _bar())
    assert not [c for c in calls if c[0] == "enter"]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, signal="long")
    Cls.on_bar(stub, _bar(close=100.0))
    assert calls == [("close", True)]
    assert stub._stop_price == 110.0  # the open short keeps its own brackets until flat
    state["positions"] = []
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY)
    assert len([c for c in calls if c[0] == "enter"]) == 1
    assert stub._stop_price == pytest.approx(98.5)
    assert stub._trail_stop == pytest.approx(99.0) and stub._trail_extreme == 100.0


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(short=True, signal="long")
    Cls.on_bar(stub, _bar())
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(short=True, signal="long")
    Cls.on_bar(stub2, _bar())
    state2["positions"] = []
    state2["pending"] = True
    _closed(stub2)
    assert not [c for c in calls2 if c[0] == "enter"]


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    venues = [preset["backtest"]["venues"]["BINANCE"]] + [
        v for variant in preset["backtest"].get("venue_variants", {}).values()
        for v in variant.get("venues", {}).values()
    ]
    for venue in venues:
        assert cfg.initial_capital == venue["starting_balance"]
        assert cfg.leverage == venue["default_leverage"]
    assert cfg.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.leverage * cfg.order_fraction == pytest.approx(0.3)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.max_equivalent_leverage >= cfg.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"


def test_trail_ratchets_and_exits_on_retrace():
    stub, calls, _ = _stub(long=True)
    Cls.on_bar(stub, _bar(high=120.0, low=119.5, close=119.8))
    assert calls == [] and stub._trail_stop == pytest.approx(119.0)
    Cls.on_bar(stub, _bar(high=119.5, low=119.0, close=119.2))
    assert calls == [("cancel",), ("close", True)]
