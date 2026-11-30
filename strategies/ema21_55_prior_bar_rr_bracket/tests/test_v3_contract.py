"""Strategy Refactor V3 contract tests (managed sizing, exposure gate, exits)."""
import ast
import json
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema21_55_prior_bar_rr_bracket import strategy as strategy_module
from strategies.ema21_55_prior_bar_rr_bracket.strategy import Ema2155PriorBarRrBracket, Ema2155PriorBarRrBracketConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema21-55-prior-bar-rr-bracket"
FLIP = True
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
HELPERS = (
    "_latch_exit", "_is_flat", "_stop_hit", "_bracket_hit", "on_position_closed", "_rebalance",
    "_refresh_stop", "_refresh_brackets_from_close", "_set_brackets", "_clear_brackets",
    "_manage_exit", "_arm_bracket", "_clear_bracket", "_risk_exit_triggered", "_signal_stop",
    "_target_from", "_clear_pending_entry",
)


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return Ema2155PriorBarRrBracketConfig(**cfg)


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
        result = Ema2155PriorBarRrBracket._qty(stub, 100.0)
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


# --- behaviour on bars ------------------------------------------------------------------


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
          open_positions=None, armed=True):
    calls = []
    real = Ema2155PriorBarRrBracket(_config())
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(**vars(real))
    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=_config(),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *args: calls.append(("enter", side)),
    )
    for name in HELPERS:
        if hasattr(Ema2155PriorBarRrBracket, name):
            setattr(stub, name, MethodType(getattr(Ema2155PriorBarRrBracket, name), stub))
    _prepare(stub)
    _set_signal(stub, signal)
    if armed and (long or short):
        _arm(stub, long)
    return stub, calls, state


def _bar(high=100.01, low=99.99, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


def _prepare(stub):
    stub._lows = deque([95.0, 96.0], maxlen=2)
    stub._highs = deque([104.0, 105.0], maxlen=2)


def _set_signal(stub, signal):
    result = (signal == "long", signal == "short")
    stub._advance = lambda *args, **kwargs: result


def _arm(stub, is_long):
    stub._stop_price = 90.0 if is_long else 110.0
    stub._target_price = 1e9 if is_long else 1.0


def test_risk_percent_multiplier_is_bounded_by_budget():
    stub = SimpleNamespace(config=_config())
    assert Ema2155PriorBarRrBracket._risk_size_multiplier(stub, 100.0, 99.0) == 1.0
    assert Ema2155PriorBarRrBracket._risk_size_multiplier(stub, 100.0, 90.0) == pytest.approx(0.1 / 0.3)
    assert Ema2155PriorBarRrBracket._risk_size_multiplier(stub, 100.0, 100.0) == 1.0


def test_sizing_passes_risk_multiplier(capsys):
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = Ema2155PriorBarRrBracket._qty(stub, 100.0, strategy_size_multiplier=0.5)
    assert float(quantity) == pytest.approx(100000.0 * 0.3 * 0.5 / 200.0, abs=0.01)
    assert _event(capsys)["context"]["strategy_size_multiplier"] == 0.5


def test_risk_exit_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True, signal="short")
    Ema2155PriorBarRrBracket.on_bar(stub, _bar(high=100.01, low=50.0, close=60.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True
    assert not [c for c in calls if c[0] == "enter"]


def test_net_position_without_strategy_record_or_brackets_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[], armed=False)
    Ema2155PriorBarRrBracket.on_bar(stub, _bar())
    assert ("close", True) in calls and stub._exit_pending is True


def test_quiet_bar_holds_position():
    stub, calls, _ = _stub(long=True)
    Ema2155PriorBarRrBracket.on_bar(stub, _bar())
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal="long")
    stub._exit_pending = True
    Ema2155PriorBarRrBracket.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _set_signal(stub, "long")
    Ema2155PriorBarRrBracket.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


def test_no_entry_while_same_side_position_open():
    stub, calls, _ = _stub(long=True, signal="long")
    Ema2155PriorBarRrBracket.on_bar(stub, _bar())
    assert not [c for c in calls if c[0] == "enter"]


if FLIP:
    def test_flip_closes_first_and_opens_only_after_position_closed():
        stub, calls, state = _stub(short=True, signal="long")
        Ema2155PriorBarRrBracket.on_bar(stub, _bar())
        assert calls == [("close", True)]
        state["positions"] = []
        Ema2155PriorBarRrBracket.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
        assert calls[-1] == ("enter", OrderSide.BUY)
        assert len([c for c in calls if c[0] == "enter"]) == 1

    def test_deferred_flip_not_opened_while_still_exposed_or_pending():
        stub, calls, _ = _stub(short=True, signal="long")
        Ema2155PriorBarRrBracket.on_bar(stub, _bar())
        Ema2155PriorBarRrBracket.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
        assert not [c for c in calls if c[0] == "enter"]
        stub2, calls2, state2 = _stub(short=True, signal="long")
        Ema2155PriorBarRrBracket.on_bar(stub2, _bar())
        state2["positions"] = []
        state2["pending"] = True
        Ema2155PriorBarRrBracket.on_position_closed(stub2, SimpleNamespace(instrument_id=stub2.config.instrument_id))
        assert not [c for c in calls2 if c[0] == "enter"]

    def test_short_entry_from_flat():
        stub, calls, _ = _stub(signal="short")
        Ema2155PriorBarRrBracket.on_bar(stub, _bar())
        assert calls == [("enter", OrderSide.SELL)]


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"risk_percent": 0.001}, {"risk_percent": 150.0}, {"fast_period": 55}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema2155PriorBarRrBracket(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema2155PriorBarRrBracket(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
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
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    if FLIP:
        assert profile["shorting_required"] is True
        assert manifest["taxonomy"]["directionality"] == "long_short"
