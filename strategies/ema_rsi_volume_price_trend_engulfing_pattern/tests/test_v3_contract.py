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

from strategies.ema_rsi_volume_price_trend_engulfing_pattern import strategy as strategy_module
from strategies.ema_rsi_volume_price_trend_engulfing_pattern.strategy import EmaRsiVolumePriceTrendEngulfingPatternStrategy as Cls
from strategies.ema_rsi_volume_price_trend_engulfing_pattern.strategy import EmaRsiVolumePriceTrendEngulfingPatternStrategyConfig as ConfigCls

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-rsi-volume-price-trend-engulfing-pattern"
QTY = "_qty"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
HELPERS = ("_latch_exit", "_is_flat", "_stop_hit", "on_position_closed")
PENDING = "_has_pending"
EXTRA_HELPERS = ()
SHORT_ONLY = False
LONG_ONLY = False
FLIP = True
ENTRY_SIGNAL = "long"
ENTRY_SIDE = OrderSide.BUY
FLIP_SIGNAL = "long"
NOTIONAL = 0.639246
INVALID = []


def _set_signal(stub, signal):
    result = (signal in ("long", "both"), signal in ("short", "both"),
              signal == "bull_engulf", signal == "bear_engulf")
    stub._advance = lambda *args, **kwargs: result
    stub._bullish_engulfing_count = 1 if signal == "bull_engulf" else 0
    stub._bearish_engulfing_count = 1 if signal == "bear_engulf" else 0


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
        result = getattr(Cls, QTY)(stub, 100.0)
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


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
          open_positions=None):
    calls = []
    real = Cls(_config())
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(**vars(real))
    stub.__dict__.update(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=_config(),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *args: calls.append(("enter", side)),
    )
    stub.__dict__[PENDING] = lambda: state["pending"]
    for name in HELPERS + EXTRA_HELPERS:
        if hasattr(Cls, name):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
    _set_signal(stub, signal)
    return stub, calls, state


def _bar(high=100.01, low=99.99, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda v=v: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close), volume=value(1000.0))


def _closed(stub):
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def _pct():
    return float(_preset()["strategy"]["stop_loss_pct"])


@pytest.mark.skipif(SHORT_ONLY, reason="short-only strategy")
def test_long_stop_uses_actual_average_entry_at_exact_boundary():
    pct = _pct()
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    Cls.on_bar(stub, _bar(high=100.5, low=100.0 - pct + 0.01, close=100.0))
    assert calls == []
    Cls.on_bar(stub, _bar(high=100.5, low=100.0 - pct, close=100.0 - pct))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


@pytest.mark.skipif(LONG_ONLY, reason="long-only strategy")
def test_short_stop_uses_actual_average_entry_at_exact_boundary():
    pct = _pct()
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    Cls.on_bar(stub, _bar(high=100.0 + pct - 0.01, low=99.5, close=100.0))
    assert calls == []
    Cls.on_bar(stub, _bar(high=100.0 + pct, low=99.5, close=100.0 + pct))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_average_fill_or_closes_unrecorded_position():
    # A fresh instance has no in-memory stop state; the stop comes from the cached avg_px_open.
    side = {"short": True} if SHORT_ONLY else {"long": True}
    pct = _pct()
    stub, calls, _ = _stub(avg_px_open=200.0, **side)
    breach = (_bar(high=200.0 * (1 + pct / 100.0), low=199.0, close=200.0) if SHORT_ONLY
              else _bar(high=201.0, low=200.0 * (1 - pct / 100.0), close=200.0))
    Cls.on_bar(stub, breach)
    assert calls == [("cancel",), ("close", True)]
    stub2, calls2, _ = _stub(open_positions=[], **side)
    Cls.on_bar(stub2, _bar())
    assert ("close", True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending_and_blocks_entries():
    stub, calls, state = _stub(pending=True, signal=ENTRY_SIGNAL)
    stub._exit_pending = True
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _set_signal(stub, ENTRY_SIGNAL)
    Cls.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", ENTRY_SIDE)


def test_no_entry_while_same_side_position_open():
    side = {"short": True} if ENTRY_SIDE == OrderSide.SELL else {"long": True}
    stub, calls, _ = _stub(signal=ENTRY_SIGNAL, **side)
    Cls.on_bar(stub, _bar())
    assert not [c for c in calls if c[0] == "enter"]


if FLIP:
    def test_flip_closes_first_and_opens_only_after_position_closed():
        stub, calls, state = _stub(short=True, signal=FLIP_SIGNAL)
        Cls.on_bar(stub, _bar())
        assert calls == [("close", True)]
        state["positions"] = []
        _closed(stub)
        assert calls[-1] == ("enter", OrderSide.BUY)
        assert len([c for c in calls if c[0] == "enter"]) == 1

    def test_deferred_flip_not_opened_while_still_exposed_or_pending():
        stub, calls, _ = _stub(short=True, signal=FLIP_SIGNAL)
        Cls.on_bar(stub, _bar())
        _closed(stub)
        assert not [c for c in calls if c[0] == "enter"]
        stub2, calls2, state2 = _stub(short=True, signal=FLIP_SIGNAL)
        Cls.on_bar(stub2, _bar())
        state2["positions"] = []
        state2["pending"] = True
        _closed(stub2)
        assert not [c for c in calls2 if c[0] == "enter"]


# --- config and declarations ------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.5}, {"max_total_exposure_fraction": 1.2},
                                       {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}] + INVALID)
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
    assert cfg.leverage * cfg.order_fraction == pytest.approx(NOTIONAL)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.max_equivalent_leverage >= cfg.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    if not LONG_ONLY:
        assert profile["shorting_required"] is True and profile["shorting_supported"] is True
        assert manifest["taxonomy"]["directionality"] == "long_short"
        assert profile["benchmark_directionality"] == "long_short"


def test_opposite_engulfing_closes_reduce_only():
    stub, calls, _ = _stub(long=True, signal="bear_engulf")
    Cls.on_bar(stub, _bar())
    assert calls == [("close", True)]
    stub2, calls2, _ = _stub(short=True, signal="bull_engulf")
    Cls.on_bar(stub2, _bar())
    assert calls2 == [("close", True)]


def test_conflicting_signals_resolve_to_short_as_in_source():
    stub, calls, _ = _stub(signal="both")
    Cls.on_bar(stub, _bar())
    assert calls == [("enter", OrderSide.SELL)]


def test_order_fraction_maps_fixed_unit_at_median_price():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63924.6 / (100000.0 * 1.0))
    assert "order_quantity" not in cfg
