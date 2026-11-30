"""Strategy Refactor V3 contract tests for lemon."""

LEGACY_NOTIONAL = 0.1
STOP_PARAMS = ('stop_loss_roe_pct',)
INVALID_OVERRIDES = [{'order_fraction': 0.2}, {'max_total_exposure_fraction': 1.5, 'order_fraction': 1.2}, {'leverage': 0.5}, {'stop_loss_roe_pct': 0.05}]


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.lemon import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.Lemon
CFG = strategy_module.LemonConfig
SLUG = "lemon"
SIZER = "_position_quantity"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = getattr(CLS, SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    for key, value in list(cfg.items()):
        if key.endswith("instrument_id"):
            cfg[key] = InstrumentId.from_str(value)
        elif key.endswith("bar_type"):
            cfg[key] = BarType.from_str(value)
    return CFG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", INVALID_OVERRIDES)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def _value(v):
    return SimpleNamespace(as_double=lambda: v)

INSTR = "ETHUSDT-PERP.BINANCE"


def test_legacy_margin_mapping_matches_preset():
    cfg = _preset()["strategy"]
    # Source notional margin_pct 5% x max_leverage 2 = 0.10 of equity at venue leverage 1.
    assert cfg["order_fraction"] == pytest.approx(0.05 * cfg["max_leverage"])
    assert "margin_pct" not in cfg


def test_thesis_leverage_multiplier_scales_down_and_is_bounded(capsys):
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=stub.config.initial_capital,
                               current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        half = CLS._position_quantity(stub, 100.0, size_multiplier=0.5)
        capped = CLS._position_quantity(stub, 100.0, size_multiplier=3.0)
    full = stub.config.initial_capital * stub.config.order_fraction / 200.0
    assert float(half) == pytest.approx(full / 2, abs=0.01)
    assert float(capped) == pytest.approx(full, abs=0.01)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              entry=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), log=SimpleNamespace(info=lambda m: None),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTR}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"],
                              orders_open=lambda **kw: box["pending"],
                              orders_inflight=lambda **kw: False),
        clock=SimpleNamespace(utc_now=lambda: __import__("datetime").datetime(2026, 1, 1, 15)),
        _exit_pending=False, _entry_price=entry, _entry_side=None, _entry_leverage=1.0,
        _entry_ns=None, _peak_roe_pct=0.0,
        _closes_1h=[], _closes_4h=[],
        _is_trend_bar=lambda bar: False, _is_signal_bar=lambda bar: True,
        _append_bar=lambda bar: None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_has_pending", "_rebuild_entry_state", "_close_position",
                 "_clear_entry_state", "_manage_open_position", "_position_roe_pct",
                 "_average_entry_price"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, box


def _market_bar(close, ts=0):
    return SimpleNamespace(bar_type="BAR", high=_value(close), low=_value(close), close=_value(close),
                           volume=_value(1.0), ts_event=ts)


def test_restart_rebuilds_entry_state_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=2000.0)
    CLS.on_bar(stub, _market_bar(2000.0, ts=5))
    assert calls == []
    assert stub._entry_price == 2000.0 and stub._entry_side == OrderSide.SELL
    assert stub._entry_leverage == stub.config.max_leverage and stub._entry_ns == 5


def test_rebuilt_roe_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(100.0))
    # ROE stop: price move x max_leverage <= -stop_loss_roe_pct.
    move = stub.config.stop_loss_roe_pct / stub.config.max_leverage
    assert CLS._manage_open_position(stub, _market_bar(100.0 - move), None) is True
    assert calls == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True and stub._entry_price is None


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, box = _bar_stub(pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTR)]
    box["pending"] = False
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False
