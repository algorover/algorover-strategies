"""Strategy Refactor V3 contract tests for macd_cross_period_trading_strategy."""

LEGACY_NOTIONAL = 0.0122266
STOP_PARAMS = ("fixed_stop_loss_pct", "atr_multiplier")
INVALID_OVERRIDES = [{"fixed_stop_loss_pct": 0.05}, {"fixed_stop_loss_pct": 100.0}, {"atr_multiplier": 0.05}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.macd_cross_period_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdCrossPeriodTradingStrategy
CFG = strategy_module.MacdCrossPeriodTradingStrategyConfig
SLUG = "macd-cross-period-trading-strategy"
SIZER = "_quantity"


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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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



INSTR = "HYPEUSDT-PERP.BINANCE"
BOUND = ("_latch_exit", "_risk_exit", "_open_positions", "_exit_long", "_manage_long")


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTR, "bar_type": "BAR"}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        atr=SimpleNamespace(value=1.0),
        _exit_pending=False, _deferred_entry=None,
        entry_high=None, entry_price=None, trailing_peak=None,
        _has_pending_orders=lambda: state["pending"],
        _process_bar=lambda bar, trade: calls.append(("process", trade)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(close=100.0):
    return SimpleNamespace(bar_type="BAR", close=_value(close))


def test_flat_bar_processes_normally():
    stub, calls, _ = _stub()
    CLS.on_bar(stub, _market_bar())
    assert calls == [("process", True)]


def test_restart_rebuilds_fixed_stop_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    pct = stub.config.fixed_stop_loss_pct
    stub._manage_long(close=200.0, high=201.0, low=199.0)
    assert stub.entry_price == 200.0 and stub.entry_high == 201.0
    assert calls == []
    stub._manage_long(close=200.0 * (1 - pct / 100.0) - 0.01, high=199.0, low=180.0)
    assert calls == [("cancel", INSTR), ("close", INSTR, True)]
    assert stub._exit_pending is True and stub.entry_price is None


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    stub._exit_long()
    calls.clear()
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTR), ("close", INSTR, True), ("process", False)]
    state.update(long=False, positions=[], pending=True)
    calls.clear()
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTR), ("process", False)] and stub._exit_pending is True
    state["pending"] = False
    calls.clear()
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTR), ("process", True)] and stub._exit_pending is False


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTR), ("close", INSTR, True), ("process", False)]


def test_unexpected_short_is_closed():
    stub, calls, _ = _stub(short=True)
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTR), ("close", INSTR, True), ("process", False)]


def test_entry_goes_through_sizing_and_skips_rejection():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTR),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=submitted.append, _quantity=lambda price: None,
        entry_high=None, entry_price=None, trailing_peak=None,
    )
    CLS._enter_long(stub, entry_high=101.0, entry_price=100.0)
    assert submitted == [] and stub.entry_price is None
    stub._quantity = lambda price: 5.0
    CLS._enter_long(stub, entry_high=101.0, entry_price=100.0)
    assert submitted[0]["quantity"] == 5.0 and stub.entry_price == 100.0
