import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hourly_ema_rsi_macd_bracket import (
    HourlyEmaRsiMacdBracket,
    HourlyEmaRsiMacdBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HourlyEmaRsiMacdBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HourlyEmaRsiMacdBracket(config)
        self.assertIsNotNone(strategy)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hourly_ema_rsi_macd_bracket import strategy as strategy_module

STRATEGY_CLS = strategy_module.HourlyEmaRsiMacdBracket
CONFIG_CLS = strategy_module.HourlyEmaRsiMacdBracketConfig
SIZING = "_qty"
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_pct",)
PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "INSTR-PERP.BINANCE"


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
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
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, bar_type=None, ts=0):
    return SimpleNamespace(bar_type=bar_type or BAR, high=_price(high), low=_price(low),
                           close=_price(close), open=_price(close if open_ is None else open_),
                           ts_event=ts, ts_init=ts)


def _orders(calls):
    return [c for c in calls if c[0] in ("cancel", "close", "enter", "submit")]


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, snap=(None, 50.0, False, False),
              avg_px_open=100.0, open_positions=None, stop=0.0, short_stop=0.0, d6=None,
              enter_ok=True, qty=1.0):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, is_long=long,
                                  quantity=SimpleNamespace(as_double=lambda: qty))]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}

    def enter(side, price):
        calls.append(("enter", side, price))
        return enter_ok

    order_factory = SimpleNamespace(market=lambda **kw: ("order", kw["order_side"], kw["quantity"],
                                                          kw.get("reduce_only", False)))
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT,
                                  "stoch_short_level": 80.0}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=order_factory,
        submit_order=lambda order: calls.append(("submit",) + order[1:]),
        _exit_pending=False, _deferred_entry=None, _start_short=False,
        _stop_price=stop, _two_x_tp=106.0 if stop else 0.0, _long_partial_done=False,
        _short_stop=short_stop, _short_two_x_tp=94.0 if short_stop else 0.0,
        _short_partial_done=False,
        _d_hist=[d6] + [50.0] * 6 if d6 is not None else [],
        _advance=lambda bar: snap,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=enter,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open", "_set_long_bracket",
                 "_set_short_bracket", "_reset_long_state", "_reset_short_state", "_partial_close"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def test_flat_buy_entry_sets_bracket_only_when_submitted():
    stub, calls, _ = _bar_stub(snap=(None, 50.0, True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.0)]
    assert stub._stop_price == pytest.approx(98.0) and stub._two_x_tp == pytest.approx(106.0)
    stub, calls, _ = _bar_stub(snap=(None, 50.0, True, False), enter_ok=False)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._stop_price == 0.0


def test_sell_signal_closes_long_and_defers_short_until_flat():
    stub, calls, state = _bar_stub(long=True, stop=98.0, d6=85.0, snap=(None, 70.0, False, True))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # long still open
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state.update(positions=[], long=False)
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._short_stop == pytest.approx(102.0)


def test_partial_exit_uses_actual_position_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop=98.0, qty=3.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(107.0, 105.0, 106.0))
    assert _orders(calls) == [("submit", OrderSide.SELL, 1.5, True)]
    assert stub._long_partial_done is True
    assert stub._stop_price == pytest.approx(106.0 * (1 - 0.015))


def test_long_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, stop=98.0, snap=(None, 50.0, True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 97.0, 98.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 97.0, 97.99))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._start_short is True


def test_short_stop_boundary():
    stub, calls, _ = _bar_stub(short=True, short_stop=102.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(103.0, 101.0, 102.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(103.0, 101.0, 102.01))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(205.0, 199.0, 204.0))
    assert _orders(calls) == [] and stub._short_stop == pytest.approx(204.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(205.0, 199.0, 204.01))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, snap=(None, 50.0, True, False))
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and ("enter", OrderSide.BUY, 100.0) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.00001},
    {"take_profit_pct": 1.0},
    {"partial_exit_pct": 101},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))
