from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.ma99_touch_dynamic_stop_loss import MA99TouchDynamicStopLoss
from strategies.ma99_touch_dynamic_stop_loss import MA99TouchDynamicStopLossConfig
from strategies.ma99_touch_dynamic_stop_loss.strategy import MA99TouchSignal


class MA99TouchSignalTest(unittest.TestCase):
    def test_waits_for_complete_sma_window(self) -> None:
        signal = MA99TouchSignal(3)
        self.assertIsNone(signal.update(high=2.0, low=0.0, close=1.0).moving_average)
        self.assertIsNone(signal.update(high=3.0, low=1.0, close=2.0).moving_average)
        decision = signal.update(high=4.0, low=2.0, close=3.0)
        self.assertEqual(decision.moving_average, 2.0)

    def test_touch_preserves_long_and_short_direction(self) -> None:
        long_signal = MA99TouchSignal(2)
        long_signal.update(high=10.0, low=10.0, close=10.0)
        self.assertEqual(long_signal.update(high=12.0, low=10.0, close=12.0).action, "LONG")

        short_signal = MA99TouchSignal(2)
        short_signal.update(high=10.0, low=10.0, close=10.0)
        self.assertEqual(short_signal.update(high=10.0, low=8.0, close=8.0).action, "SHORT")

    def test_long_stop_requires_two_consecutive_closes_below_entry_sma(self) -> None:
        signal = MA99TouchSignal(2)
        signal.update(high=10.0, low=10.0, close=10.0)
        signal.update(high=12.0, low=10.0, close=12.0)
        self.assertIsNone(signal.update(high=9.0, low=8.0, close=9.0).action)
        self.assertEqual(signal.update(high=8.0, low=7.0, close=8.0).action, "CLOSE")

    def test_short_stop_confirmation_resets_after_recovery(self) -> None:
        signal = MA99TouchSignal(2)
        signal.update(high=10.0, low=10.0, close=10.0)
        signal.update(high=10.0, low=8.0, close=8.0)
        self.assertIsNone(signal.update(high=11.0, low=10.5, close=11.0).action)
        self.assertIsNone(signal.update(high=9.0, low=8.0, close=9.0).action)
        self.assertIsNone(signal.update(high=11.5, low=11.0, close=11.0).action)
        self.assertEqual(signal.update(high=12.0, low=11.6, close=12.0).action, "CLOSE")

    def test_same_side_touch_refreshes_stop_to_current_sma(self) -> None:
        signal = MA99TouchSignal(2)
        signal.update(high=10.0, low=10.0, close=10.0)
        signal.update(high=12.0, low=10.0, close=12.0)
        refreshed = signal.update(high=14.0, low=11.0, close=14.0)
        self.assertEqual(refreshed.action, "LONG")
        self.assertEqual(signal.stop_price, 13.0)

    def test_position_reset_retains_warmed_sma_values(self) -> None:
        signal = MA99TouchSignal(2)
        signal.update(high=10.0, low=10.0, close=10.0)
        signal.update(high=12.0, low=10.0, close=12.0)
        signal.reset_position()
        decision = signal.update(high=14.0, low=13.1, close=14.0)
        self.assertEqual(decision.moving_average, 13.0)
        self.assertIsNone(signal.position_side)


class PackageExportTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.ma99_touch_dynamic_stop_loss as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [MA99TouchDynamicStopLossConfig])
        self.assertEqual(strategies, [MA99TouchDynamicStopLoss])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.ma99_touch_dynamic_stop_loss import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MA99TouchDynamicStopLoss
CONFIG_CLS = strategy_module.MA99TouchDynamicStopLossConfig
SIZE_METHOD = "_qty"
SLUG = "ma99-touch-dynamic-stop-loss"
LEGACY_NOTIONAL = 0.1
INVALID = [{"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = []

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Reversal / exit behaviour (stubbed engine) --------------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_process_bar", "_latch_exit", "_is_flat", "_stage"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=0,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, action=None, side=None):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "long": long, "short": short}
    signal = SimpleNamespace(position_side=side,
                             update=lambda **kw: strategy_module.SignalDecision(action, 100.0))
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal=signal,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending, _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _run(stub, close=100.0):
    stub._process_bar(_market_bar(close + 1.0, close - 1.0, close), allow_orders=True)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_touch_enters_with_single_target_quantity():
    stub, calls, _ = _bar_stub(action="LONG", side="LONG")
    _run(stub)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(action="SHORT", side="SHORT")
    _run(stub)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, action="LONG", side="LONG")
    _run(stub)
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)  # still exposed
    stub, calls, state = _bar_stub(short=True, action="LONG", side="LONG")
    _run(stub)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_two_close_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _bar_stub(long=True, action="CLOSE", side=None)
    _run(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_open_position_without_signal_state_is_closed():
    stub, calls, _ = _bar_stub(short=True, action=None, side=None)
    _run(stub)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, action="LONG", side="LONG")
    stub._exit_pending = True
    _run(stub)
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = stub._has_pending_orders = lambda: False
    _run(stub)
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_touch_and_pending_orders_never_add_exposure():
    stub, calls, _ = _bar_stub(long=True, action="LONG", side="LONG")
    _run(stub)
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, action="LONG", side="LONG")
    _run(stub)
    assert not calls


def test_historical_bars_never_trade():
    stub, calls, _ = _bar_stub(action="LONG", side="LONG")
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=False)
    assert not calls


if __name__ == "__main__":
    unittest.main()
