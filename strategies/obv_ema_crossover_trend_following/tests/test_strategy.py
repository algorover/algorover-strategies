import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.obv_ema_crossover_trend_following import ObvEmaCrossoverTrendFollowing
from strategies.obv_ema_crossover_trend_following import ObvEmaCrossoverTrendFollowingConfig
from strategies.obv_ema_crossover_trend_following.strategy import AdjustedObvEmaSignal


class AdjustedObvEmaSignalTests(unittest.TestCase):
    def test_source_defaults_produce_both_crossover_directions(self):
        signal = AdjustedObvEmaSignal(
            atr_period=3,
            atr_multiplier=1.0,
            fast_ema_period=6,
            slow_ema_period=24,
        )
        closes = [100.0, 100.0, 100.0] + list(range(101, 131)) + list(range(129, 79, -1))
        results = [
            signal.update(close + 1.0, close - 1.0, close, 10.0)
            for close in closes
        ]
        self.assertIn((True, False), results)
        self.assertIn((False, True), results)

    def test_adjusted_obv_uses_volume_squared_over_atr(self):
        signal = AdjustedObvEmaSignal(atr_period=1, atr_multiplier=1.0, fast_ema_period=1, slow_ema_period=2)
        signal.update(101.0, 99.0, 100.0, 10.0)
        crosses_up, crosses_down = signal.update(102.0, 100.0, 101.0, 10.0)
        self.assertAlmostEqual(signal.obv, 50.0)
        self.assertFalse(crosses_up)
        self.assertFalse(crosses_down)

    def test_source_atr_multiplier_is_inert(self):
        first = AdjustedObvEmaSignal(1, 1.0, 1, 2)
        second = AdjustedObvEmaSignal(1, 9.0, 1, 2)
        bars = [(101.0, 99.0, 100.0, 10.0), (102.0, 100.0, 101.0, 10.0)]
        for bar in bars:
            first.update(*bar)
            second.update(*bar)
        self.assertEqual(first.obv, second.obv)


class PackageTests(unittest.TestCase):
    def test_config_constructs_with_fmz_defaults(self):
        config = ObvEmaCrossoverTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period=3,
            atr_multiplier=1.0,
            slow_ema_period=24,
            fast_ema_period=6,
            stop_loss_pct=3.0,
            take_profit_pct=5000.0,
        )
        strategy = ObvEmaCrossoverTrendFollowing(config)
        self.assertEqual(strategy.config.stop_loss_pct, 3.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = ObvEmaCrossoverTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("obv_ema_crossover_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.obv_ema_crossover_trend_following import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.ObvEmaCrossoverTrendFollowing
SLUG = "obv-ema-crossover-trend-following"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.ObvEmaCrossoverTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 1.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'stop_loss_pct': 0.001},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




OTHER_BAR = BarType.from_str(V3_INSTRUMENT + "-12-HOUR-LAST-EXTERNAL")
BOUND = ("_stop_hit", "_latch_exit", "_is_flat", "_strategy_entry", "_bracket_hit", "_restore_brackets", "_restore_bracket", "_restore_take_profit", "_restore_stops", "_bracket_levels",
         "_manage_brackets", "_manage_exits", "_arm_brackets", "_arm_bracket", "_arm_entry", "_clear_brackets",
         "_clear_bracket", "_reset_position_state", "_open", "_risk_exit", "_partial_close")


def _v3stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **attrs):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=10.0, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: raw),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    for name in BOUND:
        if hasattr(CLS, name):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def _mbar(high, low, close, bar_type=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=bar_type or V3_BAR, high=value(high), low=value(low),
                           close=value(close), open=value(close), volume=value(1.0), ts_event=0)


def _closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


LONG_SIG, SHORT_SIG, NO_SIG = (True, False), (False, True), (False, False)
STOP_PCT = 3.0


def _ostub(signals, *, stop_open=True, **kw):
    stub, calls, state = _v3stub(_advance=lambda bar, trade: signals, _has_inflight_orders=lambda: False, **kw)
    state["orders"] = [SimpleNamespace(is_reduce_only=True)] if stop_open else []
    stub.cache.orders_open = lambda **k: state["orders"]
    stub._submit_stop = lambda side, qty, price: calls.append(("stop", side, qty, round(price, 6)))
    for name in ("_ensure_stop", "_has_open_stop"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flat_signals_enter_both_sides():
    stub, calls, _ = _ostub(LONG_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _ostub(SHORT_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_cancels_stop_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _ostub(LONG_SIG, short=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    CLS.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state = _ostub(SHORT_SIG, long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _ostub(SHORT_SIG, long=True)
    CLS.on_bar(stub2, _mbar(101.0, 99.0, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    CLS.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_restart_position_stop_rebuilt_from_avg_px_open_reduce_only():
    stub, calls, _ = _ostub(NO_SIG, long=True, avg_px_open=200.0, stop_open=False)
    CLS.on_bar(stub, _mbar(201.0, 195.0, 196.0))
    assert calls == [("stop", OrderSide.SELL, 10.0, round(200.0 * (1 - STOP_PCT / 100), 6))]
    stub, calls, _ = _ostub(NO_SIG, short=True, avg_px_open=200.0, stop_open=False)
    CLS.on_bar(stub, _mbar(201.0, 195.0, 204.0))
    assert calls == [("stop", OrderSide.BUY, 10.0, round(200.0 * (1 + STOP_PCT / 100), 6))]


def test_rebuilt_stop_already_breached_is_latched_closed():
    stub, calls, _ = _ostub(NO_SIG, long=True, avg_px_open=100.0, stop_open=False)
    CLS.on_bar(stub, _mbar(101.0, 96.0, 100.0 - STOP_PCT))
    assert calls == LATCHED and stub._exit_pending is True


def test_existing_stop_is_not_duplicated():
    stub, calls, _ = _ostub(NO_SIG, long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(101.0, 96.0, 96.5))
    assert calls == []


def test_restart_position_without_strategy_record_is_latched_closed():
    stub, calls, _ = _ostub(NO_SIG, long=True, open_positions=[])
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _ostub(LONG_SIG, pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _ostub(LONG_SIG, long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []


def test_entry_fill_places_reduce_only_stop_from_fill_price():
    placed = []
    stub = SimpleNamespace(_entry_order_id="E-1", _stop_order_id=None,
                           config=SimpleNamespace(stop_loss_pct=STOP_PCT),
                           _submit_stop=lambda side, qty, price: placed.append((side, qty, round(price, 6))))
    event = SimpleNamespace(client_order_id="E-1", order_side=OrderSide.BUY,
                            last_px=SimpleNamespace(as_double=lambda: 100.0), last_qty=5.0)
    CLS.on_order_filled(stub, event)
    assert placed == [(OrderSide.SELL, 5.0, round(100.0 * (1 - STOP_PCT / 100), 6))]
    source = (PACKAGE / "strategy.py").read_text()
    assert "reduce_only=True,\n        )\n        self._stop_order_id = stop.client_order_id" in source


if __name__ == "__main__":
    unittest.main()
