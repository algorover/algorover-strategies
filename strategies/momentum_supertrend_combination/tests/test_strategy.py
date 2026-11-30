import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_supertrend_combination import (
    MomentumSupertrendCombination,
    MomentumSupertrendCombinationConfig,
)
from strategies.momentum_supertrend_combination.strategy import _PineAtr, _SignalState


class MomentumSupertrendCombinationTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = MomentumSupertrendCombinationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.momentum_length, 12)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertTrue(config.change_atr)

    def test_momentum_requires_both_source_differences_to_match(self):
        state = _SignalState(2, 1, 1.0, True)
        state.trend = -1
        state.update(10.5, 9.5, 10.0)
        state.update(9.5, 8.5, 9.0)
        state.update(8.5, 7.5, 8.0)
        long_signal, short_signal, trend = state.update(12.5, 11.5, 12.0)

        self.assertEqual((long_signal, short_signal, trend), (True, False, 1))

    def test_short_signal_preserves_source_direction(self):
        state = _SignalState(2, 1, 1.0, True)
        state.update(5.5, 4.5, 5.0)
        state.update(6.5, 5.5, 6.0)
        state.update(7.5, 6.5, 7.0)
        long_signal, short_signal, trend = state.update(2.5, 1.5, 2.0)

        self.assertEqual((long_signal, short_signal, trend), (False, True, -1))

    def test_change_atr_preserves_source_initialization_difference(self):
        pine_atr = _PineAtr(period=2, use_wilder=True)
        simple_tr = _PineAtr(period=2, use_wilder=False)

        self.assertIsNone(pine_atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(simple_tr.update(11.0, 9.0, 10.0))
        self.assertEqual(pine_atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertIsNone(simple_tr.update(13.0, 10.0, 12.0))
        self.assertEqual(simple_tr.update(12.0, 8.0, 9.0), 3.5)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = MomentumSupertrendCombinationConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(strategy_config.warmup_days, strategy_config.momentum_length + 1)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "momentum_supertrend_combination", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, MomentumSupertrendCombinationConfig)
        self.assertIs(descriptor.strategy_cls, MomentumSupertrendCombination)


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

from strategies.momentum_supertrend_combination import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MomentumSupertrendCombination
CONFIG_CLS = strategy_module.MomentumSupertrendCombinationConfig
SIZE_METHOD = "_qty"
SLUG = "momentum-supertrend-combination"
LEGACY_NOTIONAL = 0.639246
INVALID = [{"order_fraction": 0.8}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]
STOP_PCT = 8.0
TICK = 0.1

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




# --- Stop-entry refresh / reversal / loss-exit behaviour (stubbed engine) -------------
# Requires STOP_PCT and TICK (instrument price increment used by the stub).

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_submit_armed"]


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_num(high), low=_num(low), close=_num(close))


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None, quantity=1.5):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)]
                 if (long or short) else [])
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short, "pending": pending}

    def stop_market(**kw):
        return ("stop", kw["order_side"], kw["quantity"], kw["trigger_price"].as_double(),
                kw["reduce_only"])

    def market(**kw):
        return ("market", kw["order_side"], kw["quantity"])

    stub = SimpleNamespace(
        id="S-1",
        instrument=SimpleNamespace(price_increment=_num(TICK), make_price=lambda v: _num(v)),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR,
                               stop_loss_pct=STOP_PCT),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        order_factory=SimpleNamespace(stop_market=stop_market, market=market),
        _exit_pending=False, _deferred_entry=None, _armed=None,
        _signal_side=lambda bar: side,
        _has_pending=lambda: st["pending"],
        _qty=lambda price: 2.0,
        submit_order=lambda order: calls.append(order),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _opens(calls):
    return [c for c in calls if c[0] in ("stop", "market") and not (c[0] == "stop" and c[4])]


def test_flat_signal_submits_sized_stop_entry_one_tick_beyond_bar():
    stub, calls, _ = _bar_stub(side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("stop", OrderSide.BUY, 2.0, pytest.approx(101.0 + TICK), False)]
    stub, calls, _ = _bar_stub(side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("stop", OrderSide.SELL, 2.0, pytest.approx(99.0 - TICK), False)]


def test_stale_stop_is_replaced_only_after_cancel_is_confirmed():
    stub, calls, st = _bar_stub(pending=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",)] and stub._armed is not None
    Strategy.on_order_canceled(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert calls == [("cancel",)]  # still pending: never sized against a live reservation
    st["pending"] = False
    Strategy.on_order_canceled(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert calls[-1][:3] == ("stop", OrderSide.BUY, 2.0) and stub._armed is None


def test_missing_or_same_side_signal_cancels_without_new_exposure():
    stub, calls, _ = _bar_stub(side=None)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",)]
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel",)]


def test_reversal_stop_is_reduce_only_and_opens_only_after_position_closed():
    stub, calls, st = _bar_stub(short=True, side=OrderSide.BUY, quantity=1.5)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("stop", OrderSide.BUY, 1.5, pytest.approx(101.0 + TICK), True)]
    assert not _opens(calls) and stub._deferred_entry[0] == OrderSide.BUY
    st["positions"], st["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert calls[-1] == ("market", OrderSide.BUY, 2.0) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _opens(calls)
    stub, calls, st = _bar_stub(long=True, side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    st["positions"], st["long"], st["pending"] = [], False, True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _opens(calls)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    lower = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert ("close", True) not in calls
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    upper = 100.0 * (100.0 + STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(short=True, side=OrderSide.BUY, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
    assert calls == [("cancel",), ("close", True)] and stub._armed is None


def test_restart_stop_rebuilt_from_average_entry_without_strategy_state():
    lower = 200.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, lower + 0.5, 200.0))
    assert ("close", True) not in calls
    Strategy.on_bar(stub, _market_bar(201.0, lower, 200.0))
    assert calls[-2:] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _opens(calls)


def test_exit_latch_holds_until_flat_then_signal_may_rearm():
    stub, calls, st = _bar_stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _opens(calls)
    Strategy.on_order_canceled(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _opens(calls)
    st["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _opens(calls)[-1][:2] == ("stop", OrderSide.BUY)
