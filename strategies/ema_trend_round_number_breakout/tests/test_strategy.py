from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.ema_trend_round_number_breakout import __all__
from strategies.ema_trend_round_number_breakout.strategy import EmaRoundBreakoutModel


class EmaRoundBreakoutModelTest(unittest.TestCase):
    def test_ema_uses_sma_seed_then_pine_recursive_update(self) -> None:
        model = EmaRoundBreakoutModel(ema_length=3)
        self.assertIsNone(model.update(1.0, 1.0, 1.0, 1.0))
        self.assertIsNone(model.update(2.0, 2.0, 2.0, 2.0))
        seeded = model.update(3.0, 3.0, 3.0, 3.0)
        self.assertIsNotNone(seeded)
        assert seeded is not None
        self.assertEqual(seeded.ema, 2.0)
        updated = model.update(4.0, 4.0, 4.0, 4.0)
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated.ema, 3.0)

    def test_entry_conditions_preserve_source_cross_bar_comparisons(self) -> None:
        bullish = EmaRoundBreakoutModel(ema_length=2)
        bullish.update(8.0, 8.0, 8.0, 8.0)
        bullish.update(10.0, 10.0, 9.0, 9.0)
        long_signal = bullish.update(8.0, 12.0, 8.0, 12.0)
        self.assertIsNotNone(long_signal)
        assert long_signal is not None
        self.assertEqual(long_signal.entry_side, "BUY")

        bearish = EmaRoundBreakoutModel(ema_length=2)
        bearish.update(12.0, 12.0, 12.0, 12.0)
        bearish.update(10.0, 11.0, 10.0, 11.0)
        short_signal = bearish.update(12.0, 12.0, 9.0, 9.0)
        self.assertIsNotNone(short_signal)
        assert short_signal is not None
        self.assertEqual(short_signal.entry_side, "SELL")

    def test_exit_levels_roll_from_the_previous_completed_close(self) -> None:
        model = EmaRoundBreakoutModel(
            ema_length=1,
            stop_loss_percent=1.0,
            take_profit_percent=1.5,
        )
        model.update(100.0, 100.0, 100.0, 100.0)
        take_profit = model.update(100.0, 101.5, 99.5, 100.5)
        self.assertIsNotNone(take_profit)
        assert take_profit is not None
        self.assertTrue(take_profit.exit_long)
        self.assertTrue(take_profit.exit_short)

        stop_loss = model.update(100.5, 100.8, 99.495, 100.0)
        self.assertIsNotNone(stop_loss)
        assert stop_loss is not None
        self.assertTrue(stop_loss.exit_long)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.ema_trend_round_number_breakout as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_and_marketplace_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _V3BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId  # noqa: E402

from strategies.ema_trend_round_number_breakout import strategy as strategy_module  # noqa: E402

BarType = _V3BarType
InstrumentId = _V3InstrumentId
PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.EmaTrendRoundNumberBreakoutStrategy
CONFIG_CLS = strategy_module.EmaTrendRoundNumberBreakoutStrategyConfig
from strategies.ema_trend_round_number_breakout.strategy import EmaRoundBreakoutSignal  # noqa: E402

SIZE_METHOD = "_qty"
SLUG = "ema-trend-round-number-breakout"
LEGACY_NOTIONAL = 2.0
INVALID = [{"order_fraction": 0.3}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"stop_loss_percent": 0.001}, {"take_profit_percent": 0.001},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct", "stop_loss_percent"]
STOP_NAME = "stop_loss_pct"
SIG_LONG = EmaRoundBreakoutSignal(entry_side="BUY", exit_long=False, exit_short=False, ema=1.0)
SIG_SHORT = EmaRoundBreakoutSignal(entry_side="SELL", exit_long=False, exit_short=False, ema=1.0)
SIG_NONE = EmaRoundBreakoutSignal(entry_side=None, exit_long=False, exit_short=False, ema=1.0)
STUB_CONFIG = {"stop_loss_pct": 5.0, "trade_start_ns": 0}
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_stage", "_process_bar", "_position_side"]
STUB_EXTRA = dict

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




# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires module globals: Strategy, SIG_LONG, SIG_SHORT, SIG_NONE, STUB_CONFIG, BOUND,
# STUB_EXTRA (callable returning extra stub attributes).

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close, open_=None, ts=0):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, **STUB_CONFIG),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: SIG_NONE if signals is None else signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
        **STUB_EXTRA(),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=SIG_LONG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SIG_SHORT)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.5))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True, signals=SIG_SHORT)
    Strategy.on_bar(stub2, _market_bar(101.0, 99.5, 100.5))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_uses_actual_average_entry_and_latches_without_entry():
    pct = STUB_CONFIG[STOP_NAME]
    level = 100.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _bar_stub(long=True, signals=SIG_SHORT, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, level + 0.01, level + 0.5))
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _bar_stub(long=True, signals=SIG_SHORT, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, level, level + 0.5))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    pct = STUB_CONFIG[STOP_NAME]
    level = 100.0 * (100.0 + pct) / 100.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(level - 0.01, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    Strategy.on_bar(stub, _market_bar(level, 99.0, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    # After a restart the stop is rebuilt from the cached avg_px_open every bar; a net
    # position without a strategy position record cannot be protected and is closed.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG_LONG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=SIG_LONG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not _entries(calls) and not [c for c in calls if c[0] == "close"]


def test_rolling_source_exit_latches_without_entry():
    rolling = EmaRoundBreakoutSignal(entry_side="SELL", exit_long=True, exit_short=False, ema=1.0)
    stub, calls, _ = _bar_stub(long=True, signals=rolling)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_historical_bars_only_warm_up():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signals=SIG_SHORT)
    Strategy._process_bar(stub, _market_bar(101.0, 99.5, 100.0), allow_orders=False)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
