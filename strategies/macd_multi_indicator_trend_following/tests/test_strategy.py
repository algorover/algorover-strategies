from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_multi_indicator_trend_following as strategy_package
from strategies.macd_multi_indicator_trend_following.strategy import MacdMultiIndicatorTrendFollowingConfig
from strategies.macd_multi_indicator_trend_following.strategy import _SmoothedMovingAverage
from strategies.macd_multi_indicator_trend_following.strategy import exit_requested
from strategies.macd_multi_indicator_trend_following.strategy import session_contains
from strategies.macd_multi_indicator_trend_following.strategy import trend_direction


def event_ns(hour: int, minute: int) -> int:
    """Return a UTC bar-close timestamp for focused session tests."""
    value = datetime(2026, 8, 14, hour, minute, tzinfo=timezone.utc)
    return int(value.timestamp() * 1_000_000_000)


class SignalRulesTest(unittest.TestCase):
    def test_long_and_short_require_all_fmz_filters(self) -> None:
        common = {
            "ema": 100.0,
            "jaw": 101.0,
            "lips": 102.0,
            "in_entry_session": True,
        }
        self.assertEqual(
            trend_direction(histogram=1.0, close=104.0, low=103.0, high=105.0, **common),
            "LONG",
        )
        self.assertEqual(
            trend_direction(
                histogram=-1.0,
                close=96.0,
                low=95.0,
                high=97.0,
                ema=100.0,
                jaw=99.0,
                lips=98.0,
                in_entry_session=True,
            ),
            "SHORT",
        )
        self.assertIsNone(
            trend_direction(histogram=1.0, close=104.0, low=101.5, high=105.0, **common),
        )

    def test_exit_rules_preserve_direction_and_lips_condition(self) -> None:
        self.assertTrue(
            exit_requested(
                position="LONG",
                close=99.0,
                lips=100.0,
                histogram=1.0,
                in_exit_session=False,
            ),
        )
        self.assertTrue(
            exit_requested(
                position="SHORT",
                close=99.0,
                lips=100.0,
                histogram=0.0,
                in_exit_session=False,
            ),
        )
        self.assertFalse(
            exit_requested(
                position="LONG",
                close=101.0,
                lips=100.0,
                histogram=1.0,
                in_exit_session=False,
            ),
        )

    def test_session_uses_30_minute_bar_open_time(self) -> None:
        self.assertTrue(
            session_contains(
                event_ns(10, 0),
                bar_minutes=30,
                start_minute=9 * 60 + 20,
                end_minute=15 * 60 + 15,
            ),
        )
        self.assertFalse(
            session_contains(
                event_ns(9, 30),
                bar_minutes=30,
                start_minute=9 * 60 + 20,
                end_minute=15 * 60 + 15,
            ),
        )

    def test_smma_seeds_with_sma_then_uses_recursive_update(self) -> None:
        average = _SmoothedMovingAverage(3)
        for value in (1.0, 2.0, 3.0):
            average.update_raw(value)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)
        average.update_raw(5.0)
        self.assertEqual(average.value, 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMultiIndicatorTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            ema_length=200,
            jaw_length=13,
            teeth_length=8,
            lips_length=5,
            jaw_offset=8,
            teeth_offset=5,
            lips_offset=3,
            simple_oscillator=False,
            simple_signal=False,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.ema_length, 200)
        self.assertEqual(config.lips_offset, 3)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMultiIndicatorTrendFollowingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.ema_length * 30)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_multi_indicator_trend_following", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdMultiIndicatorTrendFollowing")
        self.assertEqual(descriptor.config_cls.__name__, "MacdMultiIndicatorTrendFollowingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdMultiIndicatorTrendFollowing", "MacdMultiIndicatorTrendFollowingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-multi-indicator-trend-following")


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

from strategies.macd_multi_indicator_trend_following import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdMultiIndicatorTrendFollowing
CONFIG_CLS = strategy_module.MacdMultiIndicatorTrendFollowingConfig
SIZE_METHOD = "_qty"
SLUG = "macd-multi-indicator-trend-following"
LEGACY_NOTIONAL = 0.0122266
INVALID = [{"order_fraction": 0.02}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"simple_signal": True}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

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




# --- Reversal / loss-exit behaviour ------------------------------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_risk_exit", "_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_position", "_stage",
         "_has_pending_orders"]


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        pending_exit_price=101.0, pending_exit_side="LONG" if long else None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda direction, price: calls.append(("enter", direction, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_direction_enters_directly():
    stub, calls, _ = _stub()
    stub._stage("LONG", 100.0, "FLAT")
    assert calls == [("enter", "LONG", 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _stub(short=True)
    stub._stage("LONG", 100.0, "SHORT")
    assert calls == [("close", True)] and stub._deferred_entry == ("LONG", 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", "LONG", 100.0) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True)
    stub._stage("SHORT", 100.0, "LONG")
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _stub(long=True, pending=True)
    stub2._stage("SHORT", 100.0, "LONG")
    st2["positions"], st2["long"] = [], False
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    assert stub._risk_exit(low=92.01, high=100.0) is False and not calls
    assert stub._risk_exit(low=92.0, high=100.0) is True  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert stub.pending_exit_price is None and stub.pending_exit_side is None
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    assert stub._risk_exit(low=100.0, high=108.0) is True
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert stub._risk_exit(low=99.0, high=101.0) is True
    assert ("close", True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_and_nothing_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    assert stub._risk_exit(low=99.0, high=101.0) is True
    stub._has_pending = lambda: False
    assert stub._risk_exit(low=99.0, high=101.0) is False and stub._exit_pending is False


def _warm_strategy():
    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.objects import Price, Quantity

    strategy = Strategy(_config())
    bar = None
    for index in range(260):
        close = 20.0 + 0.01 * index
        bar = Bar(bar_type=BAR, open=Price.from_str(f"{close:.3f}"),
                  high=Price.from_str(f"{close + 0.2:.3f}"), low=Price.from_str(f"{close - 0.2:.3f}"),
                  close=Price.from_str(f"{close:.3f}"), volume=Quantity.from_str("10"),
                  ts_event=index, ts_init=index)
        strategy._process_bar(bar, trade=False)
    staged = []
    strategy._stage = lambda direction, price, position: staged.append((direction, position))
    strategy._fill_pending_exit = lambda **kw: None
    strategy._position = lambda: "SHORT"
    return strategy, bar, staged


def test_bar_with_exit_in_progress_or_pending_order_does_not_stage_entry():
    with patch.object(strategy_module, "trend_direction", return_value="LONG"):
        strategy, bar, staged = _warm_strategy()
        strategy._has_pending_orders = lambda: False
        strategy._risk_exit = lambda **kw: False
        strategy._process_bar(bar, trade=True)
        assert staged == [("LONG", "SHORT")]
        strategy._risk_exit = lambda **kw: True
        strategy._process_bar(bar, trade=True)
        assert len(staged) == 1
        strategy._risk_exit = lambda **kw: False
        strategy._has_pending_orders = lambda: True
        strategy._process_bar(bar, trade=True)
        assert len(staged) == 1
