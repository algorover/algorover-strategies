from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_reloaded_strategy import __all__
from strategies.macd_reloaded_strategy.strategy import MacdReloadedStrategy
from strategies.macd_reloaded_strategy.strategy import MacdReloadedStrategyConfig
from strategies.macd_reloaded_strategy.strategy import _MacdReloaded
from strategies.macd_reloaded_strategy.strategy import _Vidya
from strategies.macd_reloaded_strategy.strategy import histogram_cross


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_representable_fmz_defaults(self) -> None:
        config = MacdReloadedStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"
            ),
            fast_period=12,
            slow_period=26,
            signal_period=9,
            warmup_days=7,
        )
        self.assertEqual(config.fast_period, 12)
        self.assertEqual(config.slow_period, 26)
        self.assertEqual(config.signal_period, 9)

    def test_vidya_matches_fmz_recurrence_for_monotonic_input(self) -> None:
        indicator = _Vidya(3)
        for value in range(1, 11):
            indicator.update_raw(float(value))

        expected = 0.0
        alpha = 2.0 / 4.0
        for value in range(9, 11):
            expected = alpha * value + (1.0 - alpha) * expected
        self.assertAlmostEqual(indicator.value, expected)
        self.assertTrue(indicator.initialized)


class SignalAndLifecycleTest(unittest.TestCase):
    def test_histogram_cross_preserves_long_and_short_direction(self) -> None:
        self.assertEqual(histogram_cross(-0.5, 0.25), "LONG")
        self.assertEqual(histogram_cross(0.5, -0.25), "SHORT")
        self.assertIsNone(histogram_cross(0.5, 0.0))

    def test_indicator_reset_clears_all_state(self) -> None:
        indicator = _MacdReloaded(12, 26, 9)
        for close in range(12):
            indicator.update_raw(float(close))
        indicator.reset()
        self.assertFalse(indicator.initialized)
        self.assertIsNone(indicator.previous_histogram)
        self.assertEqual(indicator.histogram, 0.0)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["MacdReloadedStrategy", "MacdReloadedStrategyConfig"],
        )
        self.assertTrue(issubclass(MacdReloadedStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdReloadedStrategy, Strategy))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MacdReloadedStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            signal_period=strategy["signal_period"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertLess(config.fast_period, config.slow_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy["bar_type"],
        )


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

from strategies.macd_reloaded_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdReloadedStrategy
CONFIG_CLS = strategy_module.MacdReloadedStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-reloaded-strategy"
LEGACY_NOTIONAL = 10.0 * 0.000061133
INVALID = [{"order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"fast_period": 30}]
STOP_PARAMS = ["stop_loss_pct"]
STOP_PCT = 5.0
STUB_CONFIG = {"stop_loss_pct": 5.0}
SHORT_STOP_TEST = True
BOUND = ["_stop_hit", "_latch_exit", "_is_flat"]
STUB_EXTRA = dict


def SIG(kind):
    return {"long": "LONG", "short": "SHORT"}.get(kind)


def test_fixed_quantity_mapping_meets_venue_minimum_notional():
    cfg = _preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional == pytest.approx(61.133)
    assert notional >= 5.0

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
# Requires module globals: Strategy, SIG (callable: "long" | "short" | "none" -> signals),
# STOP_PCT, STUB_CONFIG, BOUND (strategy methods bound onto the stub), STUB_EXTRA
# (callable -> extra stub attributes), SHORT_STOP_TEST (bool).

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _market_bar(high, low, close, ts=0):
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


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
        _advance=lambda *a, **k: SIG("none") if signals is None else signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        **STUB_EXTRA(),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("enter", OrderSide.BUY, 100.2)]
    stub, calls, _ = _bar_stub(signals=SIG("short"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("enter", OrderSide.SELL, 100.2)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=SIG("long"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.2)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.2)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True, signals=SIG("short"))
    Strategy.on_bar(stub2, _market_bar(100.5, 99.9, 100.2))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_uses_actual_average_entry_and_latches_without_entry():
    level = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"), avg_px_open=100.0)
    stub._advance = lambda *a, **k: SIG("none")
    Strategy.on_bar(stub, _market_bar(100.5, level + 0.01, level + 0.5))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, level, level + 0.5))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    if not SHORT_STOP_TEST:
        pytest.skip("source closes shorts on the next bar; covered by a dedicated test")
    level = 100.0 * (100.0 + STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(level - 0.01, 99.9, 100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    Strategy.on_bar(stub, _market_bar(level, 99.9, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    # After a restart the stop is rebuilt from the cached avg_px_open; a net position
    # without a usable strategy position record cannot be protected and is closed.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("long"))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not _entries(calls) and not [c for c in calls if c[0] == "close"]


def test_pending_order_blocks_new_entry():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not calls
