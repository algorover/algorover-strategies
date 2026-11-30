from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_td_reversal.strategy import MomentumTdReversal
from strategies.momentum_td_reversal.strategy import MomentumTdReversalConfig
from strategies.momentum_td_reversal.strategy import PointExitState
from strategies.momentum_td_reversal.strategy import TdReversalState


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_config(**overrides) -> MomentumTdReversalConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "bars_count": 9,
        "use_linear_regression": False,
        "linear_regression_length": 13,
        "take_profit_points": 0,
        "stop_loss_points": 0,
        "trailing_stop_points": 100,
        "trailing_offset_points": 0,
        "warmup_days": 1,
    }
    values.update(overrides)
    return MomentumTdReversalConfig(**values)


class TdReversalStateTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = MomentumTdReversal(make_config())
        self.assertEqual(strategy.config.bars_count, 9)
        self.assertFalse(strategy.config.use_linear_regression)
        self.assertEqual(strategy.config.linear_regression_length, 13)
        self.assertEqual(strategy.config.take_profit_points, 0)
        self.assertEqual(strategy.config.stop_loss_points, 0)
        self.assertEqual(strategy.config.trailing_stop_points, 100)
        self.assertEqual(strategy.config.trailing_offset_points, 0)

    def test_long_setup_fires_at_source_count_and_overshoots(self) -> None:
        state = TdReversalState(bars_count=2, use_linear_regression=False, lr_length=3)
        closes = [10, 10, 10, 10, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        signals = [state.update(float(value)) for value in closes]
        counts = [
            signal.bars_since_above
            for signal in signals
            if signal is not None and signal.long_entry
        ]
        self.assertEqual(counts, [2, 6, 7, 8, 9])

    def test_short_setup_preserves_missing_count_plus_five(self) -> None:
        state = TdReversalState(bars_count=2, use_linear_regression=False, lr_length=3)
        closes = [10, 10, 10, 10, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        signals = [state.update(float(value)) for value in closes]
        counts = [
            signal.bars_since_below
            for signal in signals
            if signal is not None and signal.short_entry
        ]
        self.assertEqual(counts, [2, 6, 8, 9])

    def test_linear_regression_endpoint_matches_linear_series(self) -> None:
        state = TdReversalState(bars_count=2, use_linear_regression=True, lr_length=3)
        signals = [state.update(float(value)) for value in range(1, 8)]
        signal = signals[-1]
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertAlmostEqual(signal.source, 7.0)


class PointExitStateTests(unittest.TestCase):
    def test_long_trailing_stop_uses_prior_best_price(self) -> None:
        state = PointExitState(0, 0, 10, 0)
        state.activate(1, 100.0)
        self.assertIsNone(state.evaluate(high=115.0, low=95.0, tick_size=1.0))
        self.assertEqual(state.evaluate(high=116.0, low=105.0, tick_size=1.0), "trailing_stop")

    def test_fixed_stop_precedes_profit_when_both_are_crossed(self) -> None:
        state = PointExitState(10, 5, 0, 0)
        state.activate(-1, 100.0)
        self.assertEqual(state.evaluate(high=106.0, low=89.0, tick_size=1.0), "stop_loss")


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = MomentumTdReversalConfig(**strategy_values)
        MomentumTdReversal(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "momentum_td_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumTdReversalConfig)
        self.assertIs(descriptor.strategy_cls, MomentumTdReversal)

    def test_invalid_risk_and_warmup_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MomentumTdReversal(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            MomentumTdReversal(make_config(trailing_stop_points=-1))
        with self.assertRaises(ValueError):
            MomentumTdReversal(make_config(trailing_stop_points=0))
        with self.assertRaises(ValueError):
            MomentumTdReversal(make_config(warmup_days=0))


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

from strategies.momentum_td_reversal import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MomentumTdReversal
CONFIG_CLS = strategy_module.MomentumTdReversalConfig
SIZE_METHOD = "_qty"
SLUG = "momentum-td-reversal"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 1.5}, {"trailing_stop_points": 0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
           {"order_fraction": 0.8, "max_total_exposure_fraction": 0.5}]
STOP_PARAMS = ["trailing_stop_points"]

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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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




# --- Reversal / point-exit behaviour (stubbed engine) --------------------------------
from strategies.momentum_td_reversal.strategy import TdReversalSignal  # noqa: E402

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
LONG = TdReversalSignal(100.0, True, False, None, None)
SHORT = TdReversalSignal(100.0, False, True, None, None)


def _bar(high, low, close):
    num = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=num(high), low=num(low), close=num(close))


def _stub(*, side=0, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if side else []
    st = {"positions": positions if open_positions is None else open_positions, "side": side}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        signal_state=SimpleNamespace(update=lambda close: signal),
        exit_state=strategy_module.PointExitState(
            cfg["take_profit_points"], cfg["stop_loss_points"],
            cfg["trailing_stop_points"], cfg["trailing_offset_points"]),
        _exit_pending=False, _deferred_entry=None, _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_avg_entry", "_is_flat", "_stage", "_current_side"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _stub(signal=LONG)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _stub(signal=SHORT)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _stub(side=-1, signal=LONG)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["side"] = [], 0
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub.exit_state.side == 0


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(side=1, signal=SHORT)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _stub(side=1, signal=SHORT)
    Strategy.on_bar(stub2, _bar(100.5, 99.5, 100.0))
    st2["positions"], st2["side"] = [], 0
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_trailing_stop_from_actual_average_entry_exits_and_latches():
    distance = _preset()["strategy"]["trailing_stop_points"] * 0.1
    stub, calls, _ = _stub(side=1, avg_px_open=200.0)
    Strategy.on_bar(stub, _bar(200.0, 200.0 - distance + 0.01, 200.0))
    assert not calls and stub.exit_state.entry_price == 200.0
    Strategy.on_bar(stub, _bar(200.0, 200.0 - distance - 0.01, 195.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, avg_px_open=200.0, signal=SHORT)
    Strategy.on_bar(stub, _bar(200.0 + distance + 0.01, 199.0, 200.0))
    assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(side=1, open_positions=[], signal=LONG)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _stub(pending=True, signal=LONG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _stub(side=1, signal=LONG, avg_px_open=100.0)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert not calls
