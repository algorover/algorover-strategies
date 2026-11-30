from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_tracking_adx_strategy import RsiTrackingAdxStrategy
from strategies.rsi_tracking_adx_strategy import RsiTrackingAdxStrategyConfig
from strategies.rsi_tracking_adx_strategy.strategy import PineAdx
from strategies.rsi_tracking_adx_strategy.strategy import PineRsi
from strategies.rsi_tracking_adx_strategy.strategy import evaluate_source_logic


class IndicatorTest(unittest.TestCase):
    def test_rsi_reaches_source_extremes(self) -> None:
        rising = PineRsi(14)
        falling = PineRsi(9)
        rising_value = None
        falling_value = None
        for index in range(16):
            rising_value = rising.update(100.0 + index)
            falling_value = falling.update(100.0 - index)
        self.assertEqual(rising_value, 100.0)
        self.assertEqual(falling_value, 0.0)

    def test_adx_initializes_after_both_wilder_windows(self) -> None:
        adx = PineAdx(14, 14)
        values = [adx.update(101.0 + index, 99.0 + index, 100.0 + index) for index in range(28)]
        self.assertIsNone(values[26])
        self.assertEqual(values[27], 100.0)


class SourceLogicTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = RsiTrackingAdxStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.order_fraction, 0.00061133)
        self.assertEqual(config.warmup_days, 30)

    def test_strong_adx_rise_enters_below_rsi_85(self) -> None:
        decision = evaluate_source_logic(
            current_sma=101.0,
            previous_sma=100.0,
            adx_change=0.21,
            entry_rsi=84.9,
            exit_rsi=70.0,
            true_range=2.0,
        )
        self.assertTrue(decision.enter_long)
        self.assertEqual(decision.stop_kind, None)

    def test_mild_adx_rise_closes_overbought_long(self) -> None:
        decision = evaluate_source_logic(100.0, 100.0, 0.1, 60.0, 75.1, 2.0)
        self.assertTrue(decision.close_long)

    def test_exact_adx_boundary_does_not_match_either_branch(self) -> None:
        decision = evaluate_source_logic(101.0, 100.0, 0.2, 40.0, 80.0, 2.0)
        self.assertFalse(decision.enter_long)
        self.assertFalse(decision.close_long)
        self.assertIsNone(decision.stop_kind)

    def test_falling_sma_stop_replaces_strong_adx_stop(self) -> None:
        decision = evaluate_source_logic(99.0, 100.0, 0.3, 60.0, 80.0, 2.0)
        self.assertEqual(decision.stop_kind, "ABSOLUTE")
        self.assertEqual(decision.stop_value, 99.0)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            RsiTrackingAdxStrategy(
                RsiTrackingAdxStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = RsiTrackingAdxStrategyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "rsi_tracking_adx_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiTrackingAdxStrategy)
        self.assertIs(descriptor.config_cls, RsiTrackingAdxStrategyConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_tracking_adx_strategy import strategy as strategy_module
from strategies.rsi_tracking_adx_strategy.strategy import RsiTrackingAdxStrategy, RsiTrackingAdxStrategyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-tracking-adx-strategy"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrackingAdxStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiTrackingAdxStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrackingAdxStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrackingAdxStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.00061133)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
from strategies.rsi_tracking_adx_strategy.strategy import SignalDecision


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, decision=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), pending_stop=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: decision or SignalDecision(),
        _has_pending_orders=lambda: pending,
        _replace_stop=lambda d: calls.append(("replace",)),
        _submit_entry=lambda price: calls.append(("enter", price)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._close_long = MethodType(RsiTrackingAdxStrategy._close_long, stub)
    for name in ("_avg_entry", "_loss_exit_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RsiTrackingAdxStrategy, name), stub))
    return stub, calls, state


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("replace",)]
    stub, calls, _ = _bar_stub(long=True)
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_without_source_stop_rebuilds_loss_exit_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    assert stub.pending_stop is None
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(201.0, 180.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, decision=SignalDecision(enter_long=True))
    stub._exit_pending = True
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_source_conditional_stop_still_closes():
    stub, calls, _ = _bar_stub(long=True)
    stub.pending_stop = 99.5
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is False


def test_entry_only_when_flat_without_pending():
    stub, calls, _ = _bar_stub(decision=SignalDecision(enter_long=True))
    RsiTrackingAdxStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, decision=SignalDecision(enter_long=True))
    RsiTrackingAdxStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls2 if c[0] == "enter"]
