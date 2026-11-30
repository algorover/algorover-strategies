from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_macd_trend_reversal import __all__
from strategies.ema_macd_trend_reversal.strategy import EmaMacdTrendReversal
from strategies.ema_macd_trend_reversal.strategy import EmaMacdTrendReversalConfig
from strategies.ema_macd_trend_reversal.strategy import SOURCE_EMA_PERIOD
from strategies.ema_macd_trend_reversal.strategy import SOURCE_SMA_PERIOD
from strategies.ema_macd_trend_reversal.strategy import _SignalState
from strategies.ema_macd_trend_reversal.strategy import entry_signal
from strategies.ema_macd_trend_reversal.strategy import source_close_signal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SourceBehaviorTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaMacdTrendReversalConfig(
            instrument_id="SOLUSDT-PERP.BINANCE",
            bar_type="SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            fast_length=12,
            slow_length=26,
            signal_length=9,
            warmup_days=35,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual((SOURCE_EMA_PERIOD, SOURCE_SMA_PERIOD), (10, 20))

    def test_entry_requires_all_source_conditions(self) -> None:
        self.assertTrue(entry_signal(101.0, 100.0, -1.0, -2.0))
        self.assertFalse(entry_signal(99.0, 100.0, -1.0, -2.0))
        self.assertFalse(entry_signal(101.0, 100.0, -2.0, -1.0))
        self.assertFalse(entry_signal(101.0, 100.0, 2.0, 1.0))

    def test_close_signal_matches_delta_crossunder_above_zero(self) -> None:
        self.assertTrue(source_close_signal(0.25, -0.1, 2.0, 1.5))
        self.assertFalse(source_close_signal(-0.25, -0.1, 2.0, 1.5))
        self.assertFalse(source_close_signal(0.25, -0.1, -2.0, -1.5))

    def test_signal_state_initializes_and_resets(self) -> None:
        state = _SignalState(12, 26, 9)
        for close in range(35):
            state.update_raw(float(close))
        self.assertTrue(state.initialized)
        state.reset()
        self.assertFalse(state.initialized)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["EmaMacdTrendReversal", "EmaMacdTrendReversalConfig"],
        )
        self.assertTrue(issubclass(EmaMacdTrendReversalConfig, StrategyConfig))
        self.assertTrue(issubclass(EmaMacdTrendReversal, Strategy))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        config = EmaMacdTrendReversalConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "ema_macd_trend_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaMacdTrendReversal)
        self.assertIs(descriptor.config_cls, EmaMacdTrendReversalConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_macd_trend_reversal import strategy as strategy_module

Cls = EmaMacdTrendReversal
SLUG = "ema-macd-trend-reversal"


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * 5.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    budget = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": budget}
    elif kind == "reservation":
        kwargs = {"reserved": budget}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    return EmaMacdTrendReversalConfig(**{**_preset()["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_length": 26},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 1 ETH at the median benchmark-window close 1860.175 / (100000 x 10).
    assert strategy.config.order_fraction == pytest.approx(1860.175 / (100000 * 10), abs=1e-5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert "1860.175" in definitions["order_fraction"]["description"]
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    signals = SimpleNamespace(
        initialized=True, update_raw=lambda close: None,
        trend_ema=SimpleNamespace(value=101.0 if signal else 99.0),
        trend_sma=SimpleNamespace(value=100.0), macd_value=-1.0, signal_value=-2.0,
    )
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signals=signals,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["pending"],
                              orders_inflight=lambda **kw: False),
        _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_has_exposure_or_pending_orders"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def test_flat_entry_goes_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=True)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_existing_position_or_pending_order_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signal=True)
    Cls.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signal=True)
    Cls.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_without_stop_record_is_protected():
    # After a restart the stop is rebuilt from avg_px_open; a net position without a
    # strategy position record is closed through the exit latch.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
