from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.kama_macd_adaptive_trend import strategy as strategy_module

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.kama_macd_adaptive_trend.strategy import AtrState
from strategies.kama_macd_adaptive_trend.strategy import KamaMacdAdaptiveTrend
from strategies.kama_macd_adaptive_trend.strategy import KamaMacdAdaptiveTrendConfig
from strategies.kama_macd_adaptive_trend.strategy import KamaState
from strategies.kama_macd_adaptive_trend.strategy import MacdState
from strategies.kama_macd_adaptive_trend.strategy import risk_exit
from strategies.kama_macd_adaptive_trend.strategy import signal_action


INSTRUMENT_ID = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


class KamaMacdAdaptiveTrendTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_strategy(self) -> None:
        config = KamaMacdAdaptiveTrendConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            kama_length=50,
            kama_fast_length=3,
            kama_slow_length=30,
            atr_length=14,
            atr_multiplier=3.0,
            macd_fast_length=26,
            macd_slow_length=52,
            macd_signal_length=18,
            warmup_days=70,
        )
        strategy = KamaMacdAdaptiveTrend(config)
        self.assertEqual(strategy.config.kama_length, 50)
        self.assertEqual(strategy.config.kama_fast_length, 3)
        self.assertEqual(strategy.config.kama_slow_length, 30)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.atr_multiplier, 3.0)
        self.assertEqual(strategy.config.macd_fast_length, 26)
        self.assertEqual(strategy.config.macd_slow_length, 52)
        self.assertEqual(strategy.config.macd_signal_length, 18)
        self.assertEqual(strategy.config.order_fraction, 0.1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = KamaMacdAdaptiveTrendConfig(**values)
        strategy = KamaMacdAdaptiveTrend(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, KamaMacdAdaptiveTrend)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "kama_macd_adaptive_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, KamaMacdAdaptiveTrend)
        self.assertIs(descriptor.config_cls, KamaMacdAdaptiveTrendConfig)

    def test_kama_uses_source_efficiency_ratio_and_recursive_value(self) -> None:
        state = KamaState(length=3, fast_length=2, slow_length=30)
        self.assertIsNone(state.update(100.0))
        self.assertIsNone(state.update(101.0))
        self.assertIsNone(state.update(102.0))
        self.assertEqual(state.update(103.0), 103.0)
        value = state.update(104.0)
        self.assertAlmostEqual(value or 0.0, 103.0 + (2.0 / 3.0) ** 2)

    def test_macd_waits_for_slow_and_signal_windows(self) -> None:
        state = MacdState(fast_length=2, slow_length=3, signal_length=2)
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(2.0))
        self.assertIsNone(state.update(3.0))
        macd = state.update(4.0)
        self.assertIsNotNone(macd)
        assert macd is not None
        self.assertEqual(macd, (0.5, 0.5))

    def test_atr_uses_true_range_and_rma(self) -> None:
        state = AtrState(length=2)
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0))
        self.assertEqual(state.update(high=13.0, low=10.0, close=12.0), 2.5)
        self.assertEqual(state.update(high=14.0, low=13.0, close=13.5), 2.25)

    def test_signal_direction_is_long_only_and_macd_confirmed(self) -> None:
        self.assertEqual(
            signal_action(
                close=101.0,
                kama=100.0,
                previous_close=99.0,
                previous_kama=100.0,
                macd=2.0,
                macd_signal=1.0,
                is_long=False,
            ),
            "enter_long",
        )
        self.assertIsNone(
            signal_action(
                close=101.0,
                kama=100.0,
                previous_close=99.0,
                previous_kama=100.0,
                macd=1.0,
                macd_signal=2.0,
                is_long=False,
            ),
        )
        self.assertEqual(
            signal_action(
                close=99.0,
                kama=100.0,
                previous_close=101.0,
                previous_kama=100.0,
                macd=-2.0,
                macd_signal=-1.0,
                is_long=True,
            ),
            "exit_long",
        )

    def test_risk_exit_uses_prior_dynamic_levels(self) -> None:
        self.assertEqual(
            risk_exit(low=94.0, high=106.0, stop_loss=95.0, take_profit=105.0),
            "stop_loss",
        )
        self.assertEqual(
            risk_exit(low=96.0, high=106.0, stop_loss=95.0, take_profit=105.0),
            "take_profit",
        )
        self.assertIsNone(
            risk_exit(low=96.0, high=104.0, stop_loss=95.0, take_profit=105.0),
        )

PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KamaMacdAdaptiveTrend
CONFIG = KamaMacdAdaptiveTrendConfig
SIZER_NAME = "_position_quantity"
SLUG = "kama-macd-adaptive-trend"
OLD_FRACTION = 0.1


def _prime(stub, signals) -> None:
    stub._previous_close = None
    stub._stop_loss = stub._take_profit = None
    stub.kama = SimpleNamespace(previous=None)
    stub._update_indicators = lambda bar: (None, None, None)
    stub._has_pending_orders = lambda: stub._has_pending()
    stub._enter_long = stub._enter


def test_confirmed_cross_enters_through_sizing_path_when_flat():
    stub, calls, _ = _bar_stub()
    stub._previous_close = 99.0
    stub.kama = SimpleNamespace(previous=100.0)
    stub._update_indicators = lambda bar: (100.0, (2.0, 1.0), 5.0)
    stub._enter_long = lambda price: calls.append(("enter", price))
    CLASS.on_bar(stub, _market_bar(102.0, 99.0, 101.0))
    assert calls == [("enter", 101.0)]
    assert stub._stop_loss == pytest.approx(101.0 - 5.0 * stub.config.atr_multiplier)


def test_prior_atr_stop_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    stub._stop_loss, stub._take_profit = 98.0, 120.0
    stub._update_indicators = lambda bar: (100.0, (2.0, 1.0), 5.0)
    CLASS.on_bar(stub, _market_bar(101.0, 97.0, 99.0))
    assert calls == [("close", True)]


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(OLD_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long}
    cfg = {**_preset()["strategy"], "stop_loss_pct": 10.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: False,
                                  is_flat=lambda i: not state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *args: calls.append(("enter",)),
    )
    stub.config.instrument_id = INSTRUMENT
    stub.config.bar_type = BAR
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLASS, name), stub))
    _prime(stub, signals)
    return stub, calls, state


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_px(high), low=_px(low), close=_px(close),
                           open=_px(close), volume=_px(1000.0), ts_event=0, ts_init=0)


def test_stop_uses_actual_average_fill_with_scaled_comparison():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [] and not stub._exit_pending
    CLASS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, signals=(True, False))
    CLASS.on_bar(stub, _market_bar(101.0, 89.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state["positions"] = [SimpleNamespace(avg_px_open=100.0)]  # still long, price recovered
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert calls[-2:] == [("cancel",), ("close", True)] and stub._exit_pending
    state["long"] = False
    state["positions"] = []
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert not stub._exit_pending


def test_stop_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert calls == [("cancel",)] and stub._exit_pending


def test_restart_long_without_position_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_existing_long_is_not_added_to():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    return CONFIG.parse(json.dumps({**_preset()["strategy"], **overrides}))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
