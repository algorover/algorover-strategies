from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.rebound_confirm.strategy import ReboundConfirm
from strategies.rebound_confirm.strategy import ReboundConfirmConfig
from strategies.rebound_confirm.strategy import ReboundState
from strategies.rebound_confirm.strategy import bar_close_location
from strategies.rebound_confirm.strategy import drawdown_from_high
from strategies.rebound_confirm.strategy import rebound_candidate_kind
from strategies.rebound_confirm.strategy import notional_limit_exceeded


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> ReboundConfirmConfig:
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return ReboundConfirmConfig(**values)


class ReboundConfirmTests(unittest.TestCase):
    def test_default_config_constructs_strategy(self) -> None:
        strategy = ReboundConfirm(make_config())
        self.assertEqual(strategy._rebound_state, ReboundState.SEEKING)
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(strategy.config.risk_fraction, 0.035)
        self.assertEqual(strategy.config.trend_ema_period, 250)

    def test_drawdown_uses_only_prior_high(self) -> None:
        self.assertAlmostEqual(drawdown_from_high(100.0, 92.0), 0.08)
        self.assertEqual(drawdown_from_high(0.0, 92.0), 0.0)
        self.assertEqual(drawdown_from_high(100.0, 101.0), 0.0)

    def test_close_location_handles_zero_range(self) -> None:
        self.assertAlmostEqual(bar_close_location(100.0, 90.0, 92.0, 0.1), 0.2)
        self.assertEqual(bar_close_location(100.0, 100.0, 100.0, 0.1), 0.0)

    def test_candidate_classification_keeps_deep_and_trend_setups_separate(self) -> None:
        common = {
            "close_location": 0.2,
            "trend_ema": 100.0,
            "rsi_oversold": 25.0,
            "min_drawdown_pct": 0.08,
            "trend_pullback_rsi": 35.0,
            "trend_pullback_drawdown_pct": 0.03,
            "max_close_location": 0.35,
        }
        self.assertEqual(
            rebound_candidate_kind(rsi=24.0, drawdown=0.09, close=94.0, **common),
            "deep_rebound",
        )
        self.assertEqual(
            rebound_candidate_kind(rsi=34.0, drawdown=0.04, close=101.0, **common),
            "trend_pullback",
        )
        self.assertIsNone(
            rebound_candidate_kind(rsi=34.0, drawdown=0.04, close=99.0, **common),
        )
        self.assertIsNone(
            rebound_candidate_kind(
                rsi=24.0,
                drawdown=0.09,
                close=101.0,
                **{**common, "close_location": 0.5},
            ),
        )

    def test_invalid_rsi_relationship_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "rsi_oversold"):
            ReboundConfirm(make_config(rsi_oversold=45.0, rsi_recovery=40.0))

    def test_invalid_ratio_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "risk_fraction"):
            ReboundConfirm(make_config(risk_fraction=1.1))
        with self.assertRaisesRegex(ValueError, "max_total_exposure_fraction"):
            ReboundConfirm(make_config(max_total_exposure_fraction=1.1))
        with self.assertRaisesRegex(ValueError, "max_trend_discount_pct"):
            ReboundConfirm(make_config(max_trend_discount_pct=1.1))
        with self.assertRaisesRegex(ValueError, "trend_pullback_rsi"):
            ReboundConfirm(make_config(trend_pullback_rsi=55.0))

    def test_invalid_r_multiple_relationship_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "breakeven_trigger_r"):
            ReboundConfirm(make_config(breakeven_trigger_r=2.5, trailing_trigger_r=2.0))

    def test_short_warmup_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            ReboundConfirm(make_config(signal_bar_spec="4-HOUR-LAST-INTERNAL", warmup_days=5))

    def test_actual_entry_risk_guard(self) -> None:
        strategy = ReboundConfirm(make_config())
        strategy._entry_qty = 1.0
        strategy._entry_expected = 100.0
        strategy._entry_avg = 101.0
        strategy._entry_stop = 95.0
        strategy._entry_atr = 2.0
        self.assertTrue(strategy._entry_risk_invalid())
        strategy._entry_avg = 100.2
        self.assertFalse(strategy._entry_risk_invalid())

    def test_actual_notional_limit_detects_adverse_fill_slippage(self) -> None:
        self.assertFalse(
            notional_limit_exceeded(
                quantity=3.0,
                price=100.0,
                multiplier=1.0,
                equity=100.0,
                max_notional_fraction=3.0,
            ),
        )
        self.assertTrue(
            notional_limit_exceeded(
                quantity=3.0,
                price=100.1,
                multiplier=1.0,
                equity=100.0,
                max_notional_fraction=3.0,
            ),
        )

    def test_rsi_is_exposed_on_conventional_percent_scale(self) -> None:
        strategy = ReboundConfirm(make_config())
        for value in range(1, 20):
            strategy.rsi.update_raw(float(value))
        self.assertAlmostEqual(strategy._rsi_percent(), strategy.rsi.value * 100.0)
        self.assertGreaterEqual(strategy._rsi_percent(), 0.0)
        self.assertLessEqual(strategy._rsi_percent(), 100.0)

    def test_candidate_reset_returns_to_seeking(self) -> None:
        strategy = ReboundConfirm(make_config())
        strategy._rebound_state = ReboundState.ARMED
        strategy._candidate_low = 90.0
        strategy._candidate_atr = 2.0
        strategy._candidate_kind = "trend_pullback"
        strategy._candidate_age = 4
        strategy._clear_candidate("test")
        self.assertEqual(strategy._rebound_state, ReboundState.SEEKING)
        self.assertIsNone(strategy._candidate_low)
        self.assertIsNone(strategy._candidate_kind)
        self.assertEqual(strategy._candidate_age, 0)

    def test_cooldown_blocks_exact_number_of_bars(self) -> None:
        strategy = ReboundConfirm(make_config())
        strategy._rebound_state = ReboundState.COOLDOWN
        strategy._cooldown_remaining = strategy.config.cooldown_bars - 1
        for _ in range(strategy.config.cooldown_bars - 1):
            strategy._advance_pause_state()
            self.assertEqual(strategy._rebound_state, ReboundState.COOLDOWN)
        strategy._advance_pause_state()
        self.assertEqual(strategy._rebound_state, ReboundState.SEEKING)

    def test_loss_pause_blocks_exact_number_of_bars(self) -> None:
        strategy = ReboundConfirm(make_config())
        strategy._rebound_state = ReboundState.LOSS_PAUSE
        strategy._loss_pause_remaining = strategy.config.loss_pause_bars - 1
        for _ in range(strategy.config.loss_pause_bars - 1):
            strategy._advance_pause_state()
            self.assertEqual(strategy._rebound_state, ReboundState.LOSS_PAUSE)
        strategy._advance_pause_state()
        self.assertEqual(strategy._rebound_state, ReboundState.SEEKING)

    def test_module_defines_exactly_one_native_strategy_and_config(self) -> None:
        module = __import__("strategies.rebound_confirm.strategy", fromlist=["*"])
        strategies = [
            cls
            for _, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, Strategy) and cls is not Strategy and cls.__module__ == module.__name__
        ]
        configs = [
            cls
            for _, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, StrategyConfig)
            and cls is not StrategyConfig
            and cls.__module__ == module.__name__
        ]
        self.assertEqual(strategies, [ReboundConfirm])
        self.assertEqual(configs, [ReboundConfirmConfig])

    def test_default_preset_matches_documented_market(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(preset["strategy"]["instrument_id"], "BTCUSDT-PERP.BINANCE")
        self.assertEqual(preset["backtest"]["days"], 1095)
        self.assertEqual(preset["backtest"]["venues"]["BINANCE"]["oms_type"], "NETTING")
        # Legacy max_notional_fraction 3.0 of equity == leverage 3 x order_fraction 1.0.
        self.assertAlmostEqual(preset["strategy"]["leverage"] * preset["strategy"]["order_fraction"], 2.85)
        self.assertEqual(preset["backtest"]["venues"]["BINANCE"]["default_leverage"], 3.0)
        self.assertTrue(preset["backtest"]["venues"]["BINANCE"]["liquidation_enabled"])
        self.assertFalse(preset["strategy"].get("allow_short", False))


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

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.rebound_confirm import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.ReboundConfirm
CfgCls = strategy_module.ReboundConfirmConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._position_quantity(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rebound-confirm"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_buffer_atr": 0.001}, {"min_stop_atr": 0.001}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(285000.0)  # Current recommended preset budget.
    assert notional >= 50.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_buffer_atr", "min_stop_atr", "max_stop_atr", "trailing_atr"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_discovery_resolves_v3_package():
    descriptor = resolve_strategy("rebound_confirm", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def test_atr_risk_sizing_is_a_bounded_multiplier(capsys):
    stub = _sizing_stub()
    budget = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    # risk 3.5% of 100000 over a 10-point stop at price 100: 35000 notional < 300000 budget
    quantity = _size(stub, 10.0)
    assert quantity == pytest.approx(100000.0 * 0.035 / 10.0 / 2.0, abs=0.01)
    event = _event(capsys)
    assert event["context"]["strategy_size_multiplier"] == pytest.approx(35000.0 / budget)
    # a tight stop never exceeds the managed budget
    assert _size(stub, 0.001) == pytest.approx(budget / 200.0, abs=0.01)
    assert _event(capsys)["context"]["strategy_size_multiplier"] == 1.0
    assert stub._entry_equity_basis == pytest.approx(budget)


def test_existing_position_at_start_is_refused_and_closed_via_on_stop():
    calls = []
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type="BT", _warming_up=True,
        _legacy_state_checked=False, config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_flat=lambda i: False),
        log=SimpleNamespace(error=lambda msg: None),
        stop=lambda: calls.append("stop"),
        _process_signal_bar=lambda bar, allow_orders: calls.append("process"),
    )
    Cls.on_bar(stub, SimpleNamespace(bar_type="BT"))
    assert calls == ["stop"]
    closes = []
    stop_stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), composite_bar_type=None, signal_bar_type="BT",
        cancel_all_orders=lambda i: closes.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: closes.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda bt: None,
    )
    Cls.on_stop(stop_stub)
    assert closes == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_touch_requests_reduce_only_exit():
    closes = []
    stub = SimpleNamespace(
        _hold_bars=0, _highest_close=100.0, _active_stop=95.0, _entry_avg=100.0, _initial_risk=5.0,
        _ema_below_bars=0, _rebound_state=strategy_module.ReboundState.LONG, _exit_reason=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_flat=lambda i: False),
        close_all_positions=lambda i, reduce_only: closes.append((i, reduce_only)),
        log=SimpleNamespace(info=lambda msg: None),
    )
    stub._request_exit = MethodType(Cls._request_exit, stub)
    bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 96.0),
                          high=SimpleNamespace(as_double=lambda: 97.0),
                          low=SimpleNamespace(as_double=lambda: 95.0))
    Cls._manage_long(stub, bar)
    assert closes == [(INSTRUMENT, True)]
    assert stub._rebound_state == strategy_module.ReboundState.EXIT_PENDING
