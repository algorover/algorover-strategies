from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_dynamic_risk.strategy import DualEmaDynamicRisk
from strategies.dual_ema_dynamic_risk.strategy import DualEmaDynamicRiskConfig
from strategies.dual_ema_dynamic_risk.strategy import ema_crossover_signal
from strategies.dual_ema_dynamic_risk.strategy import should_exit_long
from strategies.dual_ema_dynamic_risk import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
STRATEGY_CLS = DualEmaDynamicRisk
CONFIG_CLS = DualEmaDynamicRiskConfig
SIZING = "_position_quantity"
SYMBOL = "SOLUSDT-PERP.BINANCE"


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class DualEmaDynamicRiskTests(unittest.TestCase):
    def test_source_defaults_are_represented_by_explicit_config(self) -> None:
        config = DualEmaDynamicRiskConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE)
        self.assertEqual(config.fast_ema_period, 20)
        self.assertEqual(config.slow_ema_period, 50)
        self.assertEqual(config.stop_loss_pct, 2.5)
        self.assertEqual(config.take_profit_pct, 4.0)

    def test_crossover_signal_preserves_long_only_direction(self) -> None:
        self.assertEqual(
            ema_crossover_signal(
                previous_fast=99.0,
                previous_slow=100.0,
                current_fast=101.0,
                current_slow=100.0,
            ),
            "LONG",
        )
        self.assertEqual(
            ema_crossover_signal(
                previous_fast=101.0,
                previous_slow=100.0,
                current_fast=99.0,
                current_slow=100.0,
            ),
            "EXIT",
        )

    def test_risk_levels_use_signal_close_and_completed_close(self) -> None:
        self.assertFalse(
            should_exit_long(
                close=97.51,
                entry_reference=100.0,
                stop_loss_pct=2.5,
                take_profit_pct=4.0,
                bearish_crossover=False,
            ),
        )
        self.assertTrue(
            should_exit_long(
                close=97.5,
                entry_reference=100.0,
                stop_loss_pct=2.5,
                take_profit_pct=4.0,
                bearish_crossover=False,
            ),
        )
        self.assertTrue(
            should_exit_long(
                close=104.0,
                entry_reference=100.0,
                stop_loss_pct=2.5,
                take_profit_pct=4.0,
                bearish_crossover=False,
            ),
        )

    def test_bearish_crossover_exits_before_risk_levels(self) -> None:
        self.assertTrue(
            should_exit_long(
                close=100.0,
                entry_reference=100.0,
                stop_loss_pct=2.5,
                take_profit_pct=4.0,
                bearish_crossover=True,
            ),
        )

    def test_invalid_periods_and_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            DualEmaDynamicRisk(
                DualEmaDynamicRiskConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    fast_ema_period=50,
                    slow_ema_period=50,
                ),
            )
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            DualEmaDynamicRisk(
                DualEmaDynamicRiskConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    warmup_days=2,
                ),
            )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DualEmaDynamicRiskConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(
            config.warmup_days * 24,
            config.slow_ema_period,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dual_ema_dynamic_risk", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualEmaDynamicRisk)
        self.assertIs(descriptor.config_cls, DualEmaDynamicRiskConfig)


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, cross=None, entry_reference=100.0):
    calls = []
    state = {"long": long}
    fast = {"up": (9.0, 11.0), "down": (11.0, 9.0), None: (11.0, 11.5)}[cross]
    ema_fast = SimpleNamespace(initialized=True, value=fast[0])
    ema_slow = SimpleNamespace(initialized=True, value=10.0)

    def update(bar):
        ema_fast.value = fast[1]

    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=SYMBOL, bar_type=V3_BAR, stop_loss_pct=2.5,
                               take_profit_pct=4.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: False),
        fast_ema=ema_fast, slow_ema=ema_slow,
        _entry_reference=entry_reference if long else 0.0, _exit_pending=False,
        _update_indicators=update,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    stub._latch_exit = MethodType(STRATEGY_CLS._latch_exit, stub)
    return stub, calls, state


def _close_bar(close):
    return SimpleNamespace(bar_type=V3_BAR, close=SimpleNamespace(as_double=lambda: close))


def test_flat_bullish_crossover_enters_long():
    stub, calls, _ = _bar_stub(cross="up")
    STRATEGY_CLS.on_bar(stub, _close_bar(101.0))
    assert calls == [("enter", 101.0)]


def test_long_position_blocks_second_entry():
    stub, calls, _ = _bar_stub(long=True, cross="up")
    STRATEGY_CLS.on_bar(stub, _close_bar(101.0))
    assert calls == []


def test_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    STRATEGY_CLS.on_bar(stub, _close_bar(97.5))
    assert calls == [("cancel", SYMBOL), ("close", SYMBOL, True)]
    assert stub._exit_pending is True


def test_position_without_entry_reference_is_closed():
    stub, calls, _ = _bar_stub(long=True, entry_reference=0.0)
    stub._entry_reference = 0.0
    STRATEGY_CLS.on_bar(stub, _close_bar(100.0))
    assert ("close", SYMBOL, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, cross="up")
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _close_bar(101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    stub.fast_ema.value = 9.0
    STRATEGY_CLS.on_bar(stub, _close_bar(101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 101.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.95, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


if __name__ == "__main__":
    unittest.main()
