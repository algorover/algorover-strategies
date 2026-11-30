from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_ema_crossover_trend_tracking as strategy_package
from strategies.macd_ema_crossover_trend_tracking.strategy import MacdEmaCrossoverTrendTrackingConfig
from strategies.macd_ema_crossover_trend_tracking.strategy import entry_direction
from strategies.macd_ema_crossover_trend_tracking.strategy import exit_levels


class SignalRulesTest(unittest.TestCase):
    def test_long_entry_preserves_ema_filter_negative_macd_and_cross(self) -> None:
        direction = entry_direction(
            position="FLAT",
            enable_long=True,
            enable_short=True,
            previous_close=101.0,
            close=102.0,
            previous_ema=100.0,
            ema=100.5,
            previous_macd=-1.0,
            macd=-0.2,
            previous_signal=-0.8,
            signal=-0.4,
        )
        self.assertEqual(direction, "LONG")

    def test_short_entry_preserves_ema_filter_positive_macd_and_cross(self) -> None:
        direction = entry_direction(
            position="FLAT",
            enable_long=True,
            enable_short=True,
            previous_close=99.0,
            close=98.0,
            previous_ema=100.0,
            ema=99.5,
            previous_macd=1.0,
            macd=0.2,
            previous_signal=0.8,
            signal=0.4,
        )
        self.assertEqual(direction, "SHORT")

    def test_existing_position_blocks_new_entry(self) -> None:
        direction = entry_direction(
            position="LONG",
            enable_long=True,
            enable_short=True,
            previous_close=101.0,
            close=102.0,
            previous_ema=100.0,
            ema=100.5,
            previous_macd=-1.0,
            macd=-0.2,
            previous_signal=-0.8,
            signal=-0.4,
        )
        self.assertIsNone(direction)

    def test_profit_factor_exit_levels_preserve_direction(self) -> None:
        self.assertEqual(exit_levels(100.0, 90.0, 1.9, "LONG"), (90.0, 119.0))
        self.assertEqual(exit_levels(100.0, 110.0, 2.1, "SHORT"), (110.0, 79.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdEmaCrossoverTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            signal_minutes=60,
            ema_length=206,
            fast_length=15,
            slow_length=24,
            signal_smoothing=9,
            simple_oscillator=True,
            simple_signal=True,
            enable_long=True,
            enable_short=True,
            profit_factor_long=1.9,
            lowest_low_lookback=46,
            profit_factor_short=2.1,
            highest_high_lookback=25,
        )
        self.assertEqual(config.ema_length, 206)
        self.assertEqual(config.profit_factor_short, 2.1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdEmaCrossoverTrendTrackingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.ema_length * 15)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_ema_crossover_trend_tracking",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdEmaCrossoverTrendTracking")
        self.assertEqual(descriptor.config_cls.__name__, "MacdEmaCrossoverTrendTrackingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdEmaCrossoverTrendTracking", "MacdEmaCrossoverTrendTrackingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-ema-crossover-trend-tracking")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
from collections import deque  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.macd_ema_crossover_trend_tracking import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdEmaCrossoverTrendTracking
SLUG = "macd-ema-crossover-trend-tracking"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    return strategy_module.MacdEmaCrossoverTrendTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 1.2},
    {'max_total_exposure_fraction': 1.5},
    {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _risk_stub(*, position="FLAT", stop=None, target=None, side=None, pending=False):
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        active_stop=stop, active_target=target, levels_side=side, entry_submitted=False,
        _exit_pending=False, _position=lambda: position, _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _synchronize_target_with_fill=lambda position: None,
    )
    for name in ("_exit_if_triggered", "_clear_levels", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def test_swing_stop_touch_cancels_and_closes_reduce_only_with_latch():
    stub, calls = _risk_stub(position="LONG", stop=90.0, target=120.0, side="LONG")
    CLS._risk_step(stub, 90.01, 100.0)
    assert calls == []
    CLS._risk_step(stub, 90.0, 100.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.active_stop is None


def test_short_target_and_stop_close_reduce_only():
    stub, calls = _risk_stub(position="SHORT", stop=110.0, target=80.0, side="SHORT")
    CLS._risk_step(stub, 95.0, 110.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_stop_state_is_closed():
    stub, calls = _risk_stub(position="LONG")
    CLS._risk_step(stub, 99.0, 101.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_position_side_mismatch_is_closed_not_held():
    stub, calls = _risk_stub(position="SHORT", stop=90.0, target=120.0, side="LONG")
    CLS._risk_step(stub, 99.0, 101.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _risk_stub(position="FLAT", pending=True)
    stub._exit_pending = True
    CLS._risk_step(stub, 99.0, 101.0)
    assert stub._exit_pending is True
    stub._has_pending_orders = lambda: False
    CLS._risk_step(stub, 99.0, 101.0)
    assert stub._exit_pending is False


def test_signal_bar_does_not_enter_while_exit_latched():
    entered = []
    stub = SimpleNamespace(
        bucket_close=100.0, bucket_ema=99.0, bucket_low=98.0, bucket_high=101.0,
        lows=deque(), highs=deque(), _exit_pending=True, _has_pending_orders=lambda: False,
        ema=SimpleNamespace(initialized=True),
        macd=SimpleNamespace(initialized=True, line=-0.1, signal=SimpleNamespace(value=-0.2),
                             update_raw=lambda close: None),
        previous_close=99.5, previous_ema=99.0, previous_macd=-0.3, previous_signal=-0.2,
        _enter=lambda side, price: entered.append(side) or True,
    )
    CLS._process_signal_bar(stub, trade=True)
    assert entered == []


def test_rejected_sizing_leaves_no_stale_levels():
    stub = SimpleNamespace(active_stop=None, active_target=None, levels_side=None, entry_submitted=False,
                           _qty=lambda price: None)
    assert CLS._enter(stub, OrderSide.BUY, 100.0) is False
    assert stub.entry_submitted is False


if __name__ == "__main__":
    unittest.main()
