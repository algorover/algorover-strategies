from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_turning_point import DualMovingAverageTurningPointStrategy
from strategies.dual_moving_average_turning_point import DualMovingAverageTurningPointStrategyConfig
from strategies.dual_moving_average_turning_point.strategy import TurningPointSignal
from strategies.dual_moving_average_turning_point.strategy import hull_moving_average
from strategies.dual_moving_average_turning_point.strategy import moving_average
from strategies.dual_moving_average_turning_point.strategy import select_source
from strategies.dual_moving_average_turning_point import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
CLS = DualMovingAverageTurningPointStrategy
CONFIG_CLS = DualMovingAverageTurningPointStrategyConfig
SLUG = "dual-moving-average-turning-point"


class FormulaTest(unittest.TestCase):
    def test_moving_average_variants_preserve_constant_input(self) -> None:
        values = [7.0] * 80
        volumes = [float(index + 1) for index in range(80)]
        for ma_type in ("SMA", "EMA", "HMA", "VWMA"):
            with self.subTest(ma_type=ma_type):
                self.assertAlmostEqual(moving_average(values, volumes, 25, ma_type), 7.0)

    def test_hull_average_matches_linear_input_after_warmup(self) -> None:
        values = [float(value) for value in range(40)]
        self.assertAlmostEqual(hull_moving_average(values, 9), 39.0)

    def test_source_variants_match_pine_formulas(self) -> None:
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hl2"), 3.5)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hlcc4"), 3.75)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "ohlc4"), 3.0)


class SignalTest(unittest.TestCase):
    def test_signal_requires_opposite_persistent_state_before_reversal(self) -> None:
        signal = TurningPointSignal(
            ma_length=2,
            ma_type="SMA",
            lookback=1,
            min_slope_magnitude=2.5,
        )
        intents = [signal.update(value, 1.0) for value in (100.0, 100.0, 100.0, 99.0, 99.0, 100.0)]
        self.assertNotIn("SHORT", intents)
        self.assertEqual(intents[-1], "LONG")

    def test_signal_reverses_short_after_an_up_state(self) -> None:
        signal = TurningPointSignal(
            ma_length=2,
            ma_type="SMA",
            lookback=1,
            min_slope_magnitude=2.5,
        )
        intents = [signal.update(value, 1.0) for value in (100.0, 100.0, 100.0, 101.0, 101.0, 100.0)]
        self.assertNotIn("LONG", intents)
        self.assertEqual(intents[-1], "SHORT")

    def test_threshold_uses_fmz_percent_scaling(self) -> None:
        signal = TurningPointSignal(
            ma_length=1,
            ma_type="SMA",
            lookback=1,
            min_slope_magnitude=2.5,
        )
        self.assertEqual(signal.threshold, 0.025)


class ConfigAndPackageTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_signal_defaults(self) -> None:
        config = DualMovingAverageTurningPointStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.source, "close")
        self.assertEqual(config.ma_length, 25)
        self.assertEqual(config.ma_type, "HMA")
        self.assertEqual(config.lookback, 1)
        self.assertEqual(config.min_slope_magnitude, 2.5)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualMovingAverageTurningPointStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            source=strategy["source"],
            ma_length=strategy["ma_length"],
            ma_type=strategy["ma_type"],
            lookback=strategy["lookback"],
            min_slope_magnitude=strategy["min_slope_magnitude"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        self.assertEqual(config.bar_type.spec.timedelta, requested.spec.timedelta)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.dual_moving_average_turning_point as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {DualMovingAverageTurningPointStrategyConfig})
        self.assertEqual(strategy_types, {DualMovingAverageTurningPointStrategy})

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "dual_moving_average_turning_point",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualMovingAverageTurningPointStrategy)
        self.assertIs(resolved.config_cls, DualMovingAverageTurningPointStrategyConfig)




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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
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


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._has_pending_orders = lambda: stub._has_pending()
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_risk_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_opposite_entry_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    CLS._submit_target(stub, "LONG", 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_deferred_entry_not_opened_with_pending_orders():
    stub, calls, state = _stub(short=True)
    CLS._submit_target(stub, "LONG", 101.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_long_loss_stop_boundary_and_latch():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    assert CLS._risk_exit(stub, 101.0, 95.01) is False and calls == []
    assert CLS._risk_exit(stub, 101.0, 95.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_loss_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    assert CLS._risk_exit(stub, 104.99, 99.0) is False
    assert CLS._risk_exit(stub, 105.0, 99.0) is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert CLS._risk_exit(stub, 101.0, 99.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    assert CLS._risk_exit(stub, 101.0, 99.0) is True
    stub._has_pending = lambda: False
    assert CLS._risk_exit(stub, 101.0, 99.0) is False
    assert stub._exit_pending is False


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.1},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"ma_type": "WMA"},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0 * 63924.6 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_reversal_never_submits_doubled_netting_order():
    assert "quantity * multiplier" not in (PACKAGE / "strategy.py").read_text()
    stub, calls, _ = _stub(long=True)
    CLS._submit_target(stub, "LONG", 100.0)
    assert calls == []
