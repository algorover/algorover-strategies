from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.momentum_tracking_cci_strategy as strategy_package
from strategies.momentum_tracking_cci_strategy.strategy import ExitLevels
from strategies.momentum_tracking_cci_strategy.strategy import MomentumTrackingCciStrategy
from strategies.momentum_tracking_cci_strategy.strategy import MomentumTrackingCciStrategyConfig
from strategies.momentum_tracking_cci_strategy.strategy import calculate_cci
from strategies.momentum_tracking_cci_strategy.strategy import calculate_exit_levels
from strategies.momentum_tracking_cci_strategy.strategy import crossed_over
from strategies.momentum_tracking_cci_strategy.strategy import crossed_under
from strategies.momentum_tracking_cci_strategy.strategy import entry_side
from strategies.momentum_tracking_cci_strategy.strategy import price_exit_hit


class MomentumTrackingCciStrategyTests(unittest.TestCase):
    def test_cci_uses_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(calculate_cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(calculate_cci((2.0, 2.0, 2.0)), 0.0)

    def test_cross_helpers_match_pine_boundary_semantics(self) -> None:
        self.assertTrue(crossed_over(-140.0, -139.0, -140.0))
        self.assertFalse(crossed_over(-139.0, -138.0, -140.0))
        self.assertTrue(crossed_under(150.0, 149.0, 150.0))
        self.assertFalse(crossed_under(149.0, 148.0, 150.0))

    def test_entry_direction_and_ema_filter_preserve_source(self) -> None:
        self.assertEqual(
            entry_side(-141.0, -139.0, -140.0, 150.0, True, 101.0, 100.0),
            OrderSide.BUY,
        )
        self.assertIsNone(
            entry_side(-141.0, -139.0, -140.0, 150.0, True, 99.0, 100.0),
        )
        self.assertEqual(
            entry_side(151.0, 149.0, -140.0, 150.0, True, 99.0, 100.0),
            OrderSide.SELL,
        )
        self.assertEqual(
            entry_side(151.0, 149.0, -140.0, 150.0, False, 101.0, 100.0),
            OrderSide.SELL,
        )

    def test_percentage_exit_levels_and_bar_touches(self) -> None:
        levels = calculate_exit_levels(100.0, None, True, False, 10.0, 10.0, 4.0, 2.0)
        self.assertAlmostEqual(levels.long_tp or 0.0, 110.0)
        self.assertAlmostEqual(levels.long_sl or 0.0, 90.0)
        self.assertAlmostEqual(levels.short_tp or 0.0, 90.0)
        self.assertAlmostEqual(levels.short_sl or 0.0, 110.0)
        self.assertTrue(price_exit_hit(True, 110.0, 95.0, levels))
        self.assertTrue(price_exit_hit(False, 105.0, 90.0, levels))
        self.assertFalse(price_exit_hit(True, 109.99, 90.01, levels))

    def test_atr_method_overrides_percentage_and_preserves_short_formula(self) -> None:
        self.assertEqual(
            calculate_exit_levels(100.0, None, True, True, 10.0, 10.0, 4.0, 2.0),
            ExitLevels(None, None, None, None),
        )
        levels = calculate_exit_levels(100.0, 5.0, True, True, 10.0, 10.0, 4.0, 2.0)
        self.assertEqual(levels, ExitLevels(140.0, 80.0, -140.0, 120.0))

    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumTrackingCciStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            cci_length=14,
            overbought=150,
            oversold=-140,
            use_ema=True,
            ema_length=55,
            use_percentage_exits=True,
            use_atr_exits=False,
            take_profit_pct=10,
            stop_loss_pct=10,
            atr_length=20,
            atr_multiplier=4,
            risk_reward_ratio=2,
        )
        self.assertEqual(config.cci_length, 14)
        self.assertEqual(config.ema_length, 55)
        self.assertEqual(config.atr_length, 20)

    def test_invalid_threshold_order_is_rejected(self) -> None:
        config = MomentumTrackingCciStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            oversold=150,
            overbought=150,
        )
        with self.assertRaisesRegex(ValueError, "oversold"):
            MomentumTrackingCciStrategy(config)

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [MomentumTrackingCciStrategyConfig])
        self.assertEqual(strategies, [MomentumTrackingCciStrategy])

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy = default["strategy"]
        config = MomentumTrackingCciStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        self.assertEqual(
            str(config.bar_type),
            f"{config.instrument_id}-1-HOUR-LAST-EXTERNAL",
        )
        self.assertLess(config.oversold, config.overbought)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_tracking_cci_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumTrackingCciStrategy
CfgCls = strategy_module.MomentumTrackingCciStrategyConfig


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
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.639246 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.639246 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-tracking-cci-strategy"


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


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
    {"atr_multiplier": 0.05},
    {"use_percentage_exits": False, "use_atr_exits": False},
])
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
    assert profile["shorting_required"] is True
    # Legacy 1 BTC at the 2026-05-22..2026-08-20 median daily close 63924.6.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(63924.6)
    assert notional >= 100.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "atr_multiplier"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _bar_stub(*, side=0, pending=False, avg_px_open=100.0, positions=None, signal=None,
              cci_exit=False):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), _ema=100.0, _atr=1.0,
        _previous_cci=0.0, _entry_price=0.0,
        _update_indicators=lambda bar: calls.append(("signal",)) or 0.0,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] == 1,
                                  is_net_short=lambda i: state["side"] == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_latch_exit", "_average_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    state["signal"] = signal
    state["cci_exit"] = cci_exit
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, state, bar):
    with patch.object(strategy_module, "entry_side", return_value=state["signal"]), \
            patch.object(strategy_module, "crossed_over", return_value=state["cci_exit"]), \
            patch.object(strategy_module, "crossed_under", return_value=state["cci_exit"]):
        Cls.on_bar(stub, bar)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_signal_enters_through_sizing_path():
    stub, calls, state = _bar_stub(signal=OrderSide.SELL)
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, signal=OrderSide.SELL)
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_percent_stop_from_average_entry_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0)
    _run(stub, state, _bar(100.0, 90.01, 95.0))
    assert _orders(calls) == []
    _run(stub, state, _bar(100.0, 90.0, 95.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True, signal=OrderSide.BUY)
    _run(stub, state, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, state, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.5)


def test_cci_exit_closes_short_reduce_only():
    stub, calls, state = _bar_stub(side=-1, avg_px_open=100.0, cci_exit=True)
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, state = _bar_stub(side=1, positions=[])
    _run(stub, state, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
