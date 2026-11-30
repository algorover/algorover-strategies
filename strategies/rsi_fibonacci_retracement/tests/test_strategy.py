from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.rsi_fibonacci_retracement import __all__
from strategies.rsi_fibonacci_retracement.strategy import FibonacciChannel
from strategies.rsi_fibonacci_retracement.strategy import RsiFibonacciRetracementConfig
from strategies.rsi_fibonacci_retracement.strategy import RsiFibonacciRetracementStrategy
from strategies.rsi_fibonacci_retracement.strategy import exit_triggered
from strategies.rsi_fibonacci_retracement.strategy import source_signals


class FibonacciChannelTest(unittest.TestCase):
    def test_channel_uses_volume_weighted_basis_and_population_deviation(self) -> None:
        channel = FibonacciChannel(length=3, multiplier=2.0, level=500.0)
        channel.update(1.0, 1.0)
        channel.update(2.0, 2.0)
        channel.update(3.0, 3.0)
        basis = 14.0 / 6.0
        deviation = 2.0 * (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(channel.basis or 0.0, basis)
        self.assertAlmostEqual(channel.upper_outer or 0.0, basis + deviation)
        self.assertAlmostEqual(channel.lower_level or 0.0, basis - 0.5 * deviation)

    def test_channel_waits_for_complete_window(self) -> None:
        channel = FibonacciChannel(length=2, multiplier=3.0, level=764.0)
        channel.update(100.0, 10.0)
        self.assertIsNone(channel.basis)


class SourceSignalTest(unittest.TestCase):
    def test_long_uses_previous_bar_rsi_cross_and_lower_channel(self) -> None:
        signals = source_signals(
            rsi_two_bars_ago=29.0,
            rsi_previous_bar=31.0,
            low=89.0,
            high=94.0,
            lower_outer=90.0,
            lower_target=95.0,
            upper_outer=110.0,
            upper_target=105.0,
            oversold=30.0,
            overbought=70.0,
        )
        self.assertEqual(signals, (True, False))

    def test_short_uses_previous_bar_rsi_cross_and_upper_channel(self) -> None:
        signals = source_signals(
            rsi_two_bars_ago=71.0,
            rsi_previous_bar=69.0,
            low=106.0,
            high=111.0,
            lower_outer=90.0,
            lower_target=95.0,
            upper_outer=110.0,
            upper_target=105.0,
            oversold=30.0,
            overbought=70.0,
        )
        self.assertEqual(signals, (False, True))

    def test_current_bar_threshold_cross_is_not_used_early(self) -> None:
        signals = source_signals(
            rsi_two_bars_ago=31.0,
            rsi_previous_bar=29.0,
            low=89.0,
            high=94.0,
            lower_outer=90.0,
            lower_target=95.0,
            upper_outer=110.0,
            upper_target=105.0,
            oversold=30.0,
            overbought=70.0,
        )
        self.assertEqual(signals, (False, False))


class ExitLifecycleTest(unittest.TestCase):
    def test_long_checks_fixed_target_and_active_stop(self) -> None:
        self.assertTrue(exit_triggered(side=1, low=98.0, high=106.0, take_profit=105.0, stop_price=95.0))
        self.assertTrue(exit_triggered(side=1, low=94.0, high=100.0, take_profit=105.0, stop_price=95.0))
        self.assertFalse(exit_triggered(side=1, low=96.0, high=104.0, take_profit=105.0, stop_price=95.0))

    def test_short_checks_fixed_target_and_active_stop(self) -> None:
        self.assertTrue(exit_triggered(side=-1, low=94.0, high=102.0, take_profit=95.0, stop_price=105.0))
        self.assertTrue(exit_triggered(side=-1, low=100.0, high=106.0, take_profit=95.0, stop_price=105.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["RsiFibonacciRetracementConfig", "RsiFibonacciRetracementStrategy"],
        )
        self.assertTrue(issubclass(RsiFibonacciRetracementConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiFibonacciRetracementStrategy, Strategy))

    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = RsiFibonacciRetracementConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.stop_loss_pct, 1.5)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.oversold, 30.0)
        self.assertEqual(config.overbought, 70.0)
        self.assertEqual(config.fibonacci_length, 200)
        self.assertEqual(config.fibonacci_multiplier, 3.0)
        self.assertEqual(config.fibonacci_level, 764.0)
        self.assertEqual(config.avg_stop_loss_pct, 1.5)
        self.assertEqual(config.initial_capital * config.leverage * config.order_fraction, 100000.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs/default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiFibonacciRetracementConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.oversold, config.overbought)

    def test_marketplace_declares_hourly_timeframe(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["markets"]["timeframes"], ["1-hour"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_fibonacci_retracement import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.RsiFibonacciRetracementStrategy
CfgCls = strategy_module.RsiFibonacciRetracementConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=100.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=100.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 100.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rsi-fibonacci-retracement"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"avg_stop_loss_pct": 0.05},
    {"avg_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_full_budget_entry_rejected_after_any_equity_loss(capsys):
    stub = _sizing_stub()
    assert _size(stub, equity=stub.config.initial_capital * 0.99) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["avg_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["execution_profile"]["shorting_supported"] is True


def test_average_stop_hit_uses_scaled_boundaries():
    hit = strategy_module.average_stop_hit
    assert hit(1, 100.0, 101.0, 98.5, 1.5)
    assert not hit(1, 100.0, 101.0, 98.51, 1.5)
    assert hit(-1, 100.0, 101.5, 99.0, 1.5)
    assert not hit(-1, 100.0, 101.49, 99.0, 1.5)
    assert hit(1, None, 101.0, 99.0, 1.5)


def _flow_stub(*, side=0, pending=False, avg=100.0, positions=None):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, avg_stop_loss_pct=1.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _loss_exit_latched=False, _deferred_entry=None,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_current_side", "_submit_market_target", "_latch_exit", "_average_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _flow_stub(side=1)
    stub._submit_market_target(-1, 50.0)
    assert calls == [("close", INSTRUMENT, True)]
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (-1, 50.0)
    st.update(side=0, positions=[])
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", -1, 50.0)


def test_average_stop_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flow_stub(side=1, avg=100.0)
    assert stub._average_stop_required(1, _bar(101.0, 98.5))
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(side=0, positions=[], pending=True)
    assert stub._latch_exit(False) is True
    stub._deferred_entry = (1, 50.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    st["pending"] = False
    assert stub._latch_exit(False) is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_average_entry_is_closed():
    stub, _, _ = _flow_stub(side=-1, positions=[])
    assert stub._average_stop_required(-1, _bar(101.0, 99.0))
