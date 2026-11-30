from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_strategy as strategy_package
from strategies.macd_strategy.strategy import MacdStrategyConfig
from strategies.macd_strategy.strategy import exit_levels
from strategies.macd_strategy.strategy import long_entry_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_entry_requires_macd_cross_and_bullish_ribbon(self) -> None:
        self.assertTrue(
            long_entry_signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.2,
                signal=0.1,
                trend_ema=101.0,
                trend_sma=100.0,
            )
        )

    def test_long_entry_rejects_bearish_ribbon(self) -> None:
        self.assertFalse(
            long_entry_signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.2,
                signal=0.1,
                trend_ema=99.0,
                trend_sma=100.0,
            )
        )

    def test_take_profit_levels_preserve_source_percentages(self) -> None:
        first, second = exit_levels(100.0, 0.02, 0.05)
        self.assertAlmostEqual(first, 102.0)
        self.assertAlmostEqual(second, 105.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ribbon_period=39,
            fast_length=7,
            slow_length=14,
            signal_smoothing=3,
            simple_oscillator=False,
            simple_signal=True,
            take_profit_1_pct=2.0,
            take_profit_1_qty_pct=10.0,
            take_profit_2_pct=5.0,
            take_profit_2_qty_pct=50.0,
            stop_atr_multiplier=3.5,
            atr_period=6,
            max_entries=2,
            initial_capital=5000.0,
            order_fraction=0.02,
            warmup_days=2,
        )
        self.assertEqual(config.ribbon_period, 39)
        self.assertEqual(config.max_entries, 2)
        self.assertEqual(config.stop_atr_multiplier, 3.5)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.ribbon_period)
        self.assertLessEqual(
            config.take_profit_1_qty_pct + config.take_profit_2_qty_pct,
            100.0,
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(strategy_package.__all__, ["MacdStrategy", "MacdStrategyConfig"])

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-strategy")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.macd_strategy import strategy as strategy_module  # noqa: E402
from strategies.macd_strategy.strategy import MacdStrategy  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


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
        result = MacdStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def _assert_exposure_rejection(event):
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(5000.0 * 1.0 * 0.02 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "macd-strategy"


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
    _assert_exposure_rejection(_event(capsys))


def test_last_allowed_pyramid_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, gross=leg * (cfg.max_entries - 1))
    assert last == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_entries) is None
    _assert_exposure_rejection(_event(capsys))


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


class _Atr:
    def __init__(self, value, initialized=True):
        self.value = value
        self.initialized = initialized

    def update(self, *args):
        pass


class _Pending:
    initialized = False

    def update_raw(self, value):
        pass


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, active_stop=None,
              atr=2.0, atr_ready=True, quantity=1.0):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=avg_px_open,
                                           quantity=SimpleNamespace(as_double=lambda: quantity))]
             if long else [], "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: bool(state["positions"])),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        trend_ema=_Pending(), trend_sma=_Pending(), macd=_Pending(), atr=_Atr(atr, atr_ready),
        active_stop=active_stop, take_profit_1=None, take_profit_2=None, peak_quantity=0.0,
        entry_count=0, entry_submitted=False, take_profit_1_submitted=False,
        take_profit_2_submitted=False, had_position=False, _exit_pending=False,
        previous_macd=None, previous_signal=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_partial_exit=lambda fraction: calls.append(("partial", fraction)),
        _enter=lambda close: calls.append(("enter", close)),
    )
    for name in ("_synchronize_position", "_is_long", "_rebuild_stop", "_latch_exit",
                 "_take_profit_if_triggered", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(MacdStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_atr_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, active_stop=95.0)
    MacdStrategy._process_bar(stub, _market_bar(96.0, 94.0, 95.0), trade=True)
    assert calls == []
    MacdStrategy._process_bar(stub, _market_bar(96.0, 94.0, 94.99), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["positions"] = []
    state["pending"] = True
    MacdStrategy._process_bar(stub, _market_bar(100.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is True
    state["pending"] = False
    MacdStrategy._process_bar(stub, _market_bar(100.0, 99.0, 100.0), trade=True)
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_without_stop_rebuilds_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, active_stop=None, avg_px_open=100.0, atr=2.0)
    MacdStrategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert stub.active_stop == pytest.approx(100.0 - 3.5 * 2.0)
    assert calls == []
    MacdStrategy._process_bar(stub, _market_bar(94.0, 92.0, 92.99), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_computable_stop_is_closed():
    stub, calls, _ = _bar_stub(long=True, active_stop=None, atr_ready=False)
    MacdStrategy._process_bar(stub, _market_bar(101.0, 99.0, 100.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_checked_even_with_pending_take_profit_order():
    stub, calls, _ = _bar_stub(long=True, active_stop=95.0, pending=True)
    MacdStrategy._process_bar(stub, _market_bar(96.0, 90.0, 90.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MacdStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_entries": 3},
    {"max_total_exposure_fraction": 1.2},
    {"fast_length": 20},
    {"take_profit_1_pct": 6.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MacdStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = MacdStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed order_cash_value of 100 USDT per leg.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(100.0)
    assert (strategy.config.order_fraction * strategy.config.max_entries
            <= strategy.config.max_total_exposure_fraction <= 1.0)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_atr_multiplier"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
