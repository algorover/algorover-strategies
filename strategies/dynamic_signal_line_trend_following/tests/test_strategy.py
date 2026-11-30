from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.enums import OrderSide

from strategies.dynamic_signal_line_trend_following.strategy import DynamicSignalLineTrendFollowingStrategyConfig
from strategies.dynamic_signal_line_trend_following.strategy import evaluate_entry
from strategies.dynamic_signal_line_trend_following.strategy import DynamicSignalLineTrendFollowingStrategy
from strategies.dynamic_signal_line_trend_following.strategy import TradeSignal
from strategies.dynamic_signal_line_trend_following import strategy as strategy_module


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_signal_line_trend_following.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
StrategyCls = DynamicSignalLineTrendFollowingStrategy
CONFIG_CLS = DynamicSignalLineTrendFollowingStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-signal-line-trend-following"
# Legacy fixed quantity 0.01 BTC at the benchmark-window median close 64319.05 / 2000.
LEGACY_NOTIONAL = 0.01 * 64319.05 / 2000.0
STOP_PARAMS = ()
INVALID = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
]


class SignalRulesTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicSignalLineTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            length=34,
            offset=30,
            band_width=1.0,
            risk_reward=1.5,
            beluga_length=10,
            dsl_mode="Fast",
            warmup_days=10,
        )
        self.assertEqual(config.length, 34)
        self.assertEqual(config.offset, 30)
        self.assertEqual(config.risk_reward, 1.5)

    def test_long_signal_keeps_direction_and_close_based_bracket(self) -> None:
        signal = evaluate_entry(
            opens=(110.0, 109.0, 108.0),
            closes=(112.0, 111.0, 110.0),
            dsl_up=105.0,
            dsl_down=95.0,
            upper_band=100.0,
            lower_band=101.0,
            up_signal=True,
            down_signal=False,
            risk_reward=1.5,
            flat=True,
            entries_enabled=True,
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, "LONG")
        self.assertEqual(signal.stop_price, 100.0)
        self.assertEqual(signal.take_profit_price, 130.0)

    def test_short_signal_keeps_direction_and_close_based_bracket(self) -> None:
        signal = evaluate_entry(
            opens=(90.0, 91.0, 92.0),
            closes=(88.0, 89.0, 90.0),
            dsl_up=105.0,
            dsl_down=95.0,
            upper_band=100.0,
            lower_band=101.0,
            up_signal=False,
            down_signal=True,
            risk_reward=1.5,
            flat=True,
            entries_enabled=True,
        )
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, "SHORT")
        self.assertEqual(signal.stop_price, 101.0)
        self.assertEqual(signal.take_profit_price, 68.5)

    def test_entries_require_a_flat_position(self) -> None:
        signal = evaluate_entry(
            opens=(110.0, 109.0, 108.0),
            closes=(112.0, 111.0, 110.0),
            dsl_up=105.0,
            dsl_down=95.0,
            upper_band=100.0,
            lower_band=101.0,
            up_signal=True,
            down_signal=False,
            risk_reward=1.5,
            flat=False,
            entries_enabled=True,
        )
        self.assertIsNone(signal)


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DynamicSignalLineTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(config.warmup_days > 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_signal_line_trend_following as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(len(set(concrete_configs)), 1)
        self.assertEqual(len(set(concrete_strategies)), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "dynamic_signal_line_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(
            resolved.strategy_cls.__name__,
            "DynamicSignalLineTrendFollowingStrategy",
        )
        self.assertEqual(
            resolved.config_cls.__name__,
            "DynamicSignalLineTrendFollowingStrategyConfig",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(StrategyCls, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            StrategyCls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = StrategyCls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




def _bar(close=100.0):
    price = SimpleNamespace(as_double=lambda: close)
    return SimpleNamespace(open=price, high=price, low=price, close=price)


def _stub(*, flat=True, pending=False, signal=None):
    calls = []
    state = {"flat": flat, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda value: value),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_flat=lambda i: state["flat"]),
        model=SimpleNamespace(update=lambda **kw: signal),
        _exit_pending=False,
        _has_pending_orders=lambda: state["pending"],
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(bracket=lambda **kw: kw),
        submit_order_list=lambda order_list: calls.append(("bracket", order_list["order_side"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_submit_bracket"):
        setattr(stub, name, MethodType(getattr(StrategyCls, name), stub))
    return stub, calls, state


def test_bracket_entry_is_managed_sized_from_flat():
    stub, calls, _ = _stub(signal=TradeSignal("SHORT", 105.0, 90.0))
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert calls == [("size", 100.0), ("bracket", OrderSide.SELL)]


def test_no_entry_with_pending_orders():
    stub, calls, _ = _stub(pending=True, signal=TradeSignal("LONG", 95.0, 110.0))
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert calls == []


def test_protected_position_is_held():
    stub, calls, _ = _stub(flat=False, pending=True)
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert calls == []


def test_unprotected_position_closes_reduce_only_and_latches():
    stub, calls, state = _stub(flat=False, pending=False)
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(flat=True, pending=True)
    stub.model = SimpleNamespace(update=lambda **kw: TradeSignal("LONG", 95.0, 110.0))
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "bracket"]
    state["pending"] = False
    StrategyCls._process_bar(stub, _bar(), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("bracket", OrderSide.BUY)


def test_historical_bars_never_trade():
    stub, calls, _ = _stub(flat=False, signal=TradeSignal("LONG", 95.0, 110.0))
    StrategyCls._process_bar(stub, _bar(), allow_orders=False)
    assert calls == []
