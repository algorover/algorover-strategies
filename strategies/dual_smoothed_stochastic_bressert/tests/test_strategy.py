from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy as NautilusStrategy

import strategies.dual_smoothed_stochastic_bressert as package
from strategies.dual_smoothed_stochastic_bressert.strategy import DualSmoothedStochasticBressertStrategy
from strategies.dual_smoothed_stochastic_bressert.strategy import DualSmoothedStochasticBressertStrategyConfig
from strategies.dual_smoothed_stochastic_bressert.strategy import _DssBressert
from strategies.dual_smoothed_stochastic_bressert import strategy as strategy_module


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_ROOT
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DualSmoothedStochasticBressertStrategy
CONFIG_CLS = DualSmoothedStochasticBressertStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "dual-smoothed-stochastic-bressert"
LEGACY_NOTIONAL = 63924.6 / 100000.0
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"oversold": 90.0},
]


class DualSmoothedStochasticBressertStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_smoothed_stochastic_bressert")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_smoothed_stochastic_bressert")
            and issubclass(value, NautilusStrategy)
            and value is not NautilusStrategy
        ]

        self.assertEqual(configs, [DualSmoothedStochasticBressertStrategyConfig])
        self.assertEqual(strategies, [DualSmoothedStochasticBressertStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_smoothed_stochastic_bressert",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualSmoothedStochasticBressertStrategy)
        self.assertIs(descriptor.config_cls, DualSmoothedStochasticBressertStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = DualSmoothedStochasticBressertStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            pds=10,
            ema_length=9,
            trigger_length=5,
            overbought=80.0,
            oversold=20.0,
            reverse=False,
            initial_capital=100000.0,
            order_fraction=0.5,
        )

        self.assertEqual(config.pds, 10)
        self.assertEqual(config.ema_length, 9)
        self.assertEqual(config.trigger_length, 5)
        self.assertEqual(config.overbought, 80.0)
        self.assertEqual(config.oversold, 20.0)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualSmoothedStochasticBressertStrategyConfig, payload["strategy"])

        self.assertLess(config.oversold, config.overbought)
        self.assertGreaterEqual(config.warmup_days * 12, 19)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_indicator_applies_two_stochastic_windows(self) -> None:
        indicator = _DssBressert(pds=2, ema_length=1, trigger_length=1)

        self.assertIsNone(indicator.update(10.0, 0.0, 5.0))
        self.assertIsNone(indicator.update(20.0, 0.0, 20.0))
        self.assertEqual(indicator.update(30.0, 10.0, 10.0), (0.0, 0.0))
        self.assertEqual(indicator.update(40.0, 10.0, 40.0), (100.0, 100.0))

    def test_signal_preserves_source_direction_latching_and_reverse(self) -> None:
        signal = DualSmoothedStochasticBressertStrategy._next_signal

        self.assertEqual(
            signal(previous=0, dss=15.0, trigger=10.0, overbought=80.0, oversold=20.0, reverse=False),
            -1,
        )
        self.assertEqual(
            signal(previous=-1, dss=50.0, trigger=50.0, overbought=80.0, oversold=20.0, reverse=False),
            -1,
        )
        self.assertEqual(
            signal(previous=-1, dss=85.0, trigger=90.0, overbought=80.0, oversold=20.0, reverse=False),
            1,
        )
        self.assertEqual(
            signal(previous=0, dss=15.0, trigger=10.0, overbought=80.0, oversold=20.0, reverse=True),
            1,
        )

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(marketplace["slug"], "dual-smoothed-stochastic-bressert")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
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
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, direction=0, pending=False, signal=0, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if direction else []
    state = {"positions": positions if open_positions is None else open_positions,
             "signal": signal, "direction": direction, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stopped_signal=0,
        _update_signal=lambda bar: state["signal"],
        _current_direction=lambda: state["direction"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(direction=-1, signal=1)
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, state = _bar_stub(direction=-1, signal=1)
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    state["positions"] = []
    state["pending"] = True
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_entry_uses_sizing_path_and_same_side_does_not_add():
    stub, calls, _ = _bar_stub(signal=-1)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(direction=1, signal=1)
    Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_stop_loss_latches_and_blocks_same_direction_until_signal_changes():
    stub, calls, state = _bar_stub(direction=1, signal=1, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stopped_signal == 1
    state["direction"] = 0
    state["positions"] = []
    Strategy.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    state["signal"] = -1
    Strategy.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert calls[-1] == ("enter", OrderSide.SELL, 95.0) and stub._stopped_signal == 0


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(direction=-1, signal=-1, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(direction=1, signal=1, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
