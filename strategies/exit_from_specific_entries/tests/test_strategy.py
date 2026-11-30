from __future__ import annotations

from datetime import UTC
from datetime import datetime
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.exit_from_specific_entries import ExitFromSpecificEntries
from strategies.exit_from_specific_entries import ExitFromSpecificEntriesConfig
from strategies.exit_from_specific_entries.strategy import WeekdayEntrySchedule


def timestamp_ns(year: int, month: int, day: int, hour: int = 0) -> int:
    """Return a UTC timestamp in the nanoseconds consumed by schedule updates."""
    return int(datetime(year, month, day, hour, tzinfo=UTC).timestamp() * 1_000_000_000)


class WeekdayEntryScheduleTest(unittest.TestCase):
    def test_preserves_entry_and_exit_identity(self) -> None:
        schedule = WeekdayEntrySchedule()
        self.assertEqual(schedule.update(timestamp_ns(2026, 8, 10)), "ENTER:EL1")
        self.assertEqual(schedule.update(timestamp_ns(2026, 8, 11)), "ENTER:EL2")
        self.assertIsNone(schedule.update(timestamp_ns(2026, 8, 12)))
        self.assertEqual(schedule.update(timestamp_ns(2026, 8, 13)), "EXIT:EL2")
        self.assertEqual(schedule.update(timestamp_ns(2026, 8, 14)), "EXIT:EL1")

    def test_emits_only_on_first_bar_of_each_utc_day(self) -> None:
        schedule = WeekdayEntrySchedule()
        self.assertEqual(schedule.update(timestamp_ns(2026, 8, 10)), "ENTER:EL1")
        self.assertIsNone(schedule.update(timestamp_ns(2026, 8, 10, 12)))


class PackageContractTest(unittest.TestCase):
    def test_public_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.exit_from_specific_entries as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [ExitFromSpecificEntriesConfig])
        self.assertEqual(concrete_strategies, [ExitFromSpecificEntries])

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "exit_from_specific_entries",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, ExitFromSpecificEntries)
        self.assertIs(resolved.config_cls, ExitFromSpecificEntriesConfig)


if __name__ == "__main__":
    unittest.main()


# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.exit_from_specific_entries import strategy as _module
from strategies.exit_from_specific_entries.strategy import ExitFromSpecificEntries as _Strategy
from strategies.exit_from_specific_entries.strategy import ExitFromSpecificEntriesConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "exit-from-specific-entries"
_SIZER = "_qty"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = _InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = _BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["benchmark_directionality"] == "long_only"
    assert profile["shorting_supported"] is False
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
            assert venue["starting_balance"] == strategy["initial_capital"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


def _sizing_strategy(**config):
    values = dict(
        instrument_id="TEST-PERP.BINANCE",
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_equivalent_leverage=5.0,
        max_total_exposure_fraction=0.4,
    )
    values.update(config)
    return _NS(
        config=_NS(**values),
        portfolio=object(),
        cache=object(),
        instrument=_NS(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


@_pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_v3_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
    assert float(quantity) == _pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0), abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    assert event["context"]["target_notional"] == _pytest.approx(30000.0 * leverage)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == _SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert len(calls) == 1
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    attributes = {node.attr for node in _ast.walk(tree) if isinstance(node, _ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.0001, "max_total_exposure_fraction": 0.00015}, {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


# ------------------------------------------------------------ order-path harness


def _hbar(*, open_=100.0, low=100.0, high=110.0, close=105.0, ts=0):
    return _NS(
        bar_type="signal",
        ts_event=ts,
        open=_NS(as_double=lambda: open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    preset_config = _v3_config()
    cfg = {name: getattr(preset_config, name) for name in _Config.__struct_fields__}
    cfg["instrument_id"] = "TEST"
    cfg["bar_type"] = "signal"
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_BASE_ATTRS(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]



def _BASE_ATTRS():
    return {"_exit_pending": False, "open_entries": {}, "schedule": _NS(update=lambda ts: None)}


def _schedule(action):
    return {"schedule": _NS(update=lambda ts: action)}


def _with_market(strategy):
    strategy.order_factory = _NS(market=lambda **kw: _NS(kind="market", reduce_only=kw.pop("reduce_only", False), **kw))
    strategy.instrument = _NS(multiplier=1.0, make_qty=lambda raw, round_down: raw)
    strategy.config.bar_type = "signal"
    return strategy


def test_v3_monday_leg_sizes_one_long_opening_and_records_quantity():
    strategy, calls, _ = _harness(attrs=_schedule("ENTER:EL1"))
    _with_market(strategy)
    strategy.on_bar(_hbar(close=61.0))
    getattr(strategy, _SIZER).assert_called_once_with(61.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY
    assert strategy.open_entries == {"EL1": 3.0}


def test_v3_second_leg_is_sized_again_and_third_is_bounded_by_source():
    strategy, calls, _ = _harness(long=True, qty=3.0, avg=61.0, attrs=_schedule("ENTER:EL2"))
    _with_market(strategy)
    strategy.open_entries = {"EL1": 3.0}
    strategy.on_bar(_hbar(low=60.0, close=61.0))
    getattr(strategy, _SIZER).assert_called_once_with(61.0)
    assert set(strategy.open_entries) == {"EL1", "EL2"}
    strategy._enter("EL3", 61.0)
    assert getattr(strategy, _SIZER).call_count == 1


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    cfg = _v3_preset()["strategy"]
    strategy = _sizing_strategy(**{k: cfg[k] for k in (
        "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
        "max_total_exposure_fraction")})
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction  # Explicit ladder test cap.
    strategy.instrument.multiplier = 1.0
    leg = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    price = 61.146
    assert _size(strategy, gross=leg, price=price) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(strategy, gross=2 * leg, price=price) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_leg_exit_closes_recorded_quantity_reduce_only():
    strategy, calls, state = _harness(long=True, qty=6.0, avg=61.0, attrs=_schedule("EXIT:EL2"))
    _with_market(strategy)
    strategy.open_entries = {"EL1": 3.0, "EL2": 2.5}
    strategy.on_bar(_hbar(low=60.0, close=61.0))
    submitted = _submitted(calls)
    assert len(submitted) == 1
    assert submitted[0].order_side == _OrderSide.SELL and submitted[0].reduce_only is True
    assert submitted[0].quantity == 2.5
    assert strategy.open_entries == {"EL1": 3.0}
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_leg_exit_is_bounded_by_actual_position():
    strategy, calls, _ = _harness(long=True, qty=1.0, avg=61.0, attrs=_schedule("EXIT:EL1"))
    _with_market(strategy)
    strategy.open_entries = {"EL1": 3.0}
    strategy.on_bar(_hbar(low=60.0, close=61.0))
    assert _submitted(calls)[0].quantity == 1.0


def test_v3_stop_at_boundary_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0, attrs=_schedule("ENTER:EL2"))
    _with_market(strategy)
    strategy.open_entries = {"EL1": 1.0}
    strategy.schedule = _NS(update=lambda ts: None)
    strategy.on_bar(_hbar(low=90.01, high=100.0))
    assert calls == []
    strategy.on_bar(_hbar(low=90.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True and strategy.open_entries == {}
    calls.clear()
    strategy.schedule = _NS(update=lambda ts: "ENTER:EL2")
    strategy.on_bar(_hbar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_restart_position_without_recorded_legs_is_closed_through_latch():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _with_market(strategy)
    strategy.on_bar(_hbar(low=99.0, high=101.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, avg=0.0)
    _with_market(strategy)
    strategy.open_entries = {"EL1": 1.0}
    strategy.on_bar(_hbar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_pending_order_blocks_leg_actions():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_schedule("ENTER:EL1"))
    _with_market(strategy)
    strategy.on_bar(_hbar())
    getattr(strategy, _SIZER).assert_not_called()
    assert calls == []


def test_v3_stop_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_fixed_quantity_mapping_meets_venue_minimum():
    cfg = _v3_preset()["strategy"]
    notional = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert notional == _pytest.approx(61.146, abs=0.01)
    assert notional >= 5.0  # Binance USDT-M HYPEUSDT minimum notional
    assert 2 * cfg["order_fraction"] <= cfg["max_total_exposure_fraction"]
