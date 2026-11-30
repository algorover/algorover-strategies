import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_overbought_oversold_adaptive import (
    RsiOverboughtOversoldAdaptive,
    RsiOverboughtOversoldAdaptiveConfig,
)
from strategies.rsi_overbought_oversold_adaptive.strategy import (
    _entry_signal,
    _risk_levels,
)


class RsiOverboughtOversoldAdaptiveTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = RsiOverboughtOversoldAdaptiveConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
            rsi_length=14,
            overbought_level=70.0,
            oversold_level=30.0,
            stop_loss_fraction=0.01,
            take_profit_fraction=0.02,
            order_fraction=0.10,
            trading_start_hour_utc=6,
            trading_end_hour_utc=17,
            warmup_days=1,
        )
        strategy = RsiOverboughtOversoldAdaptive(config)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(float(strategy.config.order_fraction), 0.10)

    def test_thresholds_direction_and_trading_window(self):
        self.assertEqual(_entry_signal(29.9, 6, 30.0, 70.0, 6, 17), OrderSide.BUY)
        self.assertEqual(_entry_signal(70.1, 16, 30.0, 70.0, 6, 17), OrderSide.SELL)
        self.assertIsNone(_entry_signal(30.0, 12, 30.0, 70.0, 6, 17))
        self.assertIsNone(_entry_signal(29.0, 5, 30.0, 70.0, 6, 17))
        self.assertIsNone(_entry_signal(71.0, 17, 30.0, 70.0, 6, 17))

    def test_percentage_risk_levels_follow_signal_close(self):
        self.assertEqual(_risk_levels(100.0, OrderSide.BUY, 0.01, 0.02), (99.0, 102.0))
        self.assertEqual(_risk_levels(100.0, OrderSide.SELL, 0.01, 0.02), (101.0, 98.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        settings = payload["strategy"]
        config = RsiOverboughtOversoldAdaptiveConfig(
            **{
                **settings,
                "instrument_id": InstrumentId.from_str(settings["instrument_id"]),
                "bar_type": BarType.from_str(settings["bar_type"]),
            },
        )
        self.assertLess(float(config.oversold_level), float(config.overbought_level))
        self.assertTrue(settings["bar_type"].startswith(f"{settings['instrument_id']}-"))
        self.assertGreater(int(config.warmup_days), 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], settings["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.rsi_overbought_oversold_adaptive as package

        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(config_types, [RsiOverboughtOversoldAdaptiveConfig])
        self.assertEqual(strategy_types, [RsiOverboughtOversoldAdaptive])

    def test_local_discovery(self):
        self.assertIsNotNone(resolve_strategy(
            "rsi_overbought_oversold_adaptive",
            strategies_root=Path(__file__).resolve().parents[2],
        ))


from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_overbought_oversold_adaptive import strategy as _module  # noqa: E402
from strategies.rsi_overbought_oversold_adaptive.strategy import RsiOverboughtOversoldAdaptive as _Strategy  # noqa: E402
from strategies.rsi_overbought_oversold_adaptive.strategy import RsiOverboughtOversoldAdaptiveConfig as _Config  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "rsi-overbought-oversold-adaptive"
_INSTRUMENT = "TEST-PERP.BINANCE"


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
    for legacy in ("notional_fraction", "quantity", "trade_size", "allocation_fraction", "order_cash"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert list(definitions) == list(strategy)
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, item in definitions.items():
        if "stop" in name or "loss" in name:
            assert item["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert profile["benchmark_directionality"] == manifest["taxonomy"]["directionality"] == "long_only"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


def _sizing_strategy(**config):
    values = dict(_v3_preset()["strategy"])
    values.update(instrument_id=_INSTRUMENT, max_equivalent_leverage=20.0)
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
        result = getattr(_Strategy, "_qty")(strategy, price)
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
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == _pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    assert event["context"]["target_notional"] == _pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction)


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss_fraction": 0.00005}])
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def _price(value):
    return _NS(as_double=lambda: value)


def _v3_bar(high, low, close, *, open_=None, ts=0):
    return _NS(bar_type=None, high=_price(high), low=_price(low), close=_price(close),
               open=_price(close if open_ is None else open_), ts_event=ts)


def _v3_stub(*, long=False, short=False, positions=None, pending=False, avg=100.0,
             methods=(), config=None, **attrs):
    """Behaviour stub: real strategy methods listed in ``methods`` bound to fake engine state."""
    calls = []
    if positions is None:
        positions = ([_NS(avg_px_open=avg, is_long=long, is_short=short)]
                     if (long or short) else [])
    state = {"long": long, "short": short, "positions": positions, "pending": pending}
    import msgspec as _msgspec

    values = dict(_msgspec.structs.asdict(_v3_config()))
    values.update(instrument_id=_INSTRUMENT, bar_type=None)
    values.update(config or {})
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0), signal_bar_type=None, state=state, calls=calls,
        config=_NS(**values),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: ["order"] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args, **kw: calls.append(("enter",) + args),
    )
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    for name, value in attrs.items():
        setattr(stub, name, value)
    return stub


def _flat(stub):
    stub.state.update(long=False, short=False, positions=[])


_METHODS = ("on_bar", "_stop_hit", "_latch_exit", "_has_pending", "_exit_was_hit", "_clear_exit",
            "_close_position", "_submit_target", "_flip", "on_position_closed", "_is_flat")


class _Rsi:
    def __init__(self, value):
        self.value = value
        self.initialized = True

    def update_raw(self, value):
        pass


def _stub(**kw):
    return _v3_stub(methods=_METHODS, _exit_pending=False, _deferred_entry=None, _exit_side=None,
                    _stop_price=None, _target_price=None, _rsi=_Rsi(0.5), **kw)


_IN_WINDOW = 10 * 3_600_000_000_000


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub = _stub(short=True)
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert stub.calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.0)
    _flat(stub)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert stub.calls[-1] == ("enter", _OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_exposed_or_pending():
    stub = _stub(short=True)
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in stub.calls if c[0] == "enter"]
    stub = _stub(short=True)
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    _flat(stub)
    stub.state["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in stub.calls if c[0] == "enter"]


def test_v3_flat_signal_enters_and_same_side_does_not_add():
    stub = _stub()
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert stub.calls == [("enter", _OrderSide.BUY, 100.0)]
    stub = _stub(long=True, avg=100.0)
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0, ts=_IN_WINDOW))
    assert stub.calls == []


@_pytest.mark.parametrize("side", ["long", "short"])
def test_v3_stop_from_average_fill_latches_reduce_only_close(side):
    stub = _stub(**{side: True}, avg=100.0)
    safe = _v3_bar(110.0 - 0.01, 90.0 + 0.01, 100.0, ts=0)
    _Strategy.on_bar(stub, safe)
    assert stub.calls == []
    breach = _v3_bar(110.0, 95.0, 100.0) if side == "short" else _v3_bar(105.0, 90.0, 100.0)
    _Strategy.on_bar(stub, breach)
    assert stub.calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert stub.calls[-1] == ("close", _INSTRUMENT, True)
    assert not [c for c in stub.calls if c[0] == "enter"]


def test_v3_latch_holds_while_pending_then_releases():
    stub = _stub(pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert stub._exit_pending is True and not [c for c in stub.calls if c[0] == "enter"]
    stub.state["pending"] = False
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert stub._exit_pending is False and stub.calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub = _stub(long=True, positions=[])
    _Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0, ts=_IN_WINDOW))
    assert ("close", _INSTRUMENT, True) in stub.calls
    assert not [c for c in stub.calls if c[0] == "enter"]
