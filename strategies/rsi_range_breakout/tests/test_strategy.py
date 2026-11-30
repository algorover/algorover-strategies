import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_range_breakout.strategy import _PineRsiSignalState
from strategies.rsi_range_breakout.strategy import RSIRangeBreakout
from strategies.rsi_range_breakout.strategy import RSIRangeBreakoutConfig


class RSIRangeBreakoutTest(unittest.TestCase):
    def test_explicit_fmz_defaults(self) -> None:
        config = RSIRangeBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            rsi_period=3,
            low_threshold=35.0,
            high_threshold=80.0,
            fast_smoothing=3,
            slow_smoothing=5,
            stop_loss_fraction=0.026,
            take_profit_ticks=300,
            long_only=True,
            max_entries=10,
        )

        self.assertEqual(config.rsi_period, 3)
        self.assertEqual(config.low_threshold, 35.0)
        self.assertEqual(config.high_threshold, 80.0)
        self.assertEqual(config.fast_smoothing, 3)
        self.assertEqual(config.slow_smoothing, 5)
        self.assertEqual(config.stop_loss_fraction, 0.026)
        self.assertEqual(config.take_profit_ticks, 300)
        self.assertTrue(config.long_only)
        self.assertEqual(config.max_entries, 10)

    def test_signal_direction_matches_source_conditions(self) -> None:
        long_state = _PineRsiSignalState(3, 35.0, 80.0, 1, 2)
        short_state = _PineRsiSignalState(3, 35.0, 80.0, 1, 2)

        long_signals = [long_state.update(close) for close in (10.0, 9.0, 8.0, 7.0, 7.2, 7.3)]
        short_signals = [short_state.update(close) for close in (10.0, 11.0, 12.0, 13.0, 12.8, 12.7)]

        self.assertEqual(long_signals[-1], "BUY")
        self.assertEqual(short_signals[-1], "SELL")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        strategy_data["instrument_id"] = InstrumentId.from_str(
            strategy_data["instrument_id"],
        )
        strategy_data["bar_type"] = BarType.from_str(strategy_data["bar_type"])
        config = RSIRangeBreakoutConfig(**strategy_data)

        self.assertLess(config.low_threshold, config.high_threshold)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_discovery_resolves_exact_exports(self) -> None:
        descriptor = resolve_strategy(
            "rsi_range_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, RSIRangeBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, RSIRangeBreakout)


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

from strategies.rsi_range_breakout import strategy as _module  # noqa: E402
from strategies.rsi_range_breakout.strategy import RSIRangeBreakout as _Strategy  # noqa: E402
from strategies.rsi_range_breakout.strategy import RSIRangeBreakoutConfig as _Config  # noqa: E402


@_pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.rsi_range_breakout.strategy as strategy_module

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

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "rsi-range-breakout"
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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_fraction": 0.0005}, {"order_fraction": 0.01}])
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


_METHODS = ("on_bar", "_unprotected", "_has_pending")


class _Signal:
    def __init__(self, value):
        self.value = value

    def update(self, close):
        return self.value


def _order(order_type="STOP_MARKET", reduce_only=True, closed=False):
    from nautilus_trader.model.enums import OrderType
    return _NS(order_type=getattr(OrderType, order_type), is_reduce_only=reduce_only, is_closed=closed)


def _stub(signal="BUY", orders=(), inflight=(), **kw):
    attrs = dict(_exit_pending=False, entries_in_cycle=0, _live_bar_seen=True, signal_state=_Signal(signal))
    attrs.update(kw.pop("attrs", {}))
    stub = _v3_stub(methods=_METHODS, **attrs, **kw)
    stub.cache.orders = lambda **k: list(orders)
    stub.cache.orders_inflight = lambda **k: list(inflight)
    stub._submit_entry = lambda side, price: (stub.calls.append(("leg", side, price)),
                                              setattr(stub, "entries_in_cycle", stub.entries_in_cycle + 1))
    return stub


def test_v3_static_leg_invariant_is_validated():
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(max_entries=13))
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(long_only=False))


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected():
    stub = _stub(long=True, orders=[_order()], pending=True, attrs=dict(entries_in_cycle=9))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == [("leg", _OrderSide.BUY, 100.0)]
    assert stub.entries_in_cycle == 10
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == [("leg", _OrderSide.BUY, 100.0)]


def test_v3_sizing_counts_filled_legs_up_to_the_envelope(capsys):
    strategy = _sizing_strategy(max_equivalent_leverage=1.0)
    # Use an explicit leverage cap for this ladder-boundary scenario.
    strategy.config.max_equivalent_leverage = strategy.config.leverage * strategy.config.max_total_exposure_fraction
    cfg = strategy.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(strategy, gross=leg * (cfg.max_entries - 1), price=100.0) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    legs_at_cap = int(cfg.max_total_exposure_fraction / cfg.order_fraction)
    assert _size(strategy, gross=leg * legs_at_cap, price=100.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_real_leg_is_sized_bracketed_and_counted():
    stub = _v3_stub(methods=("_submit_entry",), entries_in_cycle=0)
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.001), make_price=lambda v: round(v, 3))
    stub._qty = lambda price: 1.5
    captured = {}
    stub.order_factory = _NS(bracket=lambda **kw: captured.update(kw) or "LIST")
    stub.submit_order_list = lambda order_list: stub.calls.append(("list", order_list))
    _Strategy._submit_entry(stub, _OrderSide.BUY, 60.0)
    assert stub.calls == [("list", "LIST")] and stub.entries_in_cycle == 1
    assert captured["quantity"] == 1.5
    assert captured["sl_trigger_price"] == round(60.0 * (1 - 0.026), 3)
    stub._qty = lambda price: None
    _Strategy._submit_entry(stub, _OrderSide.BUY, 60.0)
    assert stub.entries_in_cycle == 1


def test_v3_sell_signal_never_opens():
    stub = _stub("SELL")
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == []


def test_v3_position_without_working_stop_latches_reduce_only_close():
    stub = _stub(long=True, orders=[_order(closed=True), _order("LIMIT")])
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub.state["pending"] = True
    _flat(stub)
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert not [c for c in stub.calls if c[0] == "leg"] and stub._exit_pending is True
    stub.state["pending"] = False
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub._exit_pending is False and stub.calls[-1] == ("leg", _OrderSide.BUY, 100.0)


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub = _stub(long=True, positions=[], orders=[_order()])
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert ("close", _INSTRUMENT, True) in stub.calls


def test_v3_restart_with_position_blocks_more_legs_until_flat():
    stub = _stub(long=True, orders=[_order()], pending=True, attrs=dict(_live_bar_seen=False))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.entries_in_cycle == stub.config.max_entries
    assert stub.calls == []
