import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_regime_leverage_stop_flip import (
    RsiRegimeLeverageStopFlip,
    RsiRegimeLeverageStopFlipConfig,
)
from strategies.rsi_regime_leverage_stop_flip.strategy import leverage_call_price


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RsiRegimeLeverageStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        RsiRegimeLeverageStopFlip(config)

    def test_leverage_call_price(self):
        entry = 100000.0
        long_stop = leverage_call_price(entry, long=True, leverage=200.0)
        short_stop = leverage_call_price(entry, long=False, leverage=200.0)
        self.assertLess(long_stop, entry)
        self.assertGreater(short_stop, entry)

    def test_trailing_exit_uses_bar_high_not_low(self):
        config = RsiRegimeLeverageStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trailing_stop=100.0,
            take_profit=999.99,
            stop_loss=999.99,
        )
        strategy = RsiRegimeLeverageStopFlip(config)
        for i in range(20):
            strategy._advance(_bar(90050.0, 89950.0, 90000.0, i + 1), trade=False)

        def _set_long_state() -> None:
            strategy._last_long_time = 100
            strategy._last_short_time = 0
            strategy._last_long_signal_time = 100
            strategy._last_short_signal_time = 0
            strategy._entry_open = 90000.0
            strategy._last_high = 90100.0
            strategy._last_low = None
            strategy._prev_rsi = 50.0

        _set_long_state()
        # high still above trail; low pierces trail — Pine long_ts uses high, not low.
        sig = strategy._advance(_bar(90150.0, 89950.0, 90000.0, 200), trade=True)
        self.assertIsNotNone(sig)
        self.assertFalse(sig["exit_long"])

        _set_long_state()
        sig2 = strategy._advance(
            _bar(89950.0, 89890.0, 89900.0, 300),
            trade=True,
        )
        self.assertIsNotNone(sig2)
        self.assertTrue(sig2["exit_long"])
        config = RsiRegimeLeverageStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RsiRegimeLeverageStopFlip(config)
        last = None
        for i in range(30):
            c = 90000.0 + math.sin(i / 4.0) * 3000.0
            last = strategy._advance(_bar(c + 400, c - 400, c, (i + 1) * 86_400_000_000_000), trade=True)
        self.assertIsNotNone(last)
        self.assertIn("enter_long", last)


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

from strategies.rsi_regime_leverage_stop_flip import strategy as _module  # noqa: E402
from strategies.rsi_regime_leverage_stop_flip.strategy import RsiRegimeLeverageStopFlip as _Strategy  # noqa: E402
from strategies.rsi_regime_leverage_stop_flip.strategy import RsiRegimeLeverageStopFlipConfig as _Config  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "rsi-regime-leverage-stop-flip"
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
    assert profile["benchmark_directionality"] == manifest["taxonomy"]["directionality"] == "long_short"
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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss": 0.001}, {"trailing_stop": 0.001}, {"margin_call_leverage": 0.5}])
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


_METHODS = ("on_bar", "_risk_exit_hit", "_reset_position_state", "_has_pending", "_flip",
            "on_position_closed", "_is_flat", "_latch_exit")


def _sig(**kw):
    base = dict(enter_long=False, enter_short=False, exit_long=False, exit_short=False,
                in_long=False, in_short=False)
    base.update(kw)
    return lambda bar, trade: base


def _stub(**kw):
    attrs = dict(_exit_pending=False, _deferred_entry=None, _entry_open=100.0, _last_high=None, _last_low=None)
    attrs.update(kw.pop("attrs", {}))
    stub = _v3_stub(methods=_METHODS, **attrs, **kw)
    stub._enter = lambda side, price, open_price: stub.calls.append(("enter", side, price, open_price))
    return stub


def test_v3_margin_call_leverage_is_not_the_managed_leverage():
    strategy = _Strategy(_v3_config())
    assert strategy.config.margin_call_leverage == 200.0
    assert strategy.config.leverage == 1.0
    assert "leverage" in _module.RsiRegimeLeverageStopFlipConfig.__struct_fields__


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub = _stub(short=True, attrs=dict(_advance=_sig(enter_long=True, in_long=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0, open_=99.0))
    assert stub.calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.0, 99.0)
    _flat(stub)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert stub.calls[-1] == ("enter", _OrderSide.BUY, 100.0, 99.0)


def test_v3_deferred_reversal_not_opened_while_exposed_or_pending():
    stub = _stub(long=True, attrs=dict(_advance=_sig(enter_short=True, in_short=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in stub.calls if c[0] == "enter"]
    _flat(stub)
    stub.state["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in stub.calls if c[0] == "enter"]


def test_v3_flat_entry_and_no_add_on_same_side():
    stub = _stub(attrs=dict(_advance=_sig(enter_long=True, in_long=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0, open_=99.0))
    assert stub.calls == [("enter", _OrderSide.BUY, 100.0, 99.0)]
    stub = _stub(long=True, attrs=dict(_advance=_sig(enter_long=True, in_long=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == []


@_pytest.mark.parametrize("side", ["long", "short"])
def test_v3_exit_latches_reduce_only_close_without_entry(side):
    exit_sig = _sig(exit_long=True, in_long=True) if side == "long" else _sig(exit_short=True, in_short=True)
    stub = _stub(**{side: True}, attrs=dict(_advance=exit_sig))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_open == 0.0
    stub._advance = _sig(enter_short=True, in_short=True) if side == "long" else _sig(enter_long=True, in_long=True)
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls[-1] == ("close", _INSTRUMENT, True)
    assert not [c for c in stub.calls if c[0] == "enter"]


def test_v3_margin_call_stop_hit_on_completed_bar():
    strategy = _Strategy(_v3_config())
    strategy._last_long_signal_time = 2
    strategy._last_short_signal_time = 1
    strategy._entry_open = 100000.0
    strategy._last_high = 100100.0
    strategy._prev_rsi = 50.0
    strategy._rsi = _NS(update_raw=lambda value: None, initialized=True, value=0.5)
    stop = _module.leverage_call_price(100000.0, long=True, leverage=200.0)
    bar = _NS(close=_price(100000.0), high=_price(100050.0), low=_price(stop), open=_price(100000.0), ts_event=3)
    assert _Strategy._advance(strategy, bar, trade=True)["exit_long"] is True


def test_v3_restart_position_not_matching_regime_is_closed():
    stub = _stub(long=True, attrs=dict(_advance=_sig(in_long=False)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert stub.calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub = _stub(long=True, attrs=dict(_advance=_sig(in_long=True), _entry_open=0.0))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert ("close", _INSTRUMENT, True) in stub.calls


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub = _stub(long=True, positions=[], attrs=dict(_advance=_sig(in_long=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0))
    assert ("close", _INSTRUMENT, True) in stub.calls


def test_v3_latch_holds_while_pending_then_releases():
    stub = _stub(pending=True, attrs=dict(_exit_pending=True, _advance=_sig(enter_long=True, in_long=True)))
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0, open_=99.0))
    assert stub._exit_pending is True and not [c for c in stub.calls if c[0] == "enter"]
    stub.state["pending"] = False
    _Strategy.on_bar(stub, _v3_bar(100.5, 99.5, 100.0, open_=99.0))
    assert stub._exit_pending is False and stub.calls[-1] == ("enter", _OrderSide.BUY, 100.0, 99.0)
