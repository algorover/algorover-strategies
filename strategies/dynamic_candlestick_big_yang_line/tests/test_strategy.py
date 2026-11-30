from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_candlestick_big_yang_line import __all__
from strategies.dynamic_candlestick_big_yang_line.strategy import bracket_exit_reason
from strategies.dynamic_candlestick_big_yang_line.strategy import DynamicCandlestickBigYangLineConfig
from strategies.dynamic_candlestick_big_yang_line.strategy import marubozu_direction


class SourceSignalTest(unittest.TestCase):
    def test_source_defaults_preserve_long_and_short_directions(self) -> None:
        self.assertEqual(marubozu_direction(100.0, 110.0, 100.0, 109.0, 26.0, 30.0), "LONG")
        self.assertEqual(marubozu_direction(110.0, 110.0, 100.0, 100.0, 26.0, 30.0), "SHORT")

    def test_thresholds_and_zero_range_match_source_formula(self) -> None:
        self.assertIsNone(marubozu_direction(100.0, 110.0, 100.0, 108.0, 26.0, 30.0))
        self.assertIsNone(marubozu_direction(100.0, 100.0, 100.0, 100.0, 26.0, 30.0))


class BracketExitTest(unittest.TestCase):
    def test_long_uses_target_above_and_stop_below_entry(self) -> None:
        self.assertEqual(
            bracket_exit_reason("LONG", 100.0, 100.38, 99.9, 100.0, 0.37, 0.24),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            bracket_exit_reason("LONG", 100.0, 100.1, 99.75, 100.0, 0.37, 0.24),
            "STOP_LOSS",
        )

    def test_short_preserves_source_swapped_exit_distances(self) -> None:
        self.assertEqual(
            bracket_exit_reason("SHORT", 100.0, 100.38, 99.9, 100.0, 0.37, 0.24),
            "STOP_LOSS",
        )
        self.assertEqual(
            bracket_exit_reason("SHORT", 100.0, 100.1, 99.75, 100.0, 0.37, 0.24),
            "TAKE_PROFIT",
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_candlestick_big_yang_line as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = DynamicCandlestickBigYangLineConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback_period, 20)
        self.assertEqual(config.bullish_threshold, 26.0)
        self.assertEqual(config.bearish_threshold, 30.0)
        self.assertEqual(config.target_points, 37.0)
        self.assertEqual(config.stop_loss_points, 24.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy_config = DynamicCandlestickBigYangLineConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("dynamic_candlestick_big_yang_line", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "DynamicCandlestickBigYangLineStrategy")
        self.assertEqual(resolved.config_cls.__name__, "DynamicCandlestickBigYangLineConfig")





# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_candlestick_big_yang_line import strategy as _module
from strategies.dynamic_candlestick_big_yang_line.strategy import DynamicCandlestickBigYangLineStrategy as _Strategy
from strategies.dynamic_candlestick_big_yang_line.strategy import DynamicCandlestickBigYangLineConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-candlestick-big-yang-line"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"warmup_days": -1}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(1.0 * 1860.175, rel=1e-4)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_points"]["constraints"]["minimum"] > 0


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _yang_stub(**kwargs):
    stub, calls, state = _order_stub(**kwargs)
    stub._entry_reference_price = kwargs.get("avg_px_open", 100.0) if (kwargs.get("long") or kwargs.get("short")) else None
    stub._position_side = lambda: "LONG" if kwargs.get("long") else ("SHORT" if kwargs.get("short") else None)
    stub._enter = lambda direction, price: calls.append(("enter", direction, price)) or True
    stub._reference_price = _MethodType(_Strategy._reference_price, stub)
    stub._latch_exit = _MethodType(_Strategy._latch_exit, stub)
    return stub, calls, state


def _candle(open_, high, low, close):
    return _NS(bar_type=_BAR_TYPE, open=_px(open_), high=_px(high), low=_px(low), close=_px(close),
               ts_event=10)


def test_v3_bracket_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _yang_stub(long=True, avg_px_open=100.0)
    # Stop 24 ticks x 0.01 below the reference is touched; a bearish marubozu is ignored.
    _Strategy._process_bar(stub, _candle(100.0, 100.0, 99.70, 99.70), allow_orders=True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_position_without_reference_or_record_is_closed():
    stub, calls, _ = _yang_stub(long=True, open_positions=[])
    stub._entry_reference_price = None
    _Strategy._process_bar(stub, _candle(100.0, 100.05, 99.95, 100.0), allow_orders=True)
    assert ("close", _INSTRUMENT, True) in calls


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _yang_stub(short=True, avg_px_open=100.0)
    # Bullish marubozu inside the short bracket (stop 100.37, target 99.76).
    _Strategy._process_bar(stub, _candle(99.90, 100.20, 99.90, 100.20), allow_orders=True)
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == ("LONG", 100.20)
    event = _NS(instrument_id=_INSTRUMENT)
    _Strategy.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]  # old side still open
    stub2, calls2, state2 = _yang_stub(short=True, avg_px_open=100.0)
    _Strategy._process_bar(stub2, _candle(99.90, 100.20, 99.90, 100.20), allow_orders=True)
    state2["positions"] = []
    _Strategy.on_position_closed(stub2, event)
    assert calls2[-1] == ("enter", "LONG", 100.20)


def test_v3_exit_latch_blocks_entries_until_flat_without_pending():
    stub, calls, state = _yang_stub(pending=True)
    stub._exit_pending = True
    _Strategy._process_bar(stub, _candle(100.0, 101.0, 100.0, 101.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy._process_bar(stub, _candle(100.0, 101.0, 100.0, 101.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", "LONG", 101.0)
