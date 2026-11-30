from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.sma_ichimoku_crossover import __all__
from strategies.sma_ichimoku_crossover.strategy import (
    SmaIchimokuCrossoverStrategy,
    SmaIchimokuCrossoverStrategyConfig,
    sma_ichimoku_state,
)


class SmaIchimokuCrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = SmaIchimokuCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"
            ),
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            sma_long_period=21,
            sma_short_period=19,
        )
        self.assertEqual(
            (
                config.conversion_period,
                config.base_period,
                config.lagging_span_2_period,
                config.displacement,
                config.sma_long_period,
                config.sma_short_period,
            ),
            (9, 26, 52, 26, 21, 19),
        )

    def test_long_state_preserves_source_direction_and_prior_bar_smas(self) -> None:
        values = [float(value) for value in range(1, 53)]
        state = sma_ichimoku_state(
            highs=[value + 1.0 for value in values],
            lows=[value - 1.0 for value in values],
            ohlc4_values=values,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            sma_long_period=21,
            sma_short_period=19,
        )
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state.enter_long)
        self.assertFalse(state.enter_short)
        self.assertTrue(state.close_short)

    def test_short_state_preserves_source_direction(self) -> None:
        values = [float(value) for value in range(52, 0, -1)]
        state = sma_ichimoku_state(
            highs=[value + 1.0 for value in values],
            lows=[value - 1.0 for value in values],
            ohlc4_values=values,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            sma_long_period=21,
            sma_short_period=19,
        )
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state.enter_short)
        self.assertFalse(state.enter_long)
        self.assertTrue(state.close_long)

    def test_close_condition_can_fire_without_an_entry(self) -> None:
        values = [100.0] * 51 + [90.0]
        state = sma_ichimoku_state(
            highs=[100.0] * 52,
            lows=[90.0] * 52,
            ohlc4_values=values,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            sma_long_period=21,
            sma_short_period=19,
        )
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state.close_long)
        self.assertFalse(state.enter_long)
        self.assertFalse(state.enter_short)

    def test_signal_waits_for_full_ichimoku_warmup(self) -> None:
        values = [100.0] * 51
        self.assertIsNone(
            sma_ichimoku_state(
                highs=values,
                lows=values,
                ohlc4_values=values,
                conversion_period=9,
                base_period=26,
                lagging_span_2_period=52,
                displacement=26,
                sma_long_period=21,
                sma_short_period=19,
            )
        )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        SmaIchimokuCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))

    def test_package_exports_and_discovery(self) -> None:
        exported = [SmaIchimokuCrossoverStrategy, SmaIchimokuCrossoverStrategyConfig]
        self.assertEqual(
            __all__,
            ["SmaIchimokuCrossoverStrategy", "SmaIchimokuCrossoverStrategyConfig"],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
        )
        resolved = resolve_strategy(
            "sma_ichimoku_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, SmaIchimokuCrossoverStrategy)
        self.assertIs(resolved.config_cls, SmaIchimokuCrossoverStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sma_ichimoku_crossover import strategy as _module  # noqa: E402
from strategies.sma_ichimoku_crossover.strategy import SignalState  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SmaIchimokuCrossoverStrategy
_CFG = _module.SmaIchimokuCrossoverStrategyConfig
_SLUG = "sma-ichimoku-crossover"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 1.0
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'max_total_exposure_fraction': 0.5}, {'order_fraction': 1.5, 'max_total_exposure_fraction': 1.0}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


# --- V3 behaviour: stop latch, close-first reversal, restart -------------------------


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__},
                 "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    stub._signal = signal
    stub._advance = lambda bar, trade=True: stub._signal
    stub._state = lambda: stub._signal
    stub._bars = []
    stub._last_price = 100.0
    for name in ('on_bar', '_apply_state', '_flip_or_enter', 'on_position_closed', '_latch_exit', '_stop_hit', '_is_flat', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


_LONG = SignalState(True, False, False, False)
_SHORT = SignalState(False, True, False, False)
_NONE = SignalState(False, False, False, False)


def test_v3_flat_signal_enters():
    stub, calls, _ = _flip_stub(signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("enter", _Side.BUY)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_v3_stop_loss_from_actual_fill_latches_reduce_only_close():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, state = _flip_stub(long=True, avg=100.0, signal=_NONE)
    stub.on_bar(_market_bar(low=100.0 - pct + 0.01, high=101.0, close=100.0))
    assert calls == []
    stub._signal = _LONG
    stub.on_bar(_market_bar(low=100.0 - pct, high=101.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    stub.on_bar(_market_bar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_market_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_stop_loss():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(short=True, avg=100.0, signal=_NONE)
    stub.on_bar(_market_bar(high=100.0 + pct, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False, signal=_NONE)
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_rebuilds_stop_from_avg_px_open():
    pct = _preset()["strategy"]["stop_loss_pct"]
    level = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _flip_stub(long=True, avg=200.0, signal=_NONE)
    stub.on_bar(_market_bar(low=level + 0.5, high=201.0, close=199.0))
    assert calls == []
    stub.on_bar(_market_bar(low=level, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == []


def test_v3_source_close_without_entry_is_reduce_only():
    stub, calls, _ = _flip_stub(long=True, signal=SignalState(False, False, True, False))
    stub.on_bar(_market_bar())
    assert calls == [("close", True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
