from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.stc_ma_atr_integrated_trend_strategy as package
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import StcCalculator
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import (
    StcMaAtrIntegratedTrendStrategy,
)
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import (
    StcMaAtrIntegratedTrendStrategyConfig,
)
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import entry_direction
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import update_atr_position
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import (
    update_atr_trailing_stop,
)


class StcMaAtrIntegratedTrendStrategyTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = StcMaAtrIntegratedTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
        )

        self.assertEqual(config.stc_length, 12)
        self.assertEqual(config.fast_length, 26)
        self.assertEqual(config.slow_length, 50)
        self.assertEqual(config.atr_period, 5)
        self.assertEqual(config.atr_multiplier, 3.5)
        self.assertEqual(config.ma_period, 200)
        self.assertEqual(config.take_profit_atr_multiplier, 2.0)
        self.assertEqual(config.stop_loss_multiplier, 1.0)
        self.assertTrue(config.early_stop)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = StcMaAtrIntegratedTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{
                key: value
                for key, value in values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 6, config.ma_period)
        self.assertLess(config.fast_length, config.slow_length)

    def test_atr_stop_and_color_preserve_source_branching(self):
        self.assertEqual(
            update_atr_trailing_stop(
                close=100.0,
                previous_close=None,
                previous_stop=None,
                loss=5.0,
            ),
            95.0,
        )
        self.assertEqual(
            update_atr_trailing_stop(
                close=112.0,
                previous_close=110.0,
                previous_stop=100.0,
                loss=5.0,
            ),
            107.0,
        )
        self.assertEqual(
            update_atr_position(
                close=102.0,
                previous_close=98.0,
                previous_stop=100.0,
                previous_position=-1,
            ),
            1,
        )
        self.assertEqual(
            update_atr_position(
                close=98.0,
                previous_close=102.0,
                previous_stop=100.0,
                previous_position=1,
            ),
            -1,
        )

    def test_entry_direction_preserves_long_and_short_filters(self):
        self.assertEqual(
            entry_direction(
                stc_signal=1,
                atr_position=1,
                close=101.0,
                moving_average=100.0,
            ),
            1,
        )
        self.assertEqual(
            entry_direction(
                stc_signal=-1,
                atr_position=-1,
                close=99.0,
                moving_average=100.0,
            ),
            -1,
        )
        self.assertEqual(
            entry_direction(
                stc_signal=1,
                atr_position=-1,
                close=101.0,
                moving_average=100.0,
            ),
            0,
        )

    def test_stc_calculator_emits_values_and_resets(self):
        calculator = StcCalculator(length=3, fast_length=2, slow_length=4)
        values = [calculator.update(float(value)) for value in range(1, 12)]
        self.assertIsNone(values[2])
        self.assertIsNotNone(values[-1])

        calculator.reset()
        self.assertIsNone(calculator.update(1.0))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [StcMaAtrIntegratedTrendStrategyConfig])
        self.assertEqual(strategies, [StcMaAtrIntegratedTrendStrategy])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.stc_ma_atr_integrated_trend_strategy import strategy as _module
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import StcMaAtrIntegratedTrendStrategy as _Strategy
from strategies.stc_ma_atr_integrated_trend_strategy.strategy import StcMaAtrIntegratedTrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stc-ma-atr-integrated-trend-strategy"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping (see the order_fraction description in the manifest).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.186018)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_multiplier',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.1, low=99.9, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg,
        instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_ENTRY = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_BOUND = ('on_bar', 'on_position_closed', '_has_resting_exits', '_open_position', '_has_pending_orders',
          '_latch_exit', '_has_pending', '_is_flat')


def _stub(direction=0, *, atr_position=1, placed=True, levels=None, resting=False, **kw):
    stub, calls, st = _base_stub(_BOUND, **kw)
    for position in st["positions"]:
        position.is_long = kw.get("long", False)
        position.quantity = _NS(as_double=lambda: 10.0)
    st["resting"] = resting
    stub.cache.orders_open = lambda **k: ([_NS(is_reduce_only=True)] if st["resting"] else []) + (
        [_NS(is_reduce_only=False)] if st["pending"] else [])
    stub.direction = direction
    stub._update_state = lambda bar: (stub.direction, 100.0, 2.0)
    stub._atr_stop = 95.0
    stub._atr_position = atr_position
    stub._exit_orders_placed = placed
    stub._pending_exit_levels = levels
    stub._place_exit_orders = lambda is_long, qty: calls.append(("exits", is_long))
    stub._enter = lambda d, *a: calls.append(("enter", _Side.BUY if d == 1 else _Side.SELL))
    return stub, calls, st


def test_flat_signal_enters():
    stub, calls, _ = _stub(1, placed=False)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(1, placed=False, pending=True)
    stub.on_bar(_vbar())
    assert not _entries(calls)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(1, long=True)
    stub.on_bar(_vbar())
    assert calls == []


def test_exit_orders_placed_after_fill_from_recorded_levels():
    stub, calls, _ = _stub(0, long=True, placed=False, levels=(95.0, 104.0))
    stub.on_bar(_vbar())
    assert calls == [("exits", True)]


def test_restart_with_resting_exits_keeps_position():
    stub, calls, _ = _stub(0, long=True, placed=False, resting=True)
    stub.on_bar(_vbar())
    assert calls == [] and stub._exit_orders_placed


def test_restart_without_levels_or_resting_exits_is_closed():
    stub, calls, _ = _stub(0, long=True, placed=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_atr_colour_exit_latches_until_flat():
    stub, calls, state = _stub(0, long=True, atr_position=-1)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.direction = 1
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(-1, long=True)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (-1, 100.0, 2.0, 95.0)
    deferred = stub._deferred_entry
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still long -> no entry
    assert not _entries(calls)
    stub._deferred_entry = deferred
    state.update(long=False, positions=[], pending=True)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls)
    stub._deferred_entry = deferred
    state["pending"] = False
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.SELL)


def test_entry_records_levels_only_when_sizing_approves():
    stub, calls, _ = _stub(1, placed=False)
    stub._enter = _MethodType(_Strategy._enter, stub)
    stub._qty = lambda price: None
    assert stub._enter(1, 100.0, 2.0, 95.0) is False and stub._pending_exit_levels is None
    stub._qty = lambda price: 1.0
    assert stub._enter(1, 100.0, 2.0, 95.0) is True
    assert stub._pending_exit_levels == (95.0, 104.0)
    assert calls[-1][0] == "submit" and calls[-1][1]["order_side"] == _Side.BUY

if __name__ == "__main__":
    unittest.main()
