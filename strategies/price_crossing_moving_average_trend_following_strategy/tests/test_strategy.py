from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.price_crossing_moving_average_trend_following_strategy import PriceCrossingMovingAverageTrendFollowingStrategy
from strategies.price_crossing_moving_average_trend_following_strategy import PriceCrossingMovingAverageTrendFollowingStrategyConfig
from strategies.price_crossing_moving_average_trend_following_strategy.strategy import _CrossSignal
from strategies.price_crossing_moving_average_trend_following_strategy.strategy import _MovingAverage


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PriceCrossingMovingAverageTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = PriceCrossingMovingAverageTrendFollowingStrategy(self.config)

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.price_crossing_moving_average_trend_following_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [PriceCrossingMovingAverageTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [PriceCrossingMovingAverageTrendFollowingStrategy])

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        self.assertEqual(self.config.ma_type, "HMA")
        self.assertEqual(self.config.ma_length, 100)
        self.assertEqual(self.config.source, "close")
        self.assertEqual(self.config.tolerance_pct, 0.0)
        self.assertFalse(self.config.short_only)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = PriceCrossingMovingAverageTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ma_type=strategy_values["ma_type"],
            ma_length=strategy_values["ma_length"],
            source=strategy_values["source"],
            tolerance_pct=strategy_values["tolerance_pct"],
            short_only=strategy_values["short_only"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_discovery_resolves_local_strategy(self) -> None:
        resolved = resolve_strategy("price_crossing_moving_average_trend_following_strategy")
        self.assertIs(resolved.strategy_cls, PriceCrossingMovingAverageTrendFollowingStrategy)
        self.assertIs(resolved.config_cls, PriceCrossingMovingAverageTrendFollowingStrategyConfig)

    def test_all_source_price_formulas(self) -> None:
        expected = {
            "open": 1.0,
            "high": 5.0,
            "low": 2.0,
            "close": 4.0,
            "hl2": 3.5,
            "hlc3": 11.0 / 3.0,
            "hlcc4": 3.75,
            "ohlc4": 3.0,
        }
        for source, value in expected.items():
            with self.subTest(source=source):
                actual = self.strategy._source_value(source, 1.0, 5.0, 2.0, 4.0)
                self.assertAlmostEqual(actual, value)

    def test_default_hma_warms_up_and_tracks_rising_values(self) -> None:
        indicator = _MovingAverage("HMA", 100)
        values = [indicator.update(float(value), 1.0) for value in range(1, 111)]
        self.assertTrue(all(value is None for value in values[:108]))
        self.assertIsNotNone(values[108])
        self.assertGreater(values[109], values[108])

    def test_vwma_uses_bar_volume(self) -> None:
        indicator = _MovingAverage("VWMA", 2)
        self.assertIsNone(indicator.update(10.0, 1.0))
        self.assertAlmostEqual(indicator.update(20.0, 3.0), 17.5)

    def test_tolerance_band_crosses_in_both_source_directions(self) -> None:
        signal = _CrossSignal(5.0)
        self.assertEqual(signal.update(100.0, 100.0), 0)
        self.assertEqual(signal.update(106.0, 100.0), 1)
        self.assertEqual(signal.update(100.0, 100.0), 0)
        self.assertEqual(signal.update(94.0, 100.0), -1)

    def test_negative_tolerance_is_rejected(self) -> None:
        config = PriceCrossingMovingAverageTrendFollowingStrategyConfig(
            instrument_id=self.config.instrument_id,
            bar_type=self.config.bar_type,
            tolerance_pct=-0.1,
        )
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            PriceCrossingMovingAverageTrendFollowingStrategy(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.price_crossing_moving_average_trend_following_strategy import strategy as _module
from strategies.price_crossing_moving_average_trend_following_strategy.strategy import PriceCrossingMovingAverageTrendFollowingStrategy as _Strategy
from strategies.price_crossing_moving_average_trend_following_strategy.strategy import PriceCrossingMovingAverageTrendFollowingStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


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
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "price-crossing-moving-average-trend-following-strategy"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.001},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    stub._advance_bar = lambda b: direction
    stub._target_side = _MethodType(_Strategy._target_side, stub)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _flip_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=92.01))
    assert calls == []
    _run(stub, 1, _vbar(low=92.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=108.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=184.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=184.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_order_fraction_maps_fixed_one_unit_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(61.133, rel=1e-3)


def test_short_only_long_signal_closes_short_without_entry():
    stub, calls, _ = _flip_stub(short=True)
    stub.config.short_only = True
    _run(stub, 1)
    assert calls == [("close", True)] and stub._deferred_entry is None
