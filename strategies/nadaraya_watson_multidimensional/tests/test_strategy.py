from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.nadaraya_watson_multidimensional.strategy import MultidimensionalSignal
from strategies.nadaraya_watson_multidimensional.strategy import NadarayaWatsonMultidimensional
from strategies.nadaraya_watson_multidimensional.strategy import NadarayaWatsonMultidimensionalConfig
from strategies.nadaraya_watson_multidimensional.strategy import crossover_signal
from strategies.nadaraya_watson_multidimensional.strategy import nadaraya_watson
from strategies.nadaraya_watson_multidimensional.strategy import protective_exit_hit


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


class NadarayaWatsonMultidimensionalTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        config = NadarayaWatsonMultidimensionalConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            w_technical=0.4,
            w_emotional=0.2,
            w_extrasensory=0.2,
            w_intentional=0.2,
            smooth_length=20,
            bandwidth=20.0,
            stop_loss_pct=1.5,
            take_profit_pct=3.0,
            trend_length=200,
            rsi_filter_level=50,
            order_fraction=0.10,
            warmup_days=1,
        )
        strategy = NadarayaWatsonMultidimensional(config)
        self.assertEqual(strategy.config.smooth_length, 20)
        self.assertEqual(strategy.config.trend_length, 200)
        self.assertAlmostEqual(float(strategy.config.stop_loss_pct), 1.5)
        self.assertAlmostEqual(float(strategy.config.take_profit_pct), 3.0)

    def test_warmup_covers_nested_smoothing(self) -> None:
        hourly_bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        with self.assertRaises(ValueError):
            NadarayaWatsonMultidimensional(
                NadarayaWatsonMultidimensionalConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=hourly_bar_type,
                    smooth_length=20,
                    trend_length=50,
                    warmup_days=3,
                ),
            )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = NadarayaWatsonMultidimensionalConfig(**strategy_values)
        strategy = NadarayaWatsonMultidimensional(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, NadarayaWatsonMultidimensional)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("nadaraya_watson_multidimensional")
        self.assertIs(descriptor.config_cls, NadarayaWatsonMultidimensionalConfig)
        self.assertIs(descriptor.strategy_cls, NadarayaWatsonMultidimensional)

    def test_kernel_preserves_source_weight_direction(self) -> None:
        expected_weights = [
            1.0,
            0.9950124791926823,
            0.9801986733067553,
        ]
        expected = sum(weight * value for weight, value in zip(expected_weights, [1.0, 2.0, 3.0]))
        expected /= sum(expected_weights)
        self.assertAlmostEqual(nadaraya_watson([1.0, 2.0, 3.0], 10.0), expected)

    def test_crossover_direction_and_filters_match_source(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_value=99.0,
                previous_reference=100.0,
                value=101.0,
                reference=100.0,
                close=102.0,
                trend_average=100.0,
                rsi=55.0,
                rsi_filter_level=50,
            ),
            "LONG",
        )
        self.assertEqual(
            crossover_signal(
                previous_value=101.0,
                previous_reference=100.0,
                value=99.0,
                reference=100.0,
                close=98.0,
                trend_average=100.0,
                rsi=45.0,
                rsi_filter_level=50,
            ),
            "SHORT",
        )
        self.assertIsNone(
            crossover_signal(
                previous_value=99.0,
                previous_reference=100.0,
                value=101.0,
                reference=100.0,
                close=99.0,
                trend_average=100.0,
                rsi=55.0,
                rsi_filter_level=50,
            ),
        )

    def test_protective_exits_cover_long_and_short_levels(self) -> None:
        self.assertTrue(
            protective_exit_hit(
                high=101.0,
                low=98.5,
                entry=100.0,
                is_long=True,
                stop_loss_pct=1.5,
                take_profit_pct=3.0,
            ),
        )
        self.assertTrue(
            protective_exit_hit(
                high=103.1,
                low=99.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=1.5,
                take_profit_pct=3.0,
            ),
        )
        self.assertTrue(
            protective_exit_hit(
                high=101.6,
                low=99.0,
                entry=100.0,
                is_long=False,
                stop_loss_pct=1.5,
                take_profit_pct=3.0,
            ),
        )
        self.assertFalse(
            protective_exit_hit(
                high=101.0,
                low=99.0,
                entry=100.0,
                is_long=True,
                stop_loss_pct=1.5,
                take_profit_pct=3.0,
            ),
        )

    def test_signal_warmup_covers_all_source_indicators(self) -> None:
        signal = MultidimensionalSignal(
            w_technical=0.4,
            w_emotional=0.2,
            w_extrasensory=0.2,
            w_intentional=0.2,
            smooth_length=20,
            bandwidth=20.0,
            trend_length=200,
            rsi_filter_level=50,
        )
        for index in range(199):
            self.assertIsNone(
                signal.update(
                    high=101.0 + index * 0.01,
                    low=99.0 + index * 0.01,
                    close=100.0 + index * 0.01,
                ),
            )
        signal.update(high=103.0, low=101.0, close=102.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.nadaraya_watson_multidimensional import strategy as _module
from strategies.nadaraya_watson_multidimensional.strategy import NadarayaWatsonMultidimensional as _Strategy
from strategies.nadaraya_watson_multidimensional.strategy import NadarayaWatsonMultidimensionalConfig as _Config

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
        result = _Strategy._position_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "nadaraya-watson-multidimensional"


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
    {'order_fraction': 0.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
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
    stub._update_signal = lambda bar: {1: "LONG", -1: "SHORT", 0: None}[direction]
    stub._average_entry_price = lambda: (
        float(stub.cache.positions_open()[0].avg_px_open) if stub.cache.positions_open() else None
    )
    stub.config.bar_type = "BT"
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
    _run(stub, 0, _vbar(low=98.51))
    assert calls == []
    _run(stub, 1, _vbar(low=98.5))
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
    _run(stub, 0, _vbar(high=101.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=197.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=197.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []
