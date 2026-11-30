from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.rsi_bollinger_bands_dual import __all__
from strategies.rsi_bollinger_bands_dual.strategy import RsiBollingerBandsDualConfig
from strategies.rsi_bollinger_bands_dual.strategy import RsiBollingerBandsDualStrategy
from strategies.rsi_bollinger_bands_dual.strategy import SourceBollingerBands
from strategies.rsi_bollinger_bands_dual.strategy import source_signals


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_standard_deviation(self) -> None:
        indicator = SourceBollingerBands(length=3, multiplier=2.1)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.1 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.1 * deviation)


class SourceSignalTest(unittest.TestCase):
    def _common(self) -> dict[str, float]:
        return {
            "previous_close": 90.0,
            "close": 96.0,
            "previous_low": 109.0,
            "low": 100.0,
            "previous_lower": 90.0,
            "lower": 95.0,
            "previous_upper": 109.0,
            "upper": 105.0,
            "previous_long_rsi": 45.0,
            "long_rsi": 46.0,
            "long_rsi_oversold": 45.0,
            "previous_short_rsi": 64.0,
            "short_rsi": 63.0,
            "short_rsi_overbought": 65.0,
        }

    def test_long_entry_requires_both_source_crossovers(self) -> None:
        self.assertEqual(source_signals(**self._common()), (True, False, True, False))

    def test_short_entry_requires_both_source_crossunders(self) -> None:
        values = self._common()
        values.update(
            previous_close=110.0,
            close=104.0,
            previous_short_rsi=65.0,
            short_rsi=64.0,
            previous_long_rsi=46.0,
            long_rsi=47.0,
        )
        self.assertEqual(source_signals(**values), (False, True, True, False))

    def test_entry_threshold_crossings_are_strict(self) -> None:
        values = self._common()
        values["long_rsi"] = 45.0
        self.assertFalse(source_signals(**values)[0])

    def test_low_crossings_drive_source_exits(self) -> None:
        values = self._common()
        values.update(previous_low=89.0, low=96.0)
        self.assertEqual(source_signals(**values)[2:], (False, True))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(__all__, ["RsiBollingerBandsDualConfig", "RsiBollingerBandsDualStrategy"])
        self.assertTrue(issubclass(RsiBollingerBandsDualConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiBollingerBandsDualStrategy, Strategy))

    def test_explicit_config_preserves_source_numeric_defaults(self) -> None:
        config = RsiBollingerBandsDualConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.long_rsi_length, 7)
        self.assertEqual(config.long_rsi_oversold, 45.0)
        self.assertEqual(config.short_rsi_length, 14)
        self.assertEqual(config.short_rsi_overbought, 65.0)
        self.assertEqual(config.bb_length, 100)
        self.assertEqual(config.bb_multiplier, 2.1)
        self.assertEqual(config.max_pyramiding, 10)
        self.assertEqual(config.order_fraction, 0.1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs/default.json").read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = RsiBollingerBandsDualConfig(**values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(preset["backtest"]["days"], 90)

    def test_marketplace_keeps_assigned_version_without_backtest_metrics(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(metadata["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(metadata["markets"]["timeframes"], ["1-hour"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_bollinger_bands_dual import strategy as _module
from strategies.rsi_bollinger_bands_dual.strategy import RsiBollingerBandsDualStrategy as _Strategy
from strategies.rsi_bollinger_bands_dual.strategy import RsiBollingerBandsDualConfig as _Config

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
    assert event["strategy_slug"] == "rsi-bollinger-bands-dual"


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
    {'order_fraction': 0.2},
    {'max_pyramiding': 11},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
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


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.enums import PositionSide as _PositionSide

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    position = _NS(id="P-1", instrument_id=_INSTRUMENT, avg_px_open=avg, quantity=1.0,
                   side=_PositionSide.LONG if long else _PositionSide.SHORT, is_open=long or short,
                   trade_ids=[])
    opening = _NS(client_order_id="ENTRY", is_reduce_only=False, is_pending_cancel=False)
    state = {"long": long, "short": short, "pending": pending,
             "position": position, "positions": [position] if (long or short) and record else [],
             "open": [], "inflight": [], "close_orders": []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})

    def market(**kwargs):
        return _NS(client_order_id=f"C-{len(state['close_orders']) + 1}", strategy_id="S-1",
                   is_closed=False, last_trade_id=None, is_reduce_only=kwargs["reduce_only"],
                   is_pending_cancel=False, side=kwargs["order_side"], quantity=kwargs["quantity"])

    def submit_close(order, *, position_id):
        assert position_id == position.id
        calls.append(("close", order.is_reduce_only))
        state["close_orders"].append(order)

    def cancel(order):
        calls.append(("cancel", order.client_order_id))
        order.is_pending_cancel = True

    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  position=lambda position_id: position,
                  order=lambda order_id: next((o for o in state["close_orders"] if o.client_order_id == order_id), None),
                  orders_for_position=lambda position_id: state["close_orders"],
                  orders_open=lambda **kw: state["open"] + ([opening] if state["pending"] else []),
                  orders_inflight=lambda **kw: state["inflight"]),
        order_factory=_NS(market=market), submit_order=submit_close, cancel_order=cancel,
        unsubscribe_bars=lambda bar_type: None,
        _exit_pending=False, _close_orders={}, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state["position"].is_open = False
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


_BIND = ("_process_bar", "_latch_exit", "_average_entry", "_risk_exit_hit", "_has_pending", "_flip",
         "on_position_closed", "_is_flat", "_submit_entry", "_current_side", "_close_source_position",
         "_refresh_close_orders", "_request_close", "_cancel_entry_orders", "on_stop")


def _dstub(layers=0, **kw):
    stub, calls, state = _stub(bind=_BIND, _layers=layers, _previous_close=100.0, _previous_low=99.0,
                               _previous_long_rsi=40.0, _previous_short_rsi=70.0, **kw)
    stub.bollinger = _NS(update=lambda c: None, previous_lower=90.0, previous_upper=110.0,
                         lower=90.0, upper=110.0)
    stub.long_rsi = _NS(update_raw=lambda c: None, initialized=True, value=0.5)
    stub.short_rsi = _NS(update_raw=lambda c: None, initialized=True, value=0.5)
    return stub, calls, state


def _run(stub, signals=(False, False, False, False), bar=None):
    with _patch.object(_module, "source_signals", return_value=signals):
        stub._process_bar(bar or _vbar(), allow_orders=True)


LONG = (True, False, False, False)
SHORT = (False, True, False, False)


def test_layers_add_up_to_source_max_pyramiding():
    stub, calls, _ = _dstub()
    _run(stub, LONG)
    assert calls == [("enter", _Side.BUY)] and stub._layers == 1
    stub, calls, _ = _dstub(layers=9, long=True)
    _run(stub, LONG)
    assert calls == [("enter", _Side.BUY)] and stub._layers == 10
    _run(stub, LONG)
    assert calls == [("enter", _Side.BUY)] and stub._layers == 10


def test_last_allowed_layer_succeeds_and_next_layer_is_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    layer = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=layer * (cfg.max_pyramiding - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=layer * cfg.max_pyramiding) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _dstub(layers=3, short=True)
    _run(stub, LONG)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls and stub._layers == 0
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["close_orders"][0].is_closed = True
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY) and stub._layers == 1


def test_band_exit_closes_reduce_only():
    stub, calls, _ = _dstub(layers=2, long=True)
    _run(stub, (False, False, True, False))
    assert calls == [("close", True)] and stub._layers == 0


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _dstub(layers=2, long=True, avg=100.0, pending=True)
    _run(stub, bar=_vbar(low=95.01))
    assert calls == []
    _run(stub, LONG, bar=_vbar(low=95.0))
    assert calls == [("cancel", "ENTRY"), ("close", True)] and stub._exit_pending
    state["close_orders"][0].is_closed = True
    _flat(state)
    state["pending"] = True
    _run(stub, LONG)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, LONG)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _dstub(layers=1, short=True, avg=100.0)
    _run(stub, bar=_vbar(high=105.0))
    assert calls == [("close", True)]


@pytest.mark.parametrize(("position_side", "closing_side", "bar"), [
    ("long", _Side.SELL, _vbar(low=95.0)),
    ("short", _Side.BUY, _vbar(high=105.0)),
])
def test_repeated_exit_waits_for_order_and_position_updates(position_side, closing_side, bar):
    stub, calls, state = _dstub(layers=1, **{position_side: True})
    _run(stub, bar=bar)
    close, = state["close_orders"]
    assert close.side == closing_side

    # The submitted order may not be in open or inflight indexes yet.
    _run(stub, bar=bar)
    state["inflight"] = [close]
    _run(stub, bar=bar)
    state.update(inflight=[], open=[close])
    _run(stub, bar=bar)
    close.is_closed, close.last_trade_id = True, "T-final"
    state["open"] = []
    _run(stub, bar=bar)
    assert calls == [("close", True)]

    _flat(state)
    _run(stub)
    assert not stub._exit_pending
    assert calls == [("close", True)]


@pytest.mark.parametrize("last_trade_id", [None, "T-partial"], ids=["rejected", "partial_then_canceled"])
def test_terminal_close_retries_only_the_remaining_position(last_trade_id):
    stub, calls, state = _dstub(layers=1, short=True)
    _run(stub, bar=_vbar(high=105.0))
    close, = state["close_orders"]
    close.is_closed, close.last_trade_id = True, last_trade_id
    if last_trade_id is not None:
        _run(stub)
        assert calls == [("close", True)]
        state["position"].trade_ids.append(last_trade_id)
        state["position"].quantity = 0.25

    _run(stub)
    assert calls == [("close", True), ("close", True)]
    assert state["close_orders"][-1].quantity == state["position"].quantity


def test_reversal_signal_exit_risk_and_stop_share_close_order():
    stub, calls, state = _dstub(layers=3, short=True)
    _run(stub, (True, False, False, True))
    close, = state["close_orders"]
    state["inflight"] = [close]
    _run(stub, bar=_vbar(high=105.0))
    stub.on_stop()
    assert calls == [("close", True)]


@pytest.mark.parametrize("active_close", [False, True])
def test_stop_cancels_opening_order_and_keeps_one_close(active_close):
    stub, calls, state = _dstub(layers=1, long=True, pending=True)
    if active_close:
        close = stub.order_factory.market(order_side=_Side.SELL, quantity=1.0, reduce_only=True)
        state["close_orders"].append(close)
        state["open"] = [close]

    stub.on_stop()
    assert calls == [("cancel", "ENTRY")] + ([] if active_close else [("close", True)])
    close, = state["close_orders"]
    assert close.side == _Side.SELL
    assert stub._close_orders == {state["position"].id: close}


def test_restart_position_without_layer_state_is_closed():
    stub, calls, _ = _dstub(layers=0, long=True)
    _run(stub, LONG)
    assert calls == [("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _dstub(layers=2, long=True, record=False)
    _run(stub)
    assert calls == [] and stub._exit_pending


def test_pending_order_blocks_next_layer():
    stub, calls, _ = _dstub(layers=1, long=True, pending=True)
    _run(stub, LONG)
    assert calls == []


def test_layer_bound_fits_envelope():
    config = _v3_config()
    assert config.order_fraction * config.max_pyramiding <= config.max_total_exposure_fraction
    assert config.leverage * config.order_fraction == pytest.approx(1.0)
