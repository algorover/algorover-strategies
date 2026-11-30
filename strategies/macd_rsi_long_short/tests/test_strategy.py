from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_rsi_long_short import __all__
from strategies.macd_rsi_long_short.strategy import MacdRsiLongShort
from strategies.macd_rsi_long_short.strategy import MacdRsiLongShortConfig
from strategies.macd_rsi_long_short.strategy import _MacdRsi
from strategies.macd_rsi_long_short.strategy import risk_exit_reason
from strategies.macd_rsi_long_short.strategy import source_signal_active
from strategies.macd_rsi_long_short.strategy import transition_side


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_numeric_source_defaults(self) -> None:
        config = MacdRsiLongShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.fast_period, 12)
        self.assertEqual(config.slow_period, 26)
        self.assertEqual(config.signal_period, 9)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.long_macd_threshold, -0.1)
        self.assertEqual(config.long_rsi_threshold, 27.0)
        self.assertEqual(config.short_macd_threshold, 0.125)
        self.assertEqual(config.short_rsi_threshold, 81.0)
        self.assertEqual(config.take_profit_ticks, 2500.0)
        self.assertEqual(config.stop_loss_ticks, 600.0)
        self.assertEqual(config.trailing_stop_ticks, 300.0)
        self.assertEqual(config.trailing_offset_ticks, 50.0)

    def test_source_conditions_share_the_same_boolean_state(self) -> None:
        self.assertTrue(source_signal_active(-0.2, 20.0, 99.0, 100.0, -0.1, 27.0, 0.125, 81.0))
        self.assertTrue(source_signal_active(0.2, 90.0, 101.0, 100.0, -0.1, 27.0, 0.125, 81.0))
        self.assertFalse(source_signal_active(0.0, 50.0, 100.0, 100.0, -0.1, 27.0, 0.125, 81.0))

    def test_source_edges_map_to_long_then_short(self) -> None:
        self.assertEqual(transition_side(False, True), "LONG")
        self.assertEqual(transition_side(True, False), "SHORT")
        self.assertIsNone(transition_side(False, False))
        self.assertIsNone(transition_side(True, True))


class IndicatorAndRiskTest(unittest.TestCase):
    def test_all_source_indicators_initialize_within_two_days(self) -> None:
        indicator = _MacdRsi(12, 26, 9, 14)
        for close in range(48):
            indicator.update_raw(float(close + 1))
        self.assertTrue(indicator.initialized)

    def test_long_stop_loss_uses_source_tick_distance(self) -> None:
        reason, extreme = risk_exit_reason(
            "LONG", 100.0, 101.0, 93.9, 0.01, 2500.0, 600.0, 300.0, 50.0, 100.0
        )
        self.assertEqual(reason, "STOP_LOSS")
        self.assertEqual(extreme, 101.0)

    def test_short_take_profit_uses_source_tick_distance(self) -> None:
        reason, extreme = risk_exit_reason(
            "SHORT", 100.0, 101.0, 74.9, 0.01, 2500.0, 600.0, 300.0, 50.0, 100.0
        )
        self.assertEqual(reason, "TAKE_PROFIT")
        self.assertEqual(extreme, 74.9)

    def test_trailing_stop_activates_after_source_profit_distance(self) -> None:
        reason, _ = risk_exit_reason(
            "LONG", 100.0, 104.0, 103.4, 0.01, 2500.0, 600.0, 300.0, 50.0, 100.0
        )
        self.assertEqual(reason, "TRAILING_STOP")


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["MacdRsiLongShort", "MacdRsiLongShortConfig"])
        self.assertTrue(issubclass(MacdRsiLongShortConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdRsiLongShort, Strategy))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = MacdRsiLongShortConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreater(config.warmup_days, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_rsi_long_short import strategy as _module
from strategies.macd_rsi_long_short.strategy import MacdRsiLongShort as _Strategy
from strategies.macd_rsi_long_short.strategy import MacdRsiLongShortConfig as _Config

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
    assert event["strategy_slug"] == "macd-rsi-long-short"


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
    {'stop_loss_ticks': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0007506500000000001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- tick exits, latch and reversal ---------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, signal_bar_type="BT",
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.01)),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
        position_side=None, entry_price=None, favorable_extreme=None,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar", "_open",
                 "_flip", "on_position_closed", "_set_risk_state", "_clear_risk_state"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def _run(stub, side, bar=None):
    stub._advance = lambda b: (True, side)
    stub.on_bar(bar or _vbar())


def test_flat_edge_enters_and_sets_reference():
    stub, calls, _ = _stub()
    _run(stub, "LONG")
    assert calls == [("enter", _Side.BUY)]
    assert (stub.position_side, stub.entry_price) == ("LONG", 100.0)


def test_same_side_edge_never_adds():
    stub, calls, _ = _stub(long=True)
    stub._set_risk_state("LONG", 100.0)
    _run(stub, "LONG")
    assert not [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    stub._set_risk_state("SHORT", 100.0)
    _run(stub, "LONG")
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY) and stub.position_side == "LONG"


def test_tick_stop_latches_reduce_only_close():
    stub, calls, state = _stub(long=True)
    stub._set_risk_state("LONG", 100.0)
    _run(stub, None, _vbar(low=94.01))
    assert calls == []
    _run(stub, "LONG", _vbar(low=94.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, "LONG")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "LONG")
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_tick_stop():
    stub, calls, _ = _stub(short=True)
    stub._set_risk_state("SHORT", 100.0)
    _run(stub, None, _vbar(high=106.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_rebuilds_tick_exits_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, None, _vbar(high=200.5, low=194.01, close=199.0))
    assert calls == [] and stub.entry_price == 200.0
    _run(stub, None, _vbar(high=200.5, low=194.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, "LONG")
    assert calls == []
