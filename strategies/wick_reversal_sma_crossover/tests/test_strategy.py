import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wick_reversal_sma_crossover import WickReversalSmaCrossover
from strategies.wick_reversal_sma_crossover import WickReversalSmaCrossoverConfig
from strategies.wick_reversal_sma_crossover.strategy import crossover_direction
from strategies.wick_reversal_sma_crossover.strategy import wick_reversal_signals


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(open_price: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_price:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = WickReversalSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ma_length=14,
            slow_ma_length=28,
            wick_multiplier=3.5,
            body_percentage=0.25,
            average_range_length=50,
        )
        strategy = WickReversalSmaCrossover(config)
        self.assertEqual(strategy.config.fast_ma_length, 14)
        self.assertEqual(strategy.config.slow_ma_length, 28)
        self.assertEqual(strategy.config.wick_multiplier, 3.5)
        self.assertEqual(strategy.config.body_percentage, 0.25)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = WickReversalSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_ma_length=values["fast_ma_length"],
            slow_ma_length=values["slow_ma_length"],
            wick_multiplier=values["wick_multiplier"],
            body_percentage=values["body_percentage"],
            average_range_length=values["average_range_length"],
            stop_loss_pct=values["stop_loss_pct"],
            warmup_days=values["warmup_days"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
        )
        self.assertLess(config.fast_ma_length, config.slow_ma_length)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.average_range_length)

    def test_crossover_and_crossunder_match_pine_direction(self) -> None:
        self.assertEqual(crossover_direction(9.0, 10.0, 11.0, 10.0), 1)
        self.assertEqual(crossover_direction(11.0, 10.0, 9.0, 10.0), -1)
        self.assertEqual(crossover_direction(10.0, 10.0, 10.0, 10.0), 0)
        self.assertEqual(crossover_direction(None, None, 11.0, 10.0), 0)

    def test_wick_signals_use_source_defaults(self) -> None:
        long_signal, short_signal = wick_reversal_signals(
            100.0,
            104.5,
            90.0,
            101.0,
            4.0,
            3.5,
            0.25,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        long_signal, short_signal = wick_reversal_signals(
            101.0,
            104.5,
            99.5,
            100.0,
            4.0,
            3.5,
            0.25,
        )
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_advance_detects_both_ma_cross_directions(self) -> None:
        config = WickReversalSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ma_length=2,
            slow_ma_length=3,
            average_range_length=3,
        )
        strategy = WickReversalSmaCrossover(config)
        closes = [3.0, 2.0, 1.0, 4.0, 5.0, 2.0, 1.0]
        directions = []
        for index, close in enumerate(closes, start=1):
            directions.append(
                strategy._advance(_bar(close, close + 1.0, close - 1.0, close, index)),
            )
        self.assertIn(1, directions)
        self.assertIn(-1, directions)

    def test_rejects_invalid_relationships(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ma_length"):
            WickReversalSmaCrossover(
                WickReversalSmaCrossoverConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BAR_TYPE,
                    fast_ma_length=28,
                    slow_ma_length=14,
                ),
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wick_reversal_sma_crossover import strategy as _module
from strategies.wick_reversal_sma_crossover.strategy import WickReversalSmaCrossover as _Strategy
from strategies.wick_reversal_sma_crossover.strategy import WickReversalSmaCrossoverConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "wick-reversal-sma-crossover"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert not {"notional_fraction", "quantity"} & set(preset["strategy"])
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]
_BUY, _SELL, _NONE = 1, -1, 0


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_pct=_PCT, allow_long=True),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **kw: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_at_signal_close():
    stub, calls, _ = _stub(signal=_BUY)
    _Strategy.on_bar(stub, _mbar(close=100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub2, calls2, _ = _stub(signal=_SELL)
    _Strategy.on_bar(stub2, _mbar(close=100.0))
    assert calls2 == [("enter", _Side.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=_BUY)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # order pending
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=_BUY)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_stop_from_avg_px_open_latches_without_entry():
    stub, calls, live = _stub(long=True, avg=100.0, signal=_SELL)
    boundary = 100.0 * (100.0 - _PCT) / 100.0
    _Strategy.on_bar(stub, _mbar(low=boundary + 0.01))
    assert ("cancel",) not in calls
    calls.clear()
    stub._deferred_entry = None
    _Strategy.on_bar(stub, _mbar(low=boundary))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg=200.0)
    boundary = 200.0 * (100.0 + _PCT) / 100.0
    _Strategy.on_bar(stub, _mbar(high=boundary - 0.01, low=199.0, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=boundary, low=199.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    # No in-memory entry state exists; the stop derives from the recorded average fill.
    stub, calls, _ = _stub(long=True, avg=300.0)
    _Strategy.on_bar(stub, _mbar(high=301.0, low=300.0 * (100.0 - _PCT) / 100.0, close=299.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_BUY)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
