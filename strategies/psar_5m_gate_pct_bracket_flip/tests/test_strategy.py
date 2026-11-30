import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.psar_5m_gate_pct_bracket_flip import (
    Psar5mGatePctBracketFlip,
    Psar5mGatePctBracketFlipConfig,
)

BAR_1M = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
BAR_5M = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 60_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Psar5mGatePctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_1M,
        )
        self.assertEqual(Psar5mGatePctBracketFlip(config).config.filter_bar_spec, "5-MINUTE-LAST-EXTERNAL")

    def test_advance_smoke(self):
        strategy = Psar5mGatePctBracketFlip(
            Psar5mGatePctBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_1M,
            ),
        )
        for i in range(30):
            strategy._advance_filter(_bar(BAR_5M, 50000.0 + i, i))
            strategy._advance_signal(_bar(BAR_1M, 50000.0 + i * 0.5, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.psar_5m_gate_pct_bracket_flip import strategy as _v3_module
from strategies.psar_5m_gate_pct_bracket_flip.strategy import Psar5mGatePctBracketFlip as _V3Strategy
from strategies.psar_5m_gate_pct_bracket_flip.strategy import Psar5mGatePctBracketFlipConfig as _V3Config

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    assert float(one) == _v3_pytest.approx(
        cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "psar-5m-gate-pct-bracket-flip"


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3Strategy(_v3_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for field, definition in definitions.items():
        if "stop" in field and field.endswith("pct"):
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _v3_market_bar(high, low, close, open_=None, bar_type=None):
    return _V3NS(bar_type=bar_type, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close),
                 open=_V3NS(as_double=lambda: close if open_ is None else open_))

_V3_SIGNAL = _V3BarType.from_str("INSTR-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _v3_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
             signals=(False, False), entry=None):
    calls = []
    positions = [_V3NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    cfg = _v3_preset()["strategy"]
    stub = _V3NS(
        id="S-1", signal_bar_type=_V3_SIGNAL, filter_bar_type=None, instrument=object(),
        config=_V3NS(**{**cfg, "instrument_id": _V3_INSTRUMENT}),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _entry_price=entry,
        _filter_sar_prev=100.0, _prev_sar=100.0,
        _advance_signal=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in (
        "_hard_stop_hit", "_source_exit", "_average_entry", "_latch_exit", "_is_flat",
        "_open_or_defer", "_note_signal_time", "_moved_past_pending", "_settle_pending_entry",
        "_awaiting_aligned_filter", "_evaluate_entry", "_filter_as_of",
    ):
        setattr(stub, name, _V3MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def _v3_bar(high, low, close, open_):
    return _v3_market_bar(high, low, close, open_=open_, bar_type=_V3_SIGNAL)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _v3_stub(short=True, signals=(True, False), entry=100.0)
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.9, 100.5, 100.0))
    assert calls == [("close", _V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_V3Side.BUY, 100.5)
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert calls[-1] == ("enter", _V3Side.BUY, 100.5)


def test_v3_deferred_flip_not_opened_while_exposed_or_pending():
    stub, calls, _ = _v3_stub(short=True, signals=(True, False), entry=100.0)
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.9, 100.5, 100.0))
    _V3Strategy.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _v3_stub(short=True, signals=(True, False), entry=100.0)
    _V3Strategy.on_bar(stub2, _v3_bar(101.0, 99.9, 100.5, 100.0))
    state2["positions"] = []
    state2["pending"] = True
    _V3Strategy.on_position_closed(stub2, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_hard_stop_from_avg_px_open_latches_reduce_only_close():
    pct = _v3_preset()["strategy"]["hard_stop_loss_pct"]
    stub, calls, _ = _v3_stub(long=True, entry=100.0)
    _V3Strategy.on_bar(stub, _v3_bar(100.0, 100.0 - pct + 0.01, 99.0, 99.5))
    assert calls == []
    _V3Strategy.on_bar(stub, _v3_bar(100.0, 100.0 - pct, 99.0, 99.5))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_hard_stop_uses_actual_average_entry():
    pct = _v3_preset()["strategy"]["hard_stop_loss_pct"]
    stub, calls, _ = _v3_stub(short=True, entry=100.0)
    _V3Strategy.on_bar(stub, _v3_bar(100.0 + pct, 99.0, 100.0, 100.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_restart_rebuilds_source_entry_reference_from_avg_px_open():
    stub, calls, _ = _v3_stub(long=True, avg_px_open=100.0, entry=None, signals=(False, True))
    _V3Strategy.on_bar(stub, _v3_bar(100.1, 99.9, 100.0, 100.0))
    assert stub._entry_price == 100.0 and not [c for c in calls if c[0] == "close"]
    # Source take profit: opposite cross with profit above long_take_profit_pct (raw ratio).
    _V3Strategy.on_bar(stub, _v3_bar(125.0, 119.0, 121.0, 124.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_restart_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, open_positions=[])
    _V3Strategy.on_bar(stub, _v3_bar(100.1, 99.9, 100.0, 100.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _v3_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.9, 100.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.9, 100.5, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 100.5)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _v3_stub(long=True, signals=(True, False), entry=100.0)
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.9, 100.5, 100.0))
    assert calls == []


@_v3_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.0005},
])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


# --- 5m filter as-of the 1m close -------------------------------------------------

_FIVE_MIN_NS = 300_000_000_000
_CLOSE_TS = int(datetime(2026, 11, 1, 7, 25, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
_PRIOR_FILTER_SAR = 87.6543348
_ALIGNED_FILTER_SAR = 88.099


def _px(value: float) -> Price:
    return Price.from_str(f"{value:.8f}")


def _ohlc(bar_type: BarType, ts: int, open_: float, high: float, low: float, close: float) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=_px(open_),
        high=_px(high),
        low=_px(low),
        close=_px(close),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _aligned_replay(*, primed: bool = True):
    """15:25 Beijing close: 1m bullish cross and +0.0718% gain, between the two filter SARs.

    The prior 5m close has already stored 87.6543348. The 5m bar at this close
    carries prior SAR 88.099, which the 87.763 close does not clear.
    """
    real = Psar5mGatePctBracketFlip(
        Psar5mGatePctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_1M,
            long_preceding_gain_pct=0.05,
        ),
    )
    entries: list[tuple] = []
    state = {"inflight": False}
    strategy = _V3NS(
        instrument=object(),
        signal_bar_type=real.signal_bar_type,
        filter_bar_type=real.filter_bar_type,
        config=real.config,
        _sar=real._sar,
        _filter_sar=real._filter_sar,
        _filter_marks=real._filter_marks,
        _filter_applied=real._filter_applied,
        _pending_aligned_entry=None,
        _last_signal_ts=None,
        _prev_sar=87.706,
        _prev_close=87.695,
        _filter_sar_prev=_PRIOR_FILTER_SAR,
        _deferred_entry=None,
        _exit_pending=False,
        _entry_price=None,
        portfolio=_V3NS(is_net_long=lambda _i: False, is_net_short=lambda _i: False),
        cache=_V3NS(
            positions_open=lambda **_kw: [],
            orders_open=lambda **_kw: [],
            orders_inflight=lambda **_kw: [object()] if state["inflight"] else [],
        ),
        id="S-align",
    )
    sar = strategy._sar
    sar._highs[:] = [87.8, 87.8]
    sar._lows[:] = [87.4, 87.4]
    sar._closes[:] = [87.6, 87.695]
    sar.value = 87.706
    sar._extreme = 87.50
    sar._acceleration = 0.02
    sar._below = False
    for name in (
        "on_bar", "_advance_filter", "_advance_signal", "_has_pending", "_open_or_defer",
        "_latch_exit", "_hard_stop_hit", "_source_exit", "_is_flat", "_average_entry",
        "_note_signal_time", "_moved_past_pending", "_settle_pending_entry",
        "_awaiting_aligned_filter", "_evaluate_entry", "_filter_as_of",
    ):
        setattr(strategy, name, _V3MethodType(getattr(Psar5mGatePctBracketFlip, name), strategy))
    strategy._enter = lambda side, price: (entries.append((side, price)), state.update(inflight=True))
    if primed:
        strategy._filter_sar.value = _PRIOR_FILTER_SAR
        strategy._advance_filter(_ohlc(BAR_5M, _CLOSE_TS - _FIVE_MIN_NS, 87.2, 87.8, 87.1, 87.6))
        strategy._filter_sar.value = _ALIGNED_FILTER_SAR
    else:
        # Filter can already emit a snapshot, but this boundary has not been applied.
        strategy._filter_sar.value = 80.0
        strategy._filter_sar_prev = None
    signal = _ohlc(BAR_1M, _CLOSE_TS, 87.700, 87.800, 87.690, 87.763)
    filter_bar = _ohlc(BAR_5M, _CLOSE_TS, 87.700, 87.900, 87.600, 87.763)
    return strategy, entries, signal, filter_bar


def test_aligned_close_uses_the_same_five_minute_sar_for_either_callback_order():
    """Breaks if a 1m bar closing with a 5m bar reads the previous 5m snapshot."""
    for first_name in ("filter", "signal"):
        strategy, entries, signal, filter_bar = _aligned_replay()
        first, second = (filter_bar, signal) if first_name == "filter" else (signal, filter_bar)
        strategy.on_bar(first)
        strategy.on_bar(second)
        assert entries == []


def test_first_filter_snapshot_follows_the_five_minute_bar_when_one_minute_is_first():
    """Breaks if the first published 5m snapshot is skipped when the 1m bar arrives first."""
    for first_name in ("filter", "signal"):
        strategy, entries, signal, filter_bar = _aligned_replay(primed=False)
        first, second = (filter_bar, signal) if first_name == "filter" else (signal, filter_bar)
        strategy.on_bar(first)
        strategy.on_bar(second)
        assert entries == [(_V3Side.BUY, 87.763)]


def test_minute_inside_the_five_minute_window_still_uses_the_previous_filter():
    """Breaks if a non-boundary 1m bar waits for, or reads, the next 5m SAR."""
    strategy, entries, _signal, _filter_bar = _aligned_replay()
    interior = _ohlc(BAR_1M, _CLOSE_TS - 60_000_000_000, 87.700, 87.800, 87.690, 87.763)
    strategy.on_bar(interior)
    assert entries == [(_V3Side.BUY, 87.763)]


def test_missing_aligned_five_minute_bar_uses_the_previous_filter_on_the_next_minute():
    """Breaks if a boundary 1m bar enters before its 5m bar, or stays held forever."""
    strategy, entries, signal, _filter_bar = _aligned_replay()
    strategy.on_bar(signal)
    assert entries == []
    later = _ohlc(BAR_1M, _CLOSE_TS + 60_000_000_000, 87.700, 87.800, 87.690, 87.763)
    strategy.on_bar(later)
    assert entries == [(_V3Side.BUY, 87.763)]


def test_repeated_five_minute_bar_keeps_the_filter_snapshot():
    """Breaks if a duplicate 5m close advances SAR again and overwrites the snapshot."""
    strategy, entries, signal, filter_bar = _aligned_replay()
    strategy.on_bar(filter_bar)
    value_after_first = strategy._filter_sar.value
    strategy.on_bar(filter_bar)
    strategy.on_bar(signal)
    assert strategy._filter_sar.value == value_after_first
    assert entries == []


def test_repeated_one_minute_bar_does_not_enter_again():
    """Breaks if the same 1m close updates signal SAR twice."""
    strategy, entries, signal, _filter_bar = _aligned_replay()
    interior = _ohlc(BAR_1M, _CLOSE_TS - 60_000_000_000, 87.700, 87.800, 87.690, 87.763)
    strategy.on_bar(interior)
    sar_after_first = strategy._sar.value
    strategy.on_bar(interior)
    assert strategy._sar.value == sar_after_first
    assert entries == [(_V3Side.BUY, 87.763)]
