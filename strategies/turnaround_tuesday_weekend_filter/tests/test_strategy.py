import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turnaround_tuesday_weekend_filter import (
    TurnaroundTuesdayWeekendFilter,
    TurnaroundTuesdayWeekendFilterConfig,
)
from strategies.turnaround_tuesday_weekend_filter.strategy import (
    _PreviousValues,
    _entry_signal,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2.0:.2f}"),
        low=Price.from_str(f"{close - 2.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=index,
        ts_init=index,
    )


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
        )

    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = TurnaroundTuesdayWeekendFilterConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ma_period=30,
            use_rsi_filter=True,
            use_atr_filter=True,
            exclude_may=True,
            order_fraction=1.0,
            warmup_days=4,
        )
        self.assertEqual(config.ma_period, 30)
        self.assertTrue(config.use_rsi_filter)
        self.assertTrue(config.use_atr_filter)
        self.assertTrue(config.exclude_may)

    def test_entry_signal_preserves_filters_and_direction(self) -> None:
        previous = _PreviousValues(90.0, 100.0, 40.0, 1.0)
        self.assertTrue(
            _entry_signal(
                weekday=0,
                month=4,
                previous=previous,
                use_rsi_filter=True,
                use_atr_filter=True,
                exclude_may=True,
            ),
        )
        self.assertFalse(
            _entry_signal(
                weekday=1,
                month=4,
                previous=previous,
                use_rsi_filter=True,
                use_atr_filter=True,
                exclude_may=True,
            ),
        )
        self.assertFalse(
            _entry_signal(
                weekday=0,
                month=5,
                previous=previous,
                use_rsi_filter=True,
                use_atr_filter=True,
                exclude_may=True,
            ),
        )

    def test_disabled_optional_filters_are_bypassed(self) -> None:
        previous = _PreviousValues(90.0, 100.0, 80.0, 0.5)
        self.assertTrue(
            _entry_signal(
                weekday=0,
                month=5,
                previous=previous,
                use_rsi_filter=False,
                use_atr_filter=False,
                exclude_may=False,
            ),
        )

    def test_indicators_produce_prior_bar_snapshot(self) -> None:
        strategy = TurnaroundTuesdayWeekendFilter(
            TurnaroundTuesdayWeekendFilterConfig(
                instrument_id=self.instrument_id,
                bar_type=self.bar_type,
            ),
        )
        for index in range(35):
            strategy._advance(_bar(self.bar_type, 100.0 + index, index))
        self.assertIsNotNone(strategy._previous)
        self.assertEqual(strategy._previous.close, 134.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = TurnaroundTuesdayWeekendFilterConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            ma_period=values["ma_period"],
            use_rsi_filter=values["use_rsi_filter"],
            use_atr_filter=values["use_atr_filter"],
            exclude_may=values["exclude_may"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.ma_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.turnaround_tuesday_weekend_filter import strategy as _module
from strategies.turnaround_tuesday_weekend_filter.strategy import TurnaroundTuesdayWeekendFilter as _Strategy
from strategies.turnaround_tuesday_weekend_filter.strategy import TurnaroundTuesdayWeekendFilterConfig as _Config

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
    assert event["strategy_slug"] == "turnaround-tuesday-weekend-filter"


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
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, restart, reversal and latch behaviour ------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], **extra}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"], _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, *a: calls.append(("enter", side)),
        unsubscribe_bars=lambda bt: calls.append(("unsubscribe",)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert ("cancel",) in calls and ("close", True) in calls


def test_latch_keeps_closing_until_flat_and_idle():
    stub, calls, live = _stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending
    live["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and not stub._exit_pending


def test_percent_stop_boundaries_from_actual_fill():
    long_stub, _, _ = _stub(long=True, avg=200.0)
    assert not long_stub._stop_hit(201.0, 200.0 - 2 * _PCT + 0.01, is_long=True)
    assert long_stub._stop_hit(201.0, 200.0 - 2 * _PCT, is_long=True)
    short_stub, _, _ = _stub(short=True, avg=200.0)
    assert not short_stub._stop_hit(200.0 + 2 * _PCT - 0.01, 199.0, is_long=False)
    assert short_stub._stop_hit(200.0 + 2 * _PCT, 199.0, is_long=False)


def test_restart_position_without_record_is_stopped():
    stub, _, _ = _stub(long=True, record=False)
    assert stub._stop_hit(101.0, 99.0, is_long=True)


_MONDAY = 1_704_067_200 * 10**9 + 2 * 3600 * 10**9  # 2024-01-01 02:00 UTC
_WEDNESDAY = _MONDAY + 2 * 86_400 * 10**9


def _tbar(ts=_MONDAY, **kw):
    bar = _mbar(**kw)
    bar.ts_event = ts
    return bar


def _run(stub, live, bar=None, enter=False):
    stub._advance = lambda *a, **kw: None
    stub._previous = None
    stub._has_pending_orders = lambda: live["pending"]
    stub._enter_long = lambda price: live.setdefault("entries", []).append(price)
    with _patch.object(_module, "_entry_signal", return_value=enter):
        _Strategy.on_bar(stub, bar or _tbar())


def test_monday_signal_enters_long():
    stub, calls, live = _stub()
    _run(stub, live, enter=True)
    assert live["entries"] == [100.0]


def test_stop_latches_reduce_only_and_blocks_entries():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, live = _stub(long=True)
    _run(stub, live, _tbar(low=100.0 - pct), enter=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, live, enter=True)
    assert stub._exit_pending and "entries" not in live
    live["pending"] = False
    _run(stub, live, enter=False)
    assert not stub._exit_pending


def test_restart_without_record_closes():
    stub, calls, live = _stub(long=True, record=False)
    _run(stub, live)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_wednesday_exit_is_reduce_only():
    stub, calls, live = _stub(long=True)
    _run(stub, live, _tbar(ts=_WEDNESDAY))
    assert calls == [("close", True)] and not stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, live = _stub(pending=True)
    _run(stub, live, enter=True)
    assert "entries" not in live


if __name__ == "__main__":
    unittest.main()
