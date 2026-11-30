import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.three_minute_breakout_strategy import ThreeMinuteBreakoutStrategy
from strategies.three_minute_breakout_strategy import ThreeMinuteBreakoutStrategyConfig
from strategies.three_minute_breakout_strategy.strategy import BreakoutLevels
from strategies.three_minute_breakout_strategy.strategy import PriceBar
from strategies.three_minute_breakout_strategy.strategy import ThreeMinuteAggregator
from strategies.three_minute_breakout_strategy.strategy import entry_signal


class ThreeMinuteBreakoutStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(ThreeMinuteBreakoutStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(ThreeMinuteBreakoutStrategy, Strategy))

    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = ThreeMinuteBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.ema_3m_period, 60)
        self.assertEqual(config.ema_1m_period, 180)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_signal_period, 9)
        self.assertEqual(config.dip_min_down_bars, 3)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))
        ThreeMinuteBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            ema_3m_period=strategy["ema_3m_period"],
            ema_1m_period=strategy["ema_1m_period"],
            rsi_period=strategy["rsi_period"],
            rsi_signal_period=strategy["rsi_signal_period"],
            dip_min_down_bars=strategy["dip_min_down_bars"],
            warmup_days=strategy["warmup_days"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

    def test_one_minute_bars_form_aligned_three_minute_ohlc(self) -> None:
        aggregator = ThreeMinuteAggregator()
        bars = [
            PriceBar(10.0, 11.0, 9.0, 10.5),
            PriceBar(10.5, 12.0, 10.0, 11.0),
            PriceBar(11.0, 11.5, 8.0, 9.0),
        ]
        self.assertIsNone(aggregator.update(bars[0], 60_000_000_000))
        self.assertIsNone(aggregator.update(bars[1], 120_000_000_000))
        self.assertEqual(
            aggregator.update(bars[2], 180_000_000_000),
            PriceBar(10.0, 12.0, 8.0, 9.0),
        )

    def test_peak_and_three_bearish_bar_dip_are_confirmed(self) -> None:
        levels = BreakoutLevels(minimum_down_bars=3)
        peak_bars = [
            PriceBar(8.0, 9.0, 7.0, 8.0),
            PriceBar(9.0, 10.0, 8.0, 9.0),
            PriceBar(10.0, 15.0, 9.0, 12.0),
            PriceBar(11.0, 13.0, 10.0, 11.0),
            PriceBar(10.0, 12.0, 9.0, 10.0),
        ]
        for bar in peak_bars:
            levels.update(bar, ema=10.0)
        self.assertEqual(levels.peak_level, 15.0)

        for bar in (
            PriceBar(9.5, 10.0, 8.5, 9.0),
            PriceBar(9.0, 9.2, 7.5, 8.0),
            PriceBar(8.0, 8.1, 6.0, 7.0),
        ):
            levels.update(bar, ema=10.0)
        self.assertEqual(levels.dip_level, 6.0)

    def test_entry_conditions_are_strict(self) -> None:
        bullish = PriceBar(100.0, 112.0, 99.0, 111.0)
        self.assertTrue(
            entry_signal(bullish, 110.0, 90.0, 105.0, 104.0, 60.0, 59.0, 55.0)
        )
        self.assertFalse(
            entry_signal(bullish, 111.0, 90.0, 105.0, 104.0, 60.0, 59.0, 55.0)
        )
        self.assertFalse(
            entry_signal(bullish, 110.0, None, 105.0, 104.0, 60.0, 59.0, 55.0)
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

from strategies.three_minute_breakout_strategy import strategy as _module
from strategies.three_minute_breakout_strategy.strategy import ThreeMinuteBreakoutStrategy as _Strategy
from strategies.three_minute_breakout_strategy.strategy import ThreeMinuteBreakoutStrategyConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-minute-breakout-strategy"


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


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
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
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed trade_size 1 HYPE x HYPEUSDT 1d median 61.133 (2026-05-22..2026-08-20) = 61.133 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entry, stop, dip exit, restart and latch behaviour ------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=False, dip=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(), levels=_NS(dip_level=dip),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _update_indicators=lambda bar: live["signal"],
        _exit_pending=False,
        _has_pending_orders=lambda: live["pending"], _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda price: calls.append(("open", price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_signal_opens_long_through_sizing_path():
    stub, calls, _ = _stub(signal=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("open", 100.0)]


def test_in_trade_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_dip_exit_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, dip=99.5)
    _Strategy.on_bar(stub, _mbar(close=99.6, low=99.4))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(close=99.4, low=99.3))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_percent_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True, signal=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "open"]
    live.update(pending=False, signal=False)
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "open"]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_or_unexpected_short_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


# --- EP-261: missing, duplicate and stale one-minute bars ----------------------------

_MINUTE_NS = 60_000_000_000

_BAR_GAP_CASES = {
    # name: (minute sequence, expected 3m EMA inputs, expected 1m EMA input count)
    "control": ([1, 2, 3, 4, 5, 6], [103.0, 106.0], 6),
    "missing_middle": ([1, 3, 4, 5, 6], [106.0], 5),
    "missing_tail": ([1, 2, 4, 5, 6], [106.0], 5),
    "duplicate": ([1, 2, 2, 3], [103.0], 3),
    "stale": ([1, 2, 3, 4, 2, 5, 6], [103.0, 106.0], 6),
}


def _price(minute: int) -> PriceBar:
    close = 100.0 + minute
    return PriceBar(close, close, close, close)


def _real_bar(minute: int):
    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.objects import Price, Quantity

    close = Price.from_str(f"{100 + minute}.00")
    return Bar(
        _v3_config().bar_type, close, close, close, close, Quantity.from_int(1),
        minute * _MINUTE_NS, minute * _MINUTE_NS,
    )


@pytest.mark.parametrize("name", list(_BAR_GAP_CASES))
def test_aggregator_emits_only_complete_unique_three_minute_windows(name):
    minutes, expected, _ = _BAR_GAP_CASES[name]
    aggregator = ThreeMinuteAggregator()
    completed = [
        bar.close
        for minute in minutes
        if (bar := aggregator.update(_price(minute), minute * _MINUTE_NS)) is not None
    ]
    assert completed == expected


@pytest.mark.parametrize("name", list(_BAR_GAP_CASES))
def test_historical_callback_feeds_only_valid_bars_to_indicators(name):
    minutes, expected_3m, expected_1m = _BAR_GAP_CASES[name]
    strategy = _Strategy(_v3_config())
    inputs_3m, inputs_1m = [], []
    original_3m, original_1m = strategy.ema_3m.update, strategy.ema_1m.update
    strategy.ema_3m.update = lambda v: inputs_3m.append(v) or original_3m(v)
    strategy.ema_1m.update = lambda v: inputs_1m.append(v) or original_1m(v)
    for minute in minutes:
        strategy.on_historical_data(_real_bar(minute))
    assert inputs_3m == expected_3m
    assert len(inputs_1m) == expected_1m


def test_rejected_bar_leaves_previous_indicator_values_untouched():
    strategy = _Strategy(_v3_config())
    for minute in (1, 2):
        strategy.on_historical_data(_real_bar(minute))
    snapshot = (
        strategy.ema_1m.value, strategy.previous_ema_1m, strategy.rsi.value,
        strategy.previous_rsi, strategy.rsi_signal.value,
        len(strategy.rsi._gains), len(strategy.rsi._losses),
    )
    strategy.on_historical_data(_real_bar(2))
    strategy.on_historical_data(_real_bar(1))
    assert snapshot == (
        strategy.ema_1m.value, strategy.previous_ema_1m, strategy.rsi.value,
        strategy.previous_rsi, strategy.rsi_signal.value,
        len(strategy.rsi._gains), len(strategy.rsi._losses),
    )


def test_duplicate_or_stale_bar_never_produces_entry_signal():
    strategy = _Strategy(_v3_config())
    for minute in (1, 2, 3):
        strategy.on_historical_data(_real_bar(minute))
    with _patch.object(_module, "entry_signal", return_value=True):
        assert strategy._update_indicators(_real_bar(4)) is True
        assert strategy._update_indicators(_real_bar(4)) is False
        assert strategy._update_indicators(_real_bar(2)) is False


def test_reset_clears_bar_ordering_state():
    strategy = _Strategy(_v3_config())
    for minute in (1, 2, 3):
        strategy.on_historical_data(_real_bar(minute))
    strategy.on_reset()
    inputs_3m = []
    original = strategy.ema_3m.update
    strategy.ema_3m.update = lambda v: inputs_3m.append(v) or original(v)
    for minute in (1, 2, 3):
        strategy.on_historical_data(_real_bar(minute))
    assert inputs_3m == [103.0]


if __name__ == "__main__":
    unittest.main()
