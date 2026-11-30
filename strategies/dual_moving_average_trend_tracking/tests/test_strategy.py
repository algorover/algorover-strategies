import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_moving_average_trend_tracking import (
    DualMovingAverageTrendTracking,
    DualMovingAverageTrendTrackingConfig,
)
from strategies.dual_moving_average_trend_tracking import strategy as strategy_module
from strategies.dual_moving_average_trend_tracking.strategy import _Signal, _TrendSignalState

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
CLS = DualMovingAverageTrendTracking


def _bar(open_price: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        open=Price.from_str(str(open_price)),
        high=Price.from_str(str(high)),
        low=Price.from_str(str(low)),
        close=Price.from_str(str(close)),
        volume=Quantity.from_str("100"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            allow_long=True,
            allow_short=True,
            use_stops=False,
            stop_percent=5,
            use_ohlc4=False,
            use_fast_filter=True,
            fast_length=5,
            slow_length=21,
            candle_count=2,
            warmup_days=30,
            initial_capital=100000.0,
            order_fraction=1.0,
        )
        self.assertTrue(config.allow_long)
        self.assertEqual(config.fast_length, 5)
        self.assertEqual(config.slow_length, 21)
        self.assertEqual(config.candle_count, 2)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualMovingAverageTrendTrackingConfig(**values)
        strategy = DualMovingAverageTrendTracking(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)
        self.assertIsInstance(strategy, DualMovingAverageTrendTracking)

    def test_long_signal_requires_two_red_pullback_candles(self) -> None:
        state = _TrendSignalState(fast_length=2, slow_length=3, candle_count=2)
        rows = [
            (9.0, 10.5, 9.0, 10.0),
            (11.6, 12.5, 11.5, 12.0),
            (13.6, 14.5, 13.5, 14.0),
            (14.0, 14.2, 13.0, 13.5),
            (13.5, 13.8, 12.5, 13.0),
        ]
        signals = [
            state.update(
                source=close,
                open_price=open_price,
                high=high,
                low=low,
                close=close,
                use_fast_filter=True,
            )
            for open_price, high, low, close in rows
        ]
        self.assertFalse(signals[-2].long)
        self.assertTrue(signals[-1].long)
        self.assertFalse(signals[-1].short)

    def test_short_signal_requires_two_green_retracement_candles(self) -> None:
        state = _TrendSignalState(fast_length=2, slow_length=3, candle_count=2)
        rows = [
            (15.0, 15.5, 14.5, 15.0),
            (13.4, 13.5, 12.5, 13.0),
            (11.4, 11.8, 10.5, 11.0),
            (11.0, 12.0, 10.8, 11.5),
            (11.5, 12.5, 11.3, 12.0),
        ]
        signal = None
        for open_price, high, low, close in rows:
            signal = state.update(
                source=close,
                open_price=open_price,
                high=high,
                low=low,
                close=close,
                use_fast_filter=True,
            )
        assert signal is not None
        self.assertTrue(signal.short)
        self.assertFalse(signal.long)

    def test_stop_is_fixed_from_signal_close(self) -> None:
        config = DualMovingAverageTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            use_stops=True,
        )
        strategy = DualMovingAverageTrendTracking(config)
        strategy._long_stop = 95.0
        strategy._short_stop = 105.0
        self.assertTrue(strategy._stop_hit(high=101.0, low=94.0, is_long=True, is_short=False))
        self.assertTrue(strategy._stop_hit(high=106.0, low=99.0, is_long=False, is_short=True))
        self.assertFalse(strategy._stop_hit(high=104.0, low=96.0, is_long=True, is_short=False))

    def test_ohlc4_changes_channel_source(self) -> None:
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        close_strategy = DualMovingAverageTrendTracking(
            DualMovingAverageTrendTrackingConfig(**base, use_ohlc4=False),
        )
        ohlc4_strategy = DualMovingAverageTrendTracking(
            DualMovingAverageTrendTrackingConfig(**base, use_ohlc4=True),
        )
        bar = _bar(80.0, 130.0, 70.0, 100.0, 1)
        close_strategy._advance(bar)
        ohlc4_strategy._advance(bar)
        self.assertNotEqual(
            close_strategy._signals._previous_center,
            ohlc4_strategy._signals._previous_center,
        )




# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-trend-tracking"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


def _bar_stub(*, long=False, short=False, pending=False, signal=(False, False),
              avg_px_open=100.0, open_positions=None, use_stops=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, use_stops=use_stops,
                               stop_percent=5.0, allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _long_stop=None, _short_stop=None,
        _advance=lambda bar: _Signal(long=signal[0], short=signal[1]),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_loss_stop_hit", "_latch_exit", "_is_flat", "_flip", "_close_all"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=(True, False))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=(True, False))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=(True, False))
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_loss_stop_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, signal=(False, True), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_loss_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_source_stop_also_latches():
    stub, calls, _ = _bar_stub(long=True, use_stops=True, avg_px_open=100.0)
    stub._long_stop = 99.0
    CLS.on_bar(stub, _market_bar(101.0, 98.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageTrendTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"candle_count": 4},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
