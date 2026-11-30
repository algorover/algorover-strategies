import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_engulfing_volume_breakout_long import (
    EmaEngulfingVolumeBreakoutLong,
    EmaEngulfingVolumeBreakoutLongConfig,
)
from strategies.ema_engulfing_volume_breakout_long.strategy import (
    _bullish_engulfing,
    _body_ratio,
)


def _bar(open_: float, close: float, ts: int, volume: int = 100) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    high = max(open_, close) + 10.0
    low = min(open_, close) - 10.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class EmaEngulfingVolumeBreakoutLongTests(unittest.TestCase):
    def test_config_defaults(self):
        config = EmaEngulfingVolumeBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaEngulfingVolumeBreakoutLong(config)
        self.assertEqual(strategy.config.short_ema, 15)
        self.assertEqual(strategy.config.long_ema, 30)

    def test_bullish_engulfing_pattern(self):
        self.assertTrue(
            _bullish_engulfing(102, 98, 97, 103, 99, 101, 96, 104),
        )
        self.assertGreater(_body_ratio(99, 101, 111, 89), 1.0)

    def test_advance_synthetic_bars(self):
        config = EmaEngulfingVolumeBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaEngulfingVolumeBreakoutLong(config)
        price = 60000.0
        for i in range(50):
            price += 20.0
            strategy._remember_bar(_bar(price - 5, price - 1, i, volume=100 + i))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from strategies.ema_engulfing_volume_breakout_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = EmaEngulfingVolumeBreakoutLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaEngulfingVolumeBreakoutLongConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaEngulfingVolumeBreakoutLong(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR_TYPE_V3, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
                           volume=SimpleNamespace(as_double=lambda: 100.0), ts_event=10**19)

BAR_TYPE_V3 = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _ema(value, ready=True):
    return SimpleNamespace(update_raw=lambda v: None, initialized=ready, value=value)


def _bar_stub(*, long=False, pending=False, record=True, avg_px_open=100.0, ready=False):
    calls = []
    state = {"long": long,
             "positions": [SimpleNamespace(avg_px_open=avg_px_open)] if long and record else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE_V3, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, body_ratio_min=1.0,
                               volume_mult=1.2),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _have_prev=True, _prev_open=101.0, _prev_close=99.0, _prev_low=98.0, _prev_high=102.0,
        _prev_volume=50.0, _ema_short=_ema(95.0, ready), _ema_long=_ema(90.0, ready),
        _exit_pending=False,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_remember_bar"):
        setattr(stub, name, MethodType(getattr(EmaEngulfingVolumeBreakoutLong, name), stub))
    return stub, calls, state


ENGULF = dict(high=106.0, low=96.0, close=105.0, open_=97.0)


def test_engulfing_signal_opens_long_through_sizing():
    stub, calls, _ = _bar_stub(ready=True)
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(**ENGULF))
    assert calls == [("enter", 105.0)]


def test_percent_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True)
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(95.0, 90.01, 92.0))
    assert calls == []
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(95.0, 90.0, 92.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restarted_long_is_protected_from_avg_px_open_without_recorded_state():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(185.0, 179.0, 181.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, ready=True)
    stub._exit_pending = True
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(**ENGULF))
    assert not [c for c in calls if c[0] == "enter"]
    state["long"] = False
    stub._has_pending = lambda: True
    stub._prev_open, stub._prev_close, stub._prev_low, stub._prev_high = 101.0, 99.0, 98.0, 102.0
    stub._prev_volume = 50.0
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(**ENGULF))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    stub._has_pending = lambda: False
    stub._prev_open, stub._prev_close, stub._prev_low, stub._prev_high = 101.0, 99.0, 98.0, 102.0
    stub._prev_volume = 50.0
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(**ENGULF))
    assert stub._exit_pending is False and calls[-1] == ("enter", 105.0)


def test_existing_long_blocks_new_entry():
    stub, calls, state = _bar_stub(long=True, ready=True)
    EmaEngulfingVolumeBreakoutLong.on_bar(stub, _market_bar(**ENGULF))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaEngulfingVolumeBreakoutLong(_config(**overrides))
