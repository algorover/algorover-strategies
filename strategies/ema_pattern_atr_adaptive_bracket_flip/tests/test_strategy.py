import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_pattern_atr_adaptive_bracket_flip import (
    EmaPatternAtrAdaptiveBracketFlip,
    EmaPatternAtrAdaptiveBracketFlipConfig,
)


def _bar(
    bar_type: BarType,
    open_: float,
    high: float,
    low: float,
    close: float,
    ts: int,
    volume: float = 500.0,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        self.config = EmaPatternAtrAdaptiveBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_short_length=3,
            ema_long_length=5,
            atr_length=5,
            atr_sma_length=10,
            volume_ma_length=5,
            rsi_length=5,
            initial_capital=100_000,
            order_fraction=0.3,
        )
        self.strategy = EmaPatternAtrAdaptiveBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 200.0 if index % 2 else -120.0
            open_ = close - 50.0
            bar = _bar(
                self.bar_type,
                open_=open_,
                high=close + 300.0,
                low=close - 300.0,
                close=close,
                ts=index,
                volume=600.0 + index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 50:
                self.assertIsNotNone(result)

    def test_hammer_pattern(self) -> None:
        from strategies.ema_pattern_atr_adaptive_bracket_flip.strategy import _hammer

        self.assertTrue(_hammer(49810.0, 50200.0, 49800.0, 49950.0))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_pattern_atr_adaptive_bracket_flip import strategy as strategy_module
from strategies.ema_pattern_atr_adaptive_bracket_flip import EmaPatternAtrAdaptiveBracketFlip as _Strategy, EmaPatternAtrAdaptiveBracketFlipConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-pattern-atr-adaptive-bracket-flip"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["max_loss_per_trade_pct"]["constraints"]["minimum"] > 0
    assert definitions["daily_loss_limit_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close, ts=0):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=ts)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, atr=2.0, entry_price=0.0, stop=0.0, take_profit=0.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, max_loss_per_trade_pct=0.01,
                   daily_loss_limit_pct=0.03, atr_multiplier=1.5, trail_atr_mult=1.5,
                   breakeven_delay_bars=5, breakeven_atr_mult=1.5, partial_atr_mult=1.5),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _atr=_NS(value=atr), _atr_history=__import__("collections").deque(maxlen=50),
        _bar_index=10, _entry_bar=-1, _entry_price=entry_price, _stop_price=stop,
        _take_profit_price=take_profit, _trail_peak=entry_price, _trail_floor=entry_price,
        _trail_offset=100.0, _partial_done=True,
        _session_date=None, _daily_pnl=0.0, _daily_loss_halt=False, _starting_balance=100000.0,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade=True: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
        _roll_session=lambda bar: None,
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_open_long", "_open_short", "_rebuild_state",
                 "_manage_long", "_manage_short", "_clear_position_state", "_adaptive_multiplier",
                 "_dynamic_slippage"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_stop_hit_cancels_closes_reduce_only_and_latches_without_reentry():
    stub, calls, _ = _bar_stub(long=True, entry_price=100.0, stop=98.0, take_profit=110.0)
    _Strategy.on_bar(stub, _market_bar(100.5, 98.01, 99.0))
    assert calls == []
    stub._advance = lambda bar, trade=True: (False, True)
    _Strategy.on_bar(stub, _market_bar(100.5, 98.0, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.5, 198.5, 199.0))
    assert calls == [] and stub._entry_price == 200.0
    assert stub._stop_price == pytest.approx(198.0)
    _Strategy.on_bar(stub, _market_bar(200.5, 198.0, 199.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(short, _market_bar(100.5, 99.5, 100.0))
    assert short._stop_price == pytest.approx(101.0) and short_calls == []


def test_restart_without_atr_or_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, atr=None)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)
    assert stub._entry_price == 100.0 and stub._stop_price < 100.0


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), entry_price=100.0,
                                   stop=110.0, take_profit=80.0)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    closed = _NS(instrument_id=V3_INSTRUMENT, realized_pnl=_NS(as_double=lambda: -10.0))
    _Strategy.on_position_closed(stub, closed)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, closed)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, closed)
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._deferred_entry is None


def test_daily_loss_halt_latches_exit_and_blocks_entries():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False), entry_price=100.0, stop=90.0,
                               take_profit=120.0)
    stub._daily_pnl = -3001.0
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._daily_loss_halt is True
    flat, flat_calls, _ = _bar_stub(signals=(True, False))
    flat._daily_loss_halt = True
    _Strategy.on_bar(flat, _market_bar(100.1, 99.9, 100.0))
    assert not [c for c in flat_calls if c[0] == "enter"]


def test_partial_close_uses_actual_position_reduce_only():
    submitted = []
    position = _NS(quantity=_NS(as_double=lambda: 3.0))
    stub = _NS(
        id="S-1", cache=_NS(positions_open=lambda **kw: [position]),
        instrument=_NS(make_qty=lambda raw, round_down: _NS(as_double=lambda: raw)),
        order_factory=_NS(market=lambda **kw: kw), submit_order=submitted.append,
    )
    _Strategy._partial_close(stub, V3_INSTRUMENT, _Side.SELL)
    assert submitted[0]["reduce_only"] is True and submitted[0]["quantity"].as_double() == 1.5


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"max_loss_per_trade_pct": 0.00001},
    {"max_loss_per_trade_pct": 1.0},
    {"daily_loss_limit_pct": 1.0},
    {"ema_short_length": 20},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
