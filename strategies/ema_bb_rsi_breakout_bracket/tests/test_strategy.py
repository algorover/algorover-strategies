import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_bb_rsi_breakout_bracket import (
    EmaBbRsiBreakoutBracket,
    EmaBbRsiBreakoutBracketConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaBbRsiBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaBbRsiBreakoutBracket(config)
        self.assertEqual(getattr(strategy.config, "ema_slow_length"), 200)

    def test_advance_synthetic_bars(self):
        config = EmaBbRsiBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaBbRsiBreakoutBracket(config)
        for i in range(215):
            strategy._advance(_bar(50000.0 + i * 20.0, i + 1), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_bb_rsi_breakout_bracket import strategy as _module
from strategies.ema_bb_rsi_breakout_bracket.strategy import EmaBbRsiBreakoutBracket as _Strategy
from strategies.ema_bb_rsi_breakout_bracket.strategy import EmaBbRsiBreakoutBracketConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema-bb-rsi-breakout-bracket"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.001}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _InstrumentId.from_str(_v3_preset()["strategy"]["instrument_id"])


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: open_), ts_event=10**19)


_OVERRIDDEN = {"_enter", "_has_pending", "_advance", "on_bar", "on_position_closed", "_qty"}


def _stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False, **state):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR, config=_v3_config(),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: box["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args) or True,
    )
    for key, value in state.items():
        setattr(stub, key, value)
    for name, member in vars(_Strategy).items():
        if name.startswith("_") and not name.startswith("__") and callable(member) and name not in _OVERRIDDEN:
            setattr(stub, name, _MethodType(member, stub))
    return stub, calls, box


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, box = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    box["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    box["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def _flip(signal, **kwargs):
    kwargs = {"_stop_price": 0.0, "_take_profit_price": 0.0, **kwargs}
    stub, calls, box = _stub(**kwargs)
    stub._advance = lambda bar, trade: (signal == _OrderSide.BUY, signal == _OrderSide.SELL)
    return stub, calls, box


def test_long_stop_hit_cancels_closes_and_latches_without_entry():
    stub, calls, _ = _flip(_OrderSide.SELL, long=True, _stop_price=99.0, _take_profit_price=102.5)
    _Strategy.on_bar(stub, _market_bar(100.5, 98.9, 99.5))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    assert stub._stop_price == 0.0


def test_restart_position_without_brackets_rebuilds_them_from_avg_px_open():
    stub, calls, _ = _flip(None, long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(201.0, 199.0, 200.0))
    assert not calls
    assert stub._stop_price == _pytest.approx(198.0)
    assert stub._take_profit_price == _pytest.approx(205.0)
    _Strategy.on_bar(stub, _market_bar(200.0, 197.5, 198.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    short, short_calls, _ = _flip(None, short=True, avg_px_open=200.0)
    _Strategy.on_bar(short, _market_bar(202.5, 199.0, 202.0))
    assert short_calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_reversal_closes_first_and_opens_only_after_position_closed_with_brackets():
    stub, calls, box = _flip(_OrderSide.BUY, short=True, _stop_price=101.0, _take_profit_price=97.5)
    _Strategy.on_bar(stub, _market_bar(100.5, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.0)
    box["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None
    assert stub._stop_price == _pytest.approx(99.0) and stub._take_profit_price == _pytest.approx(102.5)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _flip(_OrderSide.SELL, long=True, _stop_price=99.0, _take_profit_price=102.5)
    _Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, box2 = _flip(_OrderSide.SELL, long=True, _stop_price=99.0, _take_profit_price=102.5)
    _Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    box2["positions"] = []
    box2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls2)


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, box = _flip(_OrderSide.BUY, pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    box["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
