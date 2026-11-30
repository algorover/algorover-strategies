import ast
import contextlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

import strategies.sma_5_13_atr_bracket_flip.strategy as strategy_module
from strategies.sma_5_13_atr_bracket_flip.strategy import Sma513AtrBracketFlip, Sma513AtrBracketFlipConfig

PACKAGE = Path(__file__).resolve().parents[1]

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma_5_13_atr_bracket_flip import Sma513AtrBracketFlip, Sma513AtrBracketFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Sma513AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Sma513AtrBracketFlip(config)
        self.assertEqual(strategy.config.long_ma_length, 13)

    def test_advance_synthetic_bars(self):
        config = Sma513AtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            long_ma_length=4,
            short_ma_length=2,
            atr_length=3,
            warmup_days=10,
        )
        strategy = Sma513AtrBracketFlip(config)
        bar_type = config.bar_type
        for i in range(25):
            price = 100.0 + i * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 2:.2f}"),
                close=Price.from_str(f"{price + 0.2:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)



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
        result = Sma513AtrBracketFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return Sma513AtrBracketFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Sma513AtrBracketFlip(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _pct_bars(p):
    def bars(avg):
        lo = avg * (100.0 - p) / 100.0
        hi = avg * (100.0 + p) / 100.0
        return {
            "normal": _market_bar(avg * 1.01, avg * 0.99, avg * 1.005),
            "long_ok": _market_bar(avg * 1.01, lo + 0.01, avg),
            "long_hit": _market_bar(avg * 1.01, lo, avg),
            "short_ok": _market_bar(hi - 0.01, avg * 0.99, avg),
            "short_hit": _market_bar(hi, avg * 0.99, avg),
        }
    return bars


# --- V3 exit, latch and flip behaviour --------------------------------------------------------

INSTRUMENT = InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_num(high), low=_num(low), close=_num(close),
                           open=_num(close if open_ is None else open_), volume=_num(100.0), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, signal="none"):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=SimpleNamespace(price_increment=_num(TICK)),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"], _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
        _qty=lambda price: 1.0,
        submit_order=lambda order: calls.append(("enter", order["order_side"], None)),
    )
    for name in BIND:
        setattr(stub, name, MethodType(getattr(Sma513AtrBracketFlip, name), stub))
    _prepare(stub, signal)
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_loss_exit_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    with _signal_ctx("none"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["long_ok"])
    assert ("cancel", INSTRUMENT) not in calls and stub._exit_pending is False
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG, signal="short")
    with _signal_ctx("short"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_rebuilds_loss_exit_from_cache_position():
    # After a restart only the cache position exists; the exit is derived from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=2 * AVG)
    with _signal_ctx("none"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(2 * AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    with _signal_ctx("none"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    stub, calls, state = _bar_stub(signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is False
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]


def test_flat_long_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal="long")
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]
    assert not [c for c in calls if c[0] == "close"]


def test_short_loss_exit_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=AVG)
    with _signal_ctx("none"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["short_ok"])
    assert calls == []
    with _signal_ctx("none"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["short_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal="long")
    bar = BARS(AVG)["normal"]
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, bar)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, bar.close.as_double())
    state["positions"] = []
    Sma513AtrBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, bar.close.as_double())
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal="long")
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    Sma513AtrBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _bar_stub(short=True, signal="long")
    with _signal_ctx("long"):
        Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    state["positions"] = []
    state["pending"] = True
    Sma513AtrBracketFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)

TICK = 0.01
AVG = 100.0
OFFSET = 3.0  # ATR 2.0 x atr_multiplier 1.5
BIND = ["_bracket_hit", "_latch_exit", "_is_flat", "_flip_or_enter"]
_SIGNALS = {"none": (False, False), "long": (True, False), "short": (False, True)}


def BARS(avg):
    return {
        "normal": _market_bar(avg + 1.0, avg - 1.0, avg + 0.5),
        "long_ok": _market_bar(avg + 1.0, avg - OFFSET + 0.01, avg),
        "long_hit": _market_bar(avg + 1.0, avg - OFFSET, avg),
        "short_ok": _market_bar(avg + OFFSET - 0.01, avg - 1.0, avg),
        "short_hit": _market_bar(avg + OFFSET, avg - 1.0, avg),
    }


def _prepare(stub, signal):
    stub._advance = lambda bar, trade: _SIGNALS[signal]
    stub._atr = SimpleNamespace(initialized=True, value=2.0)
    stub._bracket_offset = OFFSET
    stub._next_offset = None


def _signal_ctx(kind):
    return contextlib.nullcontext()


def test_restart_without_recorded_atr_distance_closes_via_latch():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    stub._bracket_offset = None
    Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub._exit_pending is True


def test_atr_take_profit_uses_risk_reward_from_actual_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    Sma513AtrBracketFlip.on_bar(stub, _market_bar(AVG + 3 * OFFSET - 0.01, AVG - 1.0, AVG))
    assert calls == []
    Sma513AtrBracketFlip.on_bar(stub, _market_bar(AVG + 3 * OFFSET, AVG - 1.0, AVG))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_signal_captures_atr_distance_for_next_entry():
    stub, calls, _ = _bar_stub(signal="short")
    Sma513AtrBracketFlip.on_bar(stub, BARS(AVG)["normal"])
    assert stub._next_offset == pytest.approx(OFFSET)
    assert [c[1] for c in _entries(calls)] == [OrderSide.SELL]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"atr_multiplier": 0.05},
    {"risk_reward_ratio": 0.05},
    {"long_ma_length": 5, "short_ma_length": 13},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Sma513AtrBracketFlip(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
