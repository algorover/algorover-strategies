import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_hl_bb_rsi_extreme_bracket import (
    EmaHlBbRsiExtremeBracket,
    EmaHlBbRsiExtremeBracketConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaHlBbRsiExtremeBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaHlBbRsiExtremeBracket(config)
        self.assertEqual(strategy.config.ema_length, 200)

    def test_advance_warms_indicators(self):
        config = EmaHlBbRsiExtremeBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=5,
            rsi_length=3,
            ema_length=5,
        )
        strategy = EmaHlBbRsiExtremeBracket(config)
        result = None
        for i in range(30):
            base = 100.0 + i
            result = strategy._advance(_bar(base + 2, base - 2, base, i + 1), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("long_entry", result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_hl_bb_rsi_extreme_bracket import strategy as strategy_module
from strategies.ema_hl_bb_rsi_extreme_bracket.strategy import EmaHlBbRsiExtremeBracket, EmaHlBbRsiExtremeBracketConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "TEST-PERP.BINANCE"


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
        result = EmaHlBbRsiExtremeBracket._qty(stub, 100.0)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return EmaHlBbRsiExtremeBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaHlBbRsiExtremeBracket(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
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
    bar_type = _BarType.from_str(_preset()["strategy"]["bar_type"])
    return SimpleNamespace(bar_type=bar_type, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_))


CLS = EmaHlBbRsiExtremeBracket


def _bar_stub(*, long=False, short=False, pending=False, signals=None,
              avg_px_open=100.0, open_positions=None, sl=0.0, tp=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        instrument=SimpleNamespace(price_increment=0.01),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_ticks=50, take_profit_ticks=100),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _sl_price=sl, _tp_price=tp,
        _advance=lambda bar, trade: signals or {"long_entry": False, "short_entry": False},
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        submit_order=lambda order: calls.append(("submit", order.side)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side)),
    )
    for name in ("_stop_hit", "_take_profit_hit", "_latch_exit", "_is_flat", "_flip", "_enter",
                 "_set_brackets", "_rebuild_brackets", "_clear_brackets", "_tick_size"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


LONG = {"long_entry": True, "short_entry": False}
SHORT = {"long_entry": False, "short_entry": True}


def test_flat_entry_sizes_and_fixes_tick_brackets_from_signal_bar():
    stub, calls, _ = _bar_stub(signals=LONG)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY)]
    assert stub._sl_price == pytest.approx(97.5) and stub._tp_price == pytest.approx(103.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG, sl=110.0, tp=80.0)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 102.0, 98.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("submit", OrderSide.BUY)
    assert stub._sl_price == pytest.approx(97.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT, sl=90.0, tp=120.0)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] in ("size", "submit")]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT, sl=90.0, tp=120.0)
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] in ("size", "submit")]


def test_recorded_stop_latches_reduce_only_close_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT, sl=97.5, tp=103.0)
    CLS.on_bar(stub, _market_bar(101.0, 97.5, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, sl=103.0, tp=97.0)
    CLS.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._tp_price == 0.0


def test_restart_without_recorded_brackets_rebuilds_from_average_entry():
    strategy = CLS(_config())
    assert strategy._sl_price == 0.0 and strategy._tp_price == 0.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(100.49, 99.5, 100.0))
    assert calls == []
    assert stub._sl_price == pytest.approx(100.5) and stub._tp_price == pytest.approx(99.0)
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
