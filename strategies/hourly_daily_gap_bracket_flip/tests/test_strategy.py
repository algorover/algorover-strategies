import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hourly_daily_gap_bracket_flip import HourlyDailyGapBracketFlip, HourlyDailyGapBracketFlipConfig


def _bar(bar_type: BarType, close: float, index: int, *, open_px: float | None = None) -> Bar:
    ts = index * 3_600_000_000_000
    op = open_px if open_px is not None else close
    lo = min(op, close) - 100.0
    hi = max(op, close) + 100.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{op:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HourlyDailyGapBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HourlyDailyGapBracketFlip(config)
        self.assertEqual(strategy.config.body_stop_factor, 1.382)

    def test_advance_synthetic_bars(self) -> None:
        hourly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        daily = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = HourlyDailyGapBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=hourly,
        )
        strategy = HourlyDailyGapBracketFlip(config)
        price = 50000.0
        for index in range(30):
            price += 80.0
            strategy._advance_daily(_bar(daily, price, index))
            strategy._advance(_bar(hourly, price, index), trade=False)

    def test_daily_gap_is_chart_bar_shift_not_all_day(self) -> None:
        hourly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        daily = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = HourlyDailyGapBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=hourly,
        )
        strategy = HourlyDailyGapBracketFlip(config)
        strategy._advance_daily(_bar(daily, 100.0, 0, open_px=110.0))
        strategy._advance(_bar(hourly, 100.0, 0), trade=False)
        strategy._advance_daily(_bar(daily, 120.0, 1, open_px=105.0))
        rollover = strategy._advance(_bar(hourly, 121.0, 1), trade=True)
        later = strategy._advance(_bar(hourly, 122.0, 2), trade=True)
        self.assertIsNotNone(rollover)
        self.assertIsNotNone(later)
        self.assertTrue(rollover[0])
        self.assertFalse(later[0])


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hourly_daily_gap_bracket_flip import strategy as strategy_module

STRATEGY_CLS = strategy_module.HourlyDailyGapBracketFlip
CONFIG_CLS = strategy_module.HourlyDailyGapBracketFlipConfig
SIZING = "_qty"
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_pct",)
PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "INSTR-PERP.BINANCE"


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, bar_type=None, ts=0):
    return SimpleNamespace(bar_type=bar_type or BAR, high=_price(high), low=_price(low),
                           close=_price(close), open=_price(close if open_ is None else open_),
                           ts_event=ts, ts_init=ts)


def _orders(calls):
    return [c for c in calls if c[0] in ("cancel", "close", "enter", "submit")]


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, stop=0.0, tp=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, daily_bar_type=None, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=tp,
        _advance_hourly=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_flip"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def test_buy_while_short_closes_first_and_opens_after_flat():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flat_downtrend_enters_short_directly():
    stub, calls, _ = _bar_stub(signals=(False, True))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_source_long_bracket_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, stop=97.0, tp=106.0, signals=(True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 97.0, 99.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_short_stop_boundary_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(107.99, 99.0, 105.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_long_hard_stop_when_bracket_reanchors_below():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, stop=80.0, tp=130.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(95.0, 92.01, 93.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(95.0, 92.0, 93.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(215.9, 199.0, 210.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(216.0, 199.0, 210.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=(False, True))
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and ("enter", OrderSide.SELL, 100.0) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))
