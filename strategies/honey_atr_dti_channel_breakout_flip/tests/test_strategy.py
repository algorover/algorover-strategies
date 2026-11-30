import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.honey_atr_dti_channel_breakout_flip import (
    HoneyAtrDtiChannelBreakoutFlip,
    HoneyAtrDtiChannelBreakoutFlipConfig,
)


class HoneyAtrDtiChannelBreakoutFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = HoneyAtrDtiChannelBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = HoneyAtrDtiChannelBreakoutFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.atr_lookback, 13)
        self.assertEqual(self.config.stop_loss_ticks, 100)
        self.assertEqual(self.config.take_profit_ticks, 0)
        self.assertEqual(
            self.strategy.daily_bar_type,
            BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertIsNone(self.strategy.daily_composite_bar_type)

    def test_signal_bar_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(60):
            close = 100.0 + i * 0.1
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 1:.2f}"),
                low=Price.from_str(f"{close - 1:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 3_600_000_000_000,
                ts_init=ts + i * 3_600_000_000_000,
            )
            self.strategy._on_signal_bar(bar, trade=False)
        self.assertTrue(self.strategy._short_atr.initialized)
        self.assertTrue(self.strategy._long_atr.initialized)

    def test_daily_bar_updates_bands(self) -> None:
        daily_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        ts = 1_700_000_000_000_000_000
        for i in range(20):
            close = 100.0 + i
            bar = Bar(
                bar_type=daily_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 2:.2f}"),
                low=Price.from_str(f"{close - 2:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 86_400_000_000_000,
                ts_init=ts + i * 86_400_000_000_000,
            )
            self.strategy._on_daily_bar(bar)
        self.assertTrue(self.strategy._bands_ready)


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

from strategies.honey_atr_dti_channel_breakout_flip import strategy as strategy_module

STRATEGY_CLS = strategy_module.HoneyAtrDtiChannelBreakoutFlip
CONFIG_CLS = strategy_module.HoneyAtrDtiChannelBreakoutFlipConfig
SIZING = "_qty"
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_ticks",)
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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, entry=0.0, avg_px_open=100.0,
              open_positions=None, gate=False, rising=False, falling=False, enter_ok=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    atr = lambda value: SimpleNamespace(handle_bar=lambda bar: None, initialized=True, value=value)

    def enter(side, price):
        calls.append(("enter", side, price))
        return enter_ok

    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=0.01),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT,
                                  "take_profit_ticks": 0}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=entry,
        _short_atr=atr(2.0 if gate else 0.5), _long_atr=atr(1.0),
        _dti=SimpleNamespace(update=lambda **kw: None, ready=True,
                             signal_rising=lambda: rising, signal_falling=lambda: falling),
        _bands_ready=True, _upper=110.0, _lower=90.0, _middle=100.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=enter,
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _signal(stub, high, low, close, open_=None):
    STRATEGY_CLS._on_signal_bar(stub, _market_bar(high, low, close, open_), trade=True)


def test_flat_lower_band_bounce_enters_and_records_entry_only_when_submitted():
    stub, calls, _ = _bar_stub(gate=True, rising=True)
    _signal(stub, 95.0, 89.0, 91.0)
    assert _orders(calls) == [("enter", OrderSide.BUY, 91.0)]
    assert stub._entry_price == 91.0
    stub, calls, _ = _bar_stub(gate=True, rising=True, enter_ok=False)
    _signal(stub, 95.0, 89.0, 91.0)
    assert stub._entry_price == 0.0


def test_no_entry_while_positioned():
    stub, calls, _ = _bar_stub(long=True, entry=95.0, gate=True, falling=True)
    _signal(stub, 99.0, 94.5, 95.0, open_=111.0)
    assert not [c for c in calls if c[0] == "enter"]


def test_tick_stop_checked_outside_entry_gate_and_latches():
    stub, calls, _ = _bar_stub(long=True, entry=100.0, gate=False)
    _signal(stub, 100.5, 99.01, 99.5)
    assert _orders(calls) == []
    _signal(stub, 100.5, 99.0, 99.5)
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._entry_price == 0.0


def test_short_tick_stop_boundary():
    stub, calls, _ = _bar_stub(short=True, entry=100.0)
    _signal(stub, 100.99, 99.5, 100.5)
    assert _orders(calls) == []
    _signal(stub, 101.0, 99.5, 100.5)
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, entry=0.0, avg_px_open=200.0)
    _signal(stub, 200.5, 199.01, 199.5)
    assert _orders(calls) == [] and stub._entry_price == 200.0
    _signal(stub, 200.5, 199.0, 199.5)
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    _signal(stub, 100.5, 99.5, 100.0)
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_middle_band_exit_reduce_only():
    stub, calls, _ = _bar_stub(long=True, entry=95.0, gate=True)
    _signal(stub, 100.5, 94.5, 99.0)
    assert _orders(calls) == [("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, gate=True, rising=True)
    stub._exit_pending = True
    _signal(stub, 95.0, 89.0, 91.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _signal(stub, 95.0, 89.0, 91.0)
    assert stub._exit_pending is False and ("enter", OrderSide.BUY, 91.0) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_ticks": 2_000_000},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))
