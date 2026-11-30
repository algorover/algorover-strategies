from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.intraday_buy_sell import IntradayBuySell
from strategies.intraday_buy_sell import IntradayBuySellConfig
from strategies.intraday_buy_sell import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
C = IntradayBuySell


class IntradayBuySellTest(unittest.TestCase):
    def test_discovery_resolves_exact_exports(self) -> None:
        descriptor = resolve_strategy(
            "intraday_buy_sell", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, IntradayBuySellConfig)
        self.assertIs(descriptor.strategy_cls, IntradayBuySell)
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))

    def test_config_preserves_source_defaults_and_bar_type(self) -> None:
        config = IntradayBuySellConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
        )
        strategy = IntradayBuySell(config)

        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_upper, 75.0)
        self.assertEqual(config.rsi_lower, 25.0)
        self.assertEqual(config.sma_period, 50)
        self.assertEqual(config.warmup_days, 9)
        self.assertEqual(strategy.sma.period, 50)

    def test_buy_requires_prior_cross_and_two_bullish_candles(self) -> None:
        values = self._signal_values()

        self.assertEqual(IntradayBuySell._entry_side(**values), OrderSide.BUY)
        values["earlier_close"] = 101.0
        self.assertIsNone(IntradayBuySell._entry_side(**values))

    def test_sell_requires_prior_low_cross_and_two_bearish_candles(self) -> None:
        values = self._signal_values(
            current_open=95.0,
            current_high=96.0,
            current_low=91.0,
            current_close=92.0,
            previous_open=99.0,
            previous_high=100.0,
            previous_low=94.0,
            previous_close=95.0,
            earlier_low=101.0,
            earlier_close=102.0,
        )

        self.assertEqual(IntradayBuySell._entry_side(**values), OrderSide.SELL)
        values["current_low"] = 94.0
        self.assertIsNone(IntradayBuySell._entry_side(**values))

    def test_equal_cross_values_do_not_trigger(self) -> None:
        values = self._signal_values(previous_close=100.0)

        self.assertIsNone(IntradayBuySell._entry_side(**values))

    @staticmethod
    def _signal_values(**overrides: float) -> dict[str, float]:
        """Return a complete numeric signal fixture with optional overrides."""

        values = {
            "current_open": 104.0,
            "current_high": 108.0,
            "current_low": 103.0,
            "current_close": 107.0,
            "previous_open": 99.0,
            "previous_high": 106.0,
            "previous_low": 98.0,
            "previous_close": 105.0,
            "earlier_low": 97.0,
            "earlier_close": 99.0,
            "current_sma": 100.0,
            "previous_sma": 100.0,
        }
        values.update(overrides)
        return values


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
        result = IntradayBuySell._qty(stub, 100.0)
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, side=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _process_bar=lambda bar, allow_entry: side,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(C, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side=OrderSide.BUY)
    C.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    C.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, side=OrderSide.SELL)
    C.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    C.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY)
    C.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == []


def test_long_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    C.on_bar(stub, _market_bar(101.0, 92.1, 95.0))
    assert calls == []
    stub._process_bar = lambda bar, allow_entry: OrderSide.SELL
    C.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    C.on_bar(stub, _market_bar(107.9, 99.0, 105.0))
    assert calls == []
    C.on_bar(stub, _market_bar(108.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=2000.0)
    C.on_bar(stub, _market_bar(2010.0, 1840.1, 1900.0))
    assert calls == []
    C.on_bar(stub, _market_bar(2010.0, 1840.0, 1900.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IntradayBuySellConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.03},
    {"order_fraction": 1.2, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        C(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = C(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 ETH at the median ETHUSDT daily close 1860.175 (2026-05-22..2026-08-20).
    assert strategy.config.initial_capital * strategy.config.order_fraction == pytest.approx(1860.175, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
