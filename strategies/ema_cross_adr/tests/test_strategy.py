from __future__ import annotations

import ast
import json
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import pytest
from nautilus_trader.model.enums import OrderType
from strategies.ema_cross_adr import strategy as strategy_module

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cross_adr import EmaCrossAdr
from strategies.ema_cross_adr import EmaCrossAdrConfig
from strategies.ema_cross_adr.strategy import closes_at_1600
from strategies.ema_cross_adr.strategy import crossed_over
from strategies.ema_cross_adr.strategy import crossed_under
from strategies.ema_cross_adr.strategy import entry_direction
from strategies.ema_cross_adr.strategy import exit_levels


class SignalTests(unittest.TestCase):
    def test_cross_helpers_preserve_strict_direction(self) -> None:
        self.assertTrue(crossed_over(9.0, 10.0, 11.0, 10.0))
        self.assertTrue(crossed_under(11.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossed_over(9.0, 10.0, 10.0, 10.0))
        self.assertFalse(crossed_under(11.0, 10.0, 10.0, 10.0))

    def test_entry_requires_adr_strictly_above_threshold(self) -> None:
        common = {
            "previous_short_ema": 9.0,
            "previous_long_ema": 10.0,
            "short_ema": 11.0,
            "long_ema": 10.0,
            "minimum_adr": 10.0,
        }
        self.assertIsNone(entry_direction(adr=10.0, **common))
        self.assertEqual(entry_direction(adr=10.01, **common), OrderSide.BUY)

    def test_entry_preserves_short_signal(self) -> None:
        side = entry_direction(
            previous_short_ema=11.0,
            previous_long_ema=10.0,
            short_ema=9.0,
            long_ema=10.0,
            adr=12.0,
            minimum_adr=10.0,
        )
        self.assertEqual(side, OrderSide.SELL)

    def test_exit_levels_use_signal_close_and_average_extremes(self) -> None:
        self.assertEqual(
            exit_levels(
                side=OrderSide.BUY,
                close=100.0,
                average_low=95.0,
                average_high=106.0,
                risk_reward_ratio=2.0,
            ),
            (95.0, 110.0),
        )
        self.assertEqual(
            exit_levels(
                side=OrderSide.SELL,
                close=100.0,
                average_low=95.0,
                average_high=106.0,
                risk_reward_ratio=2.0,
            ),
            (106.0, 88.0),
        )

    def test_close_condition_is_hard_coded_to_1559_utc(self) -> None:
        self.assertTrue(closes_at_1600(1_754_063_940_000_000_000))
        self.assertFalse(closes_at_1600(1_754_064_000_000_000_000))


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_are_represented(self) -> None:
        config = EmaCrossAdrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.short_ema_length, 10)
        self.assertEqual(config.long_ema_length, 50)
        self.assertEqual(config.adr_length, 14)
        self.assertEqual(config.risk_reward_ratio, 2.0)
        self.assertEqual(config.lookback_candles, 10)
        self.assertEqual(config.minimum_adr, 10.0)
        self.assertEqual(config.daily_loss_limit, -2000.0)

    def test_package_exposes_exactly_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy(
            "ema_cross_adr",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaCrossAdr)
        self.assertIs(descriptor.config_cls, EmaCrossAdrConfig)

    def test_strategy_constructs_with_compiled_indicators(self) -> None:
        config = EmaCrossAdrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"
            ),
        )
        strategy = EmaCrossAdr(config)
        self.assertEqual(strategy.short_ema.period, 10)
        self.assertEqual(strategy.long_ema.period, 50)
        self.assertEqual(strategy.adr.period, 14)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = EmaCrossAdr._qty(stub, 100.0)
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
    return EmaCrossAdrConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCrossAdr(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01860175)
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


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
UP = [(99.0, 100.0, 20.0, 95.0, 105.0), (101.0, 100.0, 20.0, 95.0, 105.0)]
DOWN = [(101.0, 100.0, 20.0, 95.0, 105.0), (99.0, 100.0, 20.0, 95.0, 105.0)]
FLAT = [(101.0, 100.0, 20.0, 95.0, 105.0), (101.0, 100.0, 20.0, 95.0, 105.0)]


def _bar_stub(*, long=False, short=False, pending=False, states=FLAT, stop_live=True,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "states": list(states)}
    orders = [SimpleNamespace(order_type=OrderType.STOP_MARKET, is_closed=False)] if stop_live else [
        SimpleNamespace(order_type=OrderType.STOP_MARKET, is_closed=True),
        SimpleNamespace(order_type=OrderType.LIMIT, is_closed=False)]
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, minimum_adr=10.0, risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"],
                              orders=lambda **kw: orders),
        _exit_pending=False, _deferred_entry=None,
        _indicator_state=lambda: holder["states"].pop(0),
        _update_indicators=lambda bar: None,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price, sl, tp: calls.append(("enter", side, price, sl, tp)) or True,
    )
    for name in ("_has_protective_stop", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(EmaCrossAdr, name), stub))
    return stub, calls, holder


def _market_bar(close, ts=1_754_056_800_000_000_000):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close),
                           ts_event=ts)


def test_crossover_submits_bracket_with_signal_bar_levels():
    stub, calls, _ = _bar_stub(states=UP)
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 95.0, 110.0)]


def test_reversal_cancels_and_closes_first_then_opens_after_position_closed():
    stub, calls, holder = _bar_stub(short=True, states=UP)
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 95.0, 110.0)
    holder["positions"] = []
    EmaCrossAdr.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 95.0, 110.0)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, states=DOWN)
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    EmaCrossAdr.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, holder2 = _bar_stub(long=True, states=DOWN)
    EmaCrossAdr.on_bar(stub2, _market_bar(100.0))
    holder2["positions"] = []
    stub2._has_pending_orders = lambda: True
    EmaCrossAdr.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_restart_position_without_live_stop_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, stop_live=False, states=UP)
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_protected_position_ignores_same_side_signal():
    stub, calls, _ = _bar_stub(long=True, states=UP)
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, states=UP)
    stub._exit_pending = True
    EmaCrossAdr.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub2, calls2, _ = _bar_stub(states=UP)
    stub2._exit_pending = True
    EmaCrossAdr.on_bar(stub2, _market_bar(100.0))
    assert stub2._exit_pending is False and calls2[-1][0] == "enter"


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossAdr(_config(**overrides))

if __name__ == "__main__":
    unittest.main()
