import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import pytest
from strategies.ema_channel_macd_scalping import strategy as strategy_module
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_channel_macd_scalping import (
    EmaChannelMacdScalping,
    EmaChannelMacdScalpingConfig,
)
from strategies.ema_channel_macd_scalping.strategy import _signal_sequence


class EmaChannelMacdScalpingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = EmaChannelMacdScalpingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_period=5,
            ema_slow_period=21,
            macd_fast_period=18,
            macd_slow_period=34,
            macd_signal_period=12,
            stop_loss_distance=8.0,
            take_profit_distance=15.0,
            stop_loss_pct=15.0,
            warmup_days=3,
        )
        strategy = EmaChannelMacdScalping(config)
        self.assertEqual(strategy.config.macd_signal_period, 12)

    def test_signal_sequence_preserves_crossover_then_reentry_order(self):
        actions = _signal_sequence(
            close=99.0,
            ema_fast=101.0,
            ema_slow=100.0,
            previous_ema_fast=99.0,
            previous_ema_slow=100.0,
            macd_histogram=1.0,
        )
        self.assertEqual(actions, (OrderSide.BUY, OrderSide.SELL))

    def test_macd_filters_cross_but_not_close_based_reentry(self):
        actions = _signal_sequence(
            close=101.0,
            ema_fast=101.0,
            ema_slow=100.0,
            previous_ema_fast=99.0,
            previous_ema_slow=100.0,
            macd_histogram=-1.0,
        )
        self.assertEqual(actions, (OrderSide.BUY,))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EmaChannelMacdScalpingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_period, config.ema_slow_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "ema_channel_macd_scalping",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaChannelMacdScalping)
        self.assertIs(descriptor.config_cls, EmaChannelMacdScalpingConfig)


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
        result = EmaChannelMacdScalping._qty(stub, 100.0)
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
    return EmaChannelMacdScalpingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaChannelMacdScalping(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, actions=(), avg_px_open=100.0,
              open_positions=None, stop_price=0.0, take_profit=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=15.0,
                               stop_loss_distance=8.0, take_profit_distance=15.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop_price,
        _take_profit_price=take_profit,
        _advance=lambda bar, trade: actions,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open", "_set_brackets",
                 "_clear_brackets", "_take_profit_hit"):
        setattr(stub, name, MethodType(getattr(EmaChannelMacdScalping, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entry_sets_absolute_brackets_after_submission():
    stub, calls, _ = _bar_stub(actions=(OrderSide.BUY,))
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (92.0, 115.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, actions=(OrderSide.BUY,), stop_price=108.0,
                                   take_profit=85.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    EmaChannelMacdScalping.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert (stub._stop_price, stub._take_profit_price) == (92.0, 115.0)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, actions=(OrderSide.BUY,), stop_price=108.0,
                               take_profit=85.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    EmaChannelMacdScalping.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, actions=(OrderSide.BUY,), stop_price=108.0,
                                      take_profit=85.0)
    EmaChannelMacdScalping.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    EmaChannelMacdScalping.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_side_action_reanchors_brackets_without_order():
    stub, calls, _ = _bar_stub(long=True, actions=(OrderSide.BUY,), stop_price=92.0,
                               take_profit=115.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert calls == []
    assert (stub._stop_price, stub._take_profit_price) == (97.0, 120.0)


def test_bracket_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, actions=(OrderSide.SELL,), stop_price=92.0,
                               take_profit=115.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 92.0, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_percent_stop_from_actual_entry_bounds_reanchored_bracket():
    # Re-anchored bracket stop drifted below 15% from the fill; the added stop still fires.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, stop_price=80.0, take_profit=103.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(90.0, 85.0, 88.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_brackets_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(107.9, 99.0, 100.0))
    assert calls == []
    assert (stub._stop_price, stub._take_profit_price) == (108.0, 85.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(108.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EmaChannelMacdScalping.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop_price=92.0, take_profit=115.0)
    EmaChannelMacdScalping.on_bar(stub, _market_bar(115.0, 110.0, 114.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._take_profit_price == 0.0


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, actions=(OrderSide.BUY,))
    stub._exit_pending = True
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    EmaChannelMacdScalping.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"stop_loss_distance": 0.00001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaChannelMacdScalping(_config(**overrides))

if __name__ == "__main__":
    unittest.main()
