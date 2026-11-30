import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

import strategies.fixed_time_breakback as strategy_package
from strategies.fixed_time_breakback import FixedTimeBreakback
from strategies.fixed_time_breakback import FixedTimeBreakbackConfig
from strategies.fixed_time_breakback import strategy as strategy_module
from strategies.fixed_time_breakback.strategy import _signal_for_previous_bar
from strategies.fixed_time_breakback.strategy import _take_profit_hit


class FixedTimeBreakbackTests(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self):
        self.assertEqual(
            strategy_package.__all__,
            ["FixedTimeBreakback", "FixedTimeBreakbackConfig"],
        )

    def test_fmz_defaults_construct_explicitly(self):
        config = FixedTimeBreakbackConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            desired_hour=8,
            desired_minute=35,
            long_profit_target_ticks=1000.0,
            short_profit_target_ticks=500.0,
            initial_capital=100000.0,
            order_fraction=0.00075,
        )
        strategy = FixedTimeBreakback(config)
        self.assertEqual(strategy.config.desired_hour, 8)
        self.assertEqual(strategy.config.desired_minute, 35)
        self.assertEqual(strategy.config.long_profit_target_ticks, 1000.0)
        self.assertEqual(strategy.config.short_profit_target_ticks, 500.0)

    def test_source_uses_counter_candle_signals(self):
        self.assertEqual(_signal_for_previous_bar(100.0, 99.0), OrderSide.BUY)
        self.assertEqual(_signal_for_previous_bar(100.0, 101.0), OrderSide.SELL)
        self.assertIsNone(_signal_for_previous_bar(100.0, 100.0))

    def test_profit_targets_are_tick_distances(self):
        self.assertTrue(_take_profit_hit(OrderSide.BUY, 100.0, 110.0, 99.0, 0.01, 1000.0))
        self.assertFalse(_take_profit_hit(OrderSide.BUY, 100.0, 109.99, 99.0, 0.01, 1000.0))
        self.assertTrue(_take_profit_hit(OrderSide.SELL, 100.0, 101.0, 95.0, 0.01, 500.0))
        self.assertFalse(_take_profit_hit(OrderSide.SELL, 100.0, 101.0, 95.01, 0.01, 500.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = FixedTimeBreakbackConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            desired_hour=strategy_data["desired_hour"],
            desired_minute=strategy_data["desired_minute"],
            long_profit_target_ticks=strategy_data["long_profit_target_ticks"],
            short_profit_target_ticks=strategy_data["short_profit_target_ticks"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertFalse(payload["backtest"]["download"])

        marketplace_path = Path(__file__).parents[1] / "marketplace.json"
        marketplace = json.loads(marketplace_path.read_text(encoding="utf-8"))
        self.assertEqual(marketplace["slug"], "fixed-time-breakback")



# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = FixedTimeBreakback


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
        result = CLS._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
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


class _Px:
    def __init__(self, value):
        self.value = value

    def as_double(self):
        return self.value


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, open=_Px(close if open_ is None else open_),
                           high=_Px(high), low=_Px(low), close=_Px(close))


def _bar_stub(*, long=False, short=False, pending=False, previous=(100.0, 99.0),
              avg_px_open=100.0, open_positions=None):
    """previous is the prior bar (open, close); default is a down candle -> BUY."""
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=_Px(0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               long_profit_target_ticks=1000.0, short_profit_target_ticks=500.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _previous_open=previous[0], _previous_close=previous[1],
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open_position", "_remember_bar"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_entry_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    state["positions"] = []
    stub._has_pending = lambda: True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_profit_target_close_defers_same_side_reentry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 109.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 109.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_flat_entry_uses_sizing_path():
    stub, calls, _ = _bar_stub(previous=(100.0, 101.0))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_stop_loss_cancels_and_closes_reduce_only_without_reentry():
    stub, calls, _ = _bar_stub(long=True, previous=(100.0, 101.0), avg_px_open=100.0)
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub2, _market_bar(99.0, 95.01, 96.0))
    assert calls2 == []
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, previous=(100.0, 101.0), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.99, 99.5, 104.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(105.0, 99.5, 104.0, open_=104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # Fresh instance: no latch state; the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, open_=101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FixedTimeBreakbackConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"desired_hour": 24},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
