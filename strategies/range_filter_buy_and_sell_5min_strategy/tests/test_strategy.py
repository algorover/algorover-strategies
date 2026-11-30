import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.range_filter_buy_and_sell_5min_strategy import strategy as strategy_module
from strategies.range_filter_buy_and_sell_5min_strategy.strategy import RangeFilterBuyAndSell5MinStrategy, RangeFilterBuyAndSell5MinStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.range_filter_buy_and_sell_5min_strategy import RangeFilterBuyAndSell5MinStrategy
from strategies.range_filter_buy_and_sell_5min_strategy import RangeFilterBuyAndSell5MinStrategyConfig
from strategies.range_filter_buy_and_sell_5min_strategy.strategy import PineEma
from strategies.range_filter_buy_and_sell_5min_strategy.strategy import SignalEngine
from strategies.range_filter_buy_and_sell_5min_strategy.strategy import risk_exit_triggered
from strategies.range_filter_buy_and_sell_5min_strategy.strategy import select_source


class IndicatorTest(unittest.TestCase):
    def test_pine_ema_waits_for_complete_seed_window(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(2.0))
        self.assertIsNone(ema.update(4.0))
        self.assertEqual(ema.update(6.0), 4.0)
        self.assertEqual(ema.update(8.0), 6.0)

    def test_source_selection_matches_pine_price_formulas(self) -> None:
        self.assertEqual(select_source("close", 10.0, 14.0, 8.0, 12.0, False), 12.0)
        self.assertEqual(select_source("ohlc4", 10.0, 14.0, 8.0, 12.0, False), 11.0)
        self.assertEqual(select_source("close", 10.0, 14.0, 8.0, 12.0, True), 11.0)


class SignalEngineTest(unittest.TestCase):
    def test_direction_flips_emit_alternating_short_and_long_signals(self) -> None:
        engine = SignalEngine(sampling_period=2, range_multiplier=0.1)
        directions = []
        for source in [20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 20.0, 25.0, 30.0, 15.0, 10.0]:
            decision = engine.update(source)
            if decision.direction is not None:
                directions.append(decision.direction)
        self.assertEqual(directions, ["SHORT", "LONG", "SHORT"])

    def test_stop_and_take_profit_formulas_cover_both_sides(self) -> None:
        self.assertTrue(risk_exit_triggered("LONG", 100.0, 102.0, 99.0, 10.0, 1.5))
        self.assertTrue(risk_exit_triggered("SHORT", 100.0, 101.0, 98.0, 10.0, 1.5))
        self.assertFalse(risk_exit_triggered("LONG", 100.0, 101.0, 99.0, 10.0, 1.5))


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = RangeFilterBuyAndSell5MinStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.source, "close")
        self.assertFalse(config.use_heikin_ashi)
        self.assertEqual(config.sampling_period, 50)
        self.assertEqual(config.range_multiplier, 3.0)
        self.assertFalse(config.use_stop_loss)
        self.assertEqual(config.stop_loss_pct, 100.0)
        self.assertEqual(config.take_profit_pct, 1.5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = RangeFilterBuyAndSell5MinStrategyConfig(
            **strategy,
        )
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source four-hour timeframe"):
            RangeFilterBuyAndSell5MinStrategy(
                RangeFilterBuyAndSell5MinStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                )
            )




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
        result = RangeFilterBuyAndSell5MinStrategy._qty(stub, 100.0)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return RangeFilterBuyAndSell5MinStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RangeFilterBuyAndSell5MinStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str(f"{INSTRUMENT}-4-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, loss_exit_pct=10.0, bar_type=BAR),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, *a, **k: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _exit_for_risk=lambda bar, is_long: False, entry_price=None,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RangeFilterBuyAndSell5MinStrategy, name), stub))
    return stub, calls, state


LOW_BREACH = 100.0 - 10.0  # entry 100: exact scaled boundary
HIGH_BREACH = 100.0 + 10.0


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    RangeFilterBuyAndSell5MinStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False))
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    RangeFilterBuyAndSell5MinStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False))
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    RangeFilterBuyAndSell5MinStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    # A fresh instance holding a restored position has no local stop state: the stop is
    # derived from the cached avg_px_open, so it holds inside the band and exits past it.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_source_optional_stop_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True)
    stub.config = SimpleNamespace(instrument_id=INSTRUMENT, loss_exit_pct=10.0, bar_type=BAR,
                                  use_stop_loss=True, stop_loss_pct=2.0, take_profit_pct=1.5)
    stub.entry_price = 100.0
    stub._exit_for_risk = MethodType(RangeFilterBuyAndSell5MinStrategy._exit_for_risk, stub)
    RangeFilterBuyAndSell5MinStrategy.on_bar(stub, _market_bar(100.5, 98.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.entry_price is None


def test_enter_records_reference_only_after_sizing_approval():
    submitted = []
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id=INSTRUMENT), entry_price=None,
                           _qty=lambda price: None, submit_order=submitted.append,
                           order_factory=SimpleNamespace(market=lambda **kw: kw))
    RangeFilterBuyAndSell5MinStrategy._enter(stub, OrderSide.BUY, 60.0)
    assert submitted == [] and stub.entry_price is None
    stub._qty = lambda price: 0.3
    RangeFilterBuyAndSell5MinStrategy._enter(stub, OrderSide.BUY, 60.0)
    assert submitted[0]["reduce_only"] is False and stub.entry_price == 60.0


def test_fixed_quantity_mapping_uses_recorded_median_price():
    cfg = _preset()["strategy"]
    assert "trade_size" not in cfg
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1.0 * 61.133)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.001},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'loss_exit_pct': 0.05},
    {'loss_exit_pct': 100.0},
    {'stop_loss_pct': 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RangeFilterBuyAndSell5MinStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
