from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.momentum_indicator_long_short_strategy import (
    MomentumIndicatorLongShortStrategy,
)
from strategies.momentum_indicator_long_short_strategy import (
    MomentumIndicatorLongShortStrategyConfig,
)
from strategies.momentum_indicator_long_short_strategy.strategy import MomentumSignalEngine


class SignalEngineTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_engine(self) -> None:
        engine = MomentumSignalEngine(
            adx_smoothing=9,
            di_length=14,
            adx_entry=25.0,
            cci_length=20,
            stop_offset_ticks=100,
        )
        self.assertEqual(engine.adx_entry, 25.0)
        self.assertEqual(engine.stop_offset_ticks, 100)

    def test_bull_cross_uses_previous_low_for_source_stop_price(self) -> None:
        engine = MomentumSignalEngine(1, 1, 25.0, 2, 100)
        engine.update(100.0, 90.0, 95.0, tick_size=0.1)
        signal = engine.update(120.0, 100.0, 110.0, tick_size=0.1)
        self.assertTrue(signal.long_entry)
        self.assertAlmostEqual(signal.long_trigger or 0.0, 80.0)

    def test_bear_cross_uses_previous_high_for_source_stop_price(self) -> None:
        engine = MomentumSignalEngine(1, 1, 25.0, 2, 100)
        engine.update(100.0, 90.0, 95.0, tick_size=0.1)
        engine.update(120.0, 100.0, 110.0, tick_size=0.1)
        signal = engine.update(110.0, 70.0, 80.0, tick_size=0.1)
        self.assertTrue(signal.short_entry)
        self.assertAlmostEqual(signal.short_trigger or 0.0, 110.0)

    def test_bear_cross_exits_an_open_long(self) -> None:
        engine = MomentumSignalEngine(1, 1, 25.0, 2, 100)
        engine.update(100.0, 90.0, 95.0, tick_size=0.1)
        engine.update(120.0, 100.0, 110.0, tick_size=0.1)
        signal = engine.update(110.0, 70.0, 80.0, tick_size=0.1, is_long=True)
        self.assertTrue(signal.exit_position)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = MomentumIndicatorLongShortStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_smoothing, 9)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.adx_entry, 25.0)
        self.assertEqual(config.cci_length, 20)
        self.assertEqual(config.stop_offset_ticks, 100)
        self.assertEqual(config.order_fraction, 0.639246)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MomentumIndicatorLongShortStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(config.bar_type.spec.timedelta.total_seconds(), 4 * 60 * 60)
        self.assertGreater(config.warmup_days * 6, max(config.di_length, config.cci_length))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source four-hour timeframe"):
            MomentumIndicatorLongShortStrategy(
                MomentumIndicatorLongShortStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.momentum_indicator_long_short_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [MomentumIndicatorLongShortStrategyConfig])
        self.assertEqual(strategies, [MomentumIndicatorLongShortStrategy])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.momentum_indicator_long_short_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumIndicatorLongShortStrategy
SLUG = "momentum-indicator-long-short-strategy"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return strategy_module.MomentumIndicatorLongShortStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.9},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction == pytest.approx(1.0 * 63924.6 / (100000.0 * 1.0))
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




Signal = strategy_module.MomentumSignal


def _sig(long_entry=False, short_entry=False, exit_position=False):
    return Signal(long_entry=long_entry, short_entry=short_entry, exit_position=exit_position,
                  long_trigger=99.0 if long_entry else None, short_trigger=101.0 if short_entry else None)


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar, **kw: signal or _sig(),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda direction, trigger: calls.append(("enter", direction, trigger)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_entry_or_defer"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), volume=value(1.0), ts_event=0)


def test_flat_entry_places_stop_entry():
    stub, calls, _ = _bar_stub(signal=_sig(long_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 1, 99.0)]


def test_exit_and_opposite_entry_close_first_then_enter_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signal=_sig(short_entry=True, exit_position=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (-1, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", -1, 101.0)


def test_opposite_entry_without_exit_still_closes_first():
    stub, calls, _ = _bar_stub(short=True, signal=_sig(long_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._deferred_entry == (1, 99.0)


def test_deferred_entry_not_placed_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=_sig(short_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=_sig(short_entry=True))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_boundary_cancels_resting_orders_and_closes():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(104.99, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(201.0, 190.01, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=_sig(long_entry=True))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 99.0)


def test_same_side_entry_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=_sig(long_entry=True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _entry_stub(previous=None, quantity=1.0):
    calls = []
    stub = SimpleNamespace(
        instrument=SimpleNamespace(make_price=lambda v: v),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        _long_entry_order=previous, _short_entry_order=None,
        _qty=lambda price: quantity,
        order_factory=SimpleNamespace(stop_market=lambda **kw: SimpleNamespace(**kw)),
        submit_order=lambda order: calls.append(("submit", order.order_side, order.trigger_price, order.quantity)),
        modify_order=lambda order, trigger_price: calls.append(("modify", trigger_price)),
        log=SimpleNamespace(warning=lambda msg: None),
    )
    return stub, calls


def test_entry_is_sized_and_rejected_size_places_nothing():
    stub, calls = _entry_stub()
    CLS._submit_entry(stub, 1, 99.0)
    assert calls == [("submit", OrderSide.BUY, 99.0, 1.0)]
    stub, calls = _entry_stub(quantity=None)
    CLS._submit_entry(stub, 1, 99.0)
    assert calls == []


def test_resting_same_side_entry_is_retriggered_not_duplicated():
    resting = SimpleNamespace(is_closed=False, is_open=True)
    stub, calls = _entry_stub(previous=resting)
    CLS._submit_entry(stub, 1, 98.0)
    assert calls == [("modify", 98.0)]


if __name__ == "__main__":
    unittest.main()
