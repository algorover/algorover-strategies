import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_moving_averages_keltner_channel import (
    DynamicMovingAveragesKeltnerChannel,
)
from strategies.dynamic_moving_averages_keltner_channel import (
    DynamicMovingAveragesKeltnerChannelConfig,
)
from strategies.dynamic_moving_averages_keltner_channel.strategy import _DynamicMovingAverage
from strategies.dynamic_moving_averages_keltner_channel.strategy import _entry_signal
from strategies.dynamic_moving_averages_keltner_channel.strategy import _should_exit


class DynamicMovingAveragesKeltnerChannelTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMovingAveragesKeltnerChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            ma_type="SMA",
            sma_length=20,
            ema_length=20,
            atr_length_st=7,
            factor_st=2,
        )
        strategy = DynamicMovingAveragesKeltnerChannel(config)

        self.assertEqual(strategy.config.ma_type, "SMA")
        self.assertEqual(strategy.config.sma_length, 20)
        self.assertEqual(strategy.config.ema_length, 20)
        self.assertEqual(strategy.config.atr_length_st, 7)
        self.assertEqual(strategy.config.factor_st, 2)

    def test_entry_signal_preserves_source_direction(self) -> None:
        self.assertEqual(_entry_signal(10.0, 8.0, 11.0, 9.0, 10.5, 10.0), 1)
        self.assertEqual(_entry_signal(10.0, 8.0, 9.0, 7.0, 7.5, 8.0), -1)
        self.assertEqual(_entry_signal(10.0, 8.0, 11.0, 9.0, 9.5, 9.0), 0)

    def test_exit_conditions_preserve_position_lifecycle(self) -> None:
        self.assertTrue(_should_exit(1, 9.0, 10.0))
        self.assertTrue(_should_exit(-1, 11.0, 10.0))
        self.assertFalse(_should_exit(1, 10.0, 10.0))
        self.assertFalse(_should_exit(-1, 10.0, 10.0))

    def test_selectable_moving_averages_follow_expected_updates(self) -> None:
        sma = _DynamicMovingAverage("SMA", 3)
        for close in (1.0, 2.0, 3.0):
            sma.update(close)
        self.assertTrue(sma.initialized)
        self.assertEqual(sma.value, 2.0)

        ema = _DynamicMovingAverage("EMA", 3)
        for close in (1.0, 2.0, 3.0):
            ema.update(close)
        self.assertTrue(ema.initialized)
        self.assertEqual(ema.value, 2.25)

    def test_invalid_moving_average_type_is_rejected(self) -> None:
        config = DynamicMovingAveragesKeltnerChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            ma_type="WMA",
        )
        with self.assertRaisesRegex(ValueError, "ma_type"):
            DynamicMovingAveragesKeltnerChannel(config)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = DynamicMovingAveragesKeltnerChannelConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ma_type=strategy_values["ma_type"],
            sma_length=strategy_values["sma_length"],
            ema_length=strategy_values["ema_length"],
            atr_length_st=strategy_values["atr_length_st"],
            factor_st=strategy_values["factor_st"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertIn(config.ma_type, {"SMA", "EMA"})
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_discovery_resolves_local_strategy(self) -> None:
        resolved = resolve_strategy(
            "dynamic_moving_averages_keltner_channel",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DynamicMovingAveragesKeltnerChannel)
        self.assertIs(resolved.config_cls, DynamicMovingAveragesKeltnerChannelConfig)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_moving_averages_keltner_channel as package

        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, StrategyConfig)
        ]
        strategy_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, Strategy)
        ]

        self.assertEqual(config_types, [DynamicMovingAveragesKeltnerChannelConfig])
        self.assertEqual(strategy_types, [DynamicMovingAveragesKeltnerChannel])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_moving_averages_keltner_channel import strategy as strategy_module  # noqa: E402

V3Strategy = DynamicMovingAveragesKeltnerChannel
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dynamic-moving-averages-keltner-channel"
V3_INSTRUMENT = "SOLUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicMovingAveragesKeltnerChannelConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3Strategy(_v3_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue["default_leverage"] == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 75.065 / 100000.0, abs=0.00001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["execution_profile"]["benchmark_directionality"] == "long_short"
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
          signal=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    ma = SimpleNamespace(initialized=True, value=100.0, update=lambda close: None)
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _moving_average=ma,
        _previous_high=100.0, _previous_low=99.0,
        _update_state=lambda bar: calls.append(("update",)),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_set_position"):
        setattr(stub, name, MethodType(getattr(V3Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_entry_goes_through_sizing_path():
    stub, calls, _ = _stub()
    # bullish structure: higher high/low and close above previous high and MA
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, avg_px_open=101.0)
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(short=True, avg_px_open=101.0)
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(short=True, avg_px_open=101.0)
    V3Strategy.on_bar(stub2, _market_bar(102.0, 99.5, 101.0))
    state2["positions"] = []
    state2["pending"] = True
    V3Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    V3Strategy.on_bar(stub, _market_bar(100.5, 95.01, 100.2))
    assert calls == []
    V3Strategy.on_bar(stub, _market_bar(100.5, 95.0, 100.2))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True), ("update",)]
    assert stub._exit_pending is True


def test_short_stop_boundary_suppresses_reversal():
    stub2, calls2, _ = _stub(short=True, avg_px_open=100.0)
    V3Strategy.on_bar(stub2, _market_bar(104.99, 99.5, 101.0))
    assert ("close", V3_INSTRUMENT, True) in calls2  # source reversal close only
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    V3Strategy.on_bar(stub, _market_bar(105.0, 99.5, 101.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True), ("update",)]
    assert stub._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    V3Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.2))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    V3Strategy.on_bar(stub, _market_bar(102.0, 99.5, 101.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
