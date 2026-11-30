import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.ema_crossover_quantitative_trading_strategy import EmaCrossoverQuantitativeTradingStrategy
from strategies.ema_crossover_quantitative_trading_strategy import EmaCrossoverQuantitativeTradingStrategyConfig
from strategies.ema_crossover_quantitative_trading_strategy.strategy import _ema_cross_signal
from strategies.ema_crossover_quantitative_trading_strategy.strategy import _price_exit_triggered
from strategies.ema_crossover_quantitative_trading_strategy.strategy import _utc_hour


class EmaCrossoverQuantitativeTradingStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaCrossoverQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_period=11,
            long_period=21,
            stop_loss_pct=1.0,
            target_pct=3.0,
            long_only=True,
            intraday=True,
        )
        strategy = EmaCrossoverQuantitativeTradingStrategy(config)

        self.assertEqual(strategy.config.short_period, 11)
        self.assertEqual(strategy.config.long_period, 21)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)
        self.assertEqual(strategy.config.target_pct, 3.0)
        self.assertTrue(strategy.config.long_only)
        self.assertTrue(strategy.config.intraday)

    def test_cross_signal_preserves_source_direction(self) -> None:
        self.assertEqual(_ema_cross_signal(9.0, 10.0, 11.0, 10.0), 1)
        self.assertEqual(_ema_cross_signal(11.0, 10.0, 9.0, 10.0), -1)
        self.assertEqual(_ema_cross_signal(9.0, 10.0, 9.5, 10.0), 0)

    def test_exit_levels_use_strict_source_comparisons(self) -> None:
        self.assertFalse(_price_exit_triggered(True, 99.0, 103.0, 99.0, 103.0))
        self.assertTrue(_price_exit_triggered(True, 98.99, 103.0, 99.0, 103.0))
        self.assertTrue(_price_exit_triggered(True, 99.0, 103.01, 99.0, 103.0))
        self.assertFalse(_price_exit_triggered(False, 97.0, 101.0, 101.0, 97.0))
        self.assertTrue(_price_exit_triggered(False, 97.0, 101.01, 101.0, 97.0))
        self.assertTrue(_price_exit_triggered(False, 96.99, 101.0, 101.0, 97.0))

    def test_intraday_hour_is_derived_from_utc_bar_timestamp(self) -> None:
        hour_ns = 3_600_000_000_000
        self.assertEqual(_utc_hour(15 * hour_ns), 15)
        self.assertEqual(_utc_hour(27 * hour_ns), 3)

    def test_invalid_period_order_is_rejected(self) -> None:
        config = EmaCrossoverQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_period=21,
            long_period=21,
        )
        with self.assertRaisesRegex(ValueError, "short_period"):
            EmaCrossoverQuantitativeTradingStrategy(config)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = EmaCrossoverQuantitativeTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            short_period=values["short_period"],
            long_period=values["long_period"],
            stop_loss_pct=values["stop_loss_pct"],
            target_pct=values["target_pct"],
            long_only=values["long_only"],
            intraday=values["intraday"],
            warmup_days=values["warmup_days"],
            order_fraction=values["order_fraction"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
        )

        self.assertLess(config.short_period, config.long_period)
        self.assertGreater(config.stop_loss_pct, 0)
        self.assertGreater(config.target_pct, 0)
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.ema_crossover_quantitative_trading_strategy as package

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

        self.assertEqual(
            config_types,
            [EmaCrossoverQuantitativeTradingStrategyConfig],
        )
        self.assertEqual(
            strategy_types,
            [EmaCrossoverQuantitativeTradingStrategy],
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_quantitative_trading_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverQuantitativeTradingStrategy
V3_CONFIG = strategy_module.EmaCrossoverQuantitativeTradingStrategyConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-quantitative-trading-strategy"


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


HOUR_NS = 3_600_000_000_000
BAR_TYPE = SimpleNamespace(name="signal-bar")


def _bar_stub(*, long=False, short=False, pending=False, cross=0, avg_px_open=100.0,
              open_positions=None, running=False, stop=None, target=None, long_only=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=1.0,
                               target_pct=3.0, long_only=long_only, intraday=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _running_position=running, _stop_loss_level=stop,
        _target_level=target, _previous_short=1.0, _previous_long=1.0,
        _update_indicators=lambda bar: (1.0, 1.0, True),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_position=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_rebuild_levels", "_set_levels", "_latch_exit", "_should_exit",
                 "_close_position"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, hour=3):
    return SimpleNamespace(bar_type=BAR_TYPE, ts_event=hour * HOUR_NS,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar, cross=0):
    with patch.object(strategy_module, "_ema_cross_signal", return_value=cross):
        V3_CLASS.on_bar(stub, bar)


def test_stop_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, running=True, stop=99.0, target=103.0)
    _run(stub, _market_bar(100.5, 98.9, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._running_position is False


def test_restart_position_without_state_rebuilds_levels_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, cross=1)
    _run(stub, _market_bar(201.0, 199.0, 200.5), cross=1)
    assert stub._running_position is True
    assert (stub._stop_loss_level, stub._target_level) == pytest.approx((198.0, 206.0))
    assert not [c for c in calls if c[0] == "enter"]  # no second entry on top of the position
    _run(stub, _market_bar(201.0, 197.9, 198.5))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _run(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_blocks_entries_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _run(stub, _market_bar(101.0, 99.0, 100.0), cross=1)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _run(stub, _market_bar(101.0, 99.0, 100.0), cross=1)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_no_entry_while_position_running():
    stub, calls, _ = _bar_stub(long=True, running=True, stop=90.0, target=130.0)
    _run(stub, _market_bar(101.0, 99.0, 100.0), cross=1)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"stop_loss_pct": 0.05},
    {"short_period": 21},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
