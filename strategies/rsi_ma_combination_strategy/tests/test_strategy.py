import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ma_combination_strategy import RsiMaCombinationStrategy
from strategies.rsi_ma_combination_strategy import RsiMaCombinationStrategyConfig
from strategies.rsi_ma_combination_strategy.strategy import _MovingAverage
from strategies.rsi_ma_combination_strategy.strategy import _WilderRsi
from strategies.rsi_ma_combination_strategy.strategy import _weighted_average
from strategies.rsi_ma_combination_strategy.strategy import source_signals


class RsiMaCombinationStrategyTest(unittest.TestCase):
    def test_package_exports_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.rsi_ma_combination_strategy", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["RsiMaCombinationStrategy", "RsiMaCombinationStrategyConfig"],
        )
        self.assertTrue(issubclass(RsiMaCombinationStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiMaCombinationStrategy, Strategy))
        descriptor = resolve_strategy(
            "rsi_ma_combination_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiMaCombinationStrategy)
        self.assertIs(descriptor.config_cls, RsiMaCombinationStrategyConfig)

    def test_explicit_fmz_defaults_construct(self) -> None:
        config = RsiMaCombinationStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            ma_type="EMA",
            ma_short_length=12,
            ma_long_length=26,
            show_short_ma=True,
            show_long_ma=True,
            warmup_days=40,
        )
        self.assertIsInstance(RsiMaCombinationStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiMaCombinationStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, max(config.rsi_length + 1, config.ma_long_length))

    def test_source_signals_preserve_strict_buy_and_crossover_exit(self) -> None:
        values = {
            "close_price": 110.0,
            "previous_close": 101.0,
            "rsi_value": 71.0,
            "short_ma": 105.0,
            "previous_short_ma": 99.0,
            "long_ma": 100.0,
            "previous_long_ma": 100.0,
            "rsi_overbought": 70.0,
            "show_short_ma": True,
            "show_long_ma": True,
        }
        self.assertEqual(source_signals(**values), (True, False))
        self.assertEqual(source_signals(**{**values, "rsi_value": 70.0}), (False, False))
        crossover = {
            **values,
            "close_price": 95.0,
            "rsi_value": 20.0,
            "short_ma": 98.0,
            "previous_short_ma": 101.0,
            "long_ma": 101.0,
        }
        self.assertEqual(source_signals(**crossover), (False, True))

    def test_source_signals_preserve_single_ma_and_disabled_paths(self) -> None:
        values = {
            "close_price": 101.0,
            "previous_close": 101.0,
            "rsi_value": 71.0,
            "short_ma": 100.0,
            "previous_short_ma": 99.0,
            "long_ma": 102.0,
            "previous_long_ma": 100.0,
            "rsi_overbought": 70.0,
            "show_short_ma": True,
            "show_long_ma": False,
        }
        self.assertEqual(source_signals(**values), (True, False))
        self.assertEqual(
            source_signals(**{**values, "close_price": 98.0, "previous_close": 100.0}),
            (False, True),
        )
        self.assertEqual(
            source_signals(**{**values, "show_short_ma": False, "show_long_ma": False}),
            (False, False),
        )

    def test_wilder_rsi_and_all_moving_average_types_initialize(self) -> None:
        rsi = _WilderRsi(2)
        for close_price in (100.0, 110.0, 100.0):
            rsi.update(close_price)
        self.assertTrue(rsi.initialized)
        self.assertAlmostEqual(rsi.value, 50.0)
        for average_type in ("EMA", "SMA", "WMA", "HMA"):
            average = _MovingAverage(4, average_type)
            for close_price in range(1, 8):
                average.update(float(close_price))
            self.assertTrue(average.initialized, average_type)
        self.assertAlmostEqual(_weighted_average(deque([1.0, 2.0, 3.0])), 14.0 / 6.0)

    def test_marketplace_declares_version(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])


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

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.rsi_ma_combination_strategy import strategy as strategy_module  # noqa: E402
from strategies.rsi_ma_combination_strategy.strategy import RsiMaCombinationStrategy, RsiMaCombinationStrategyConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = RsiMaCombinationStrategy._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    return RsiMaCombinationStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"ma_type": "VWMA"},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiMaCombinationStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiMaCombinationStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 1 SOL at the median benchmark-window close 75.065 (Binance 1d, 2026-05-22..2026-08-19).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 75.065 / strategy.config.initial_capital, rel=1e-6)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("rsi_ma_combination_strategy", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RsiMaCombinationStrategy
    assert descriptor.config_cls is RsiMaCombinationStrategyConfig


def _long_stub(*, long=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _signals=lambda *a, **kw: signal,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit'):
        setattr(stub, name, MethodType(getattr(RsiMaCombinationStrategy, name), stub))
    return stub, calls, state


def _long_bar(high, low, close, ts_event=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), ts_event=ts_event)


def test_flat_entry_signal_goes_through_sizing_path():
    stub, calls, _ = _long_stub(signal=(True, False))
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_signal_exit_is_reduce_only_close_without_entry():
    stub, calls, _ = _long_stub(long=True, signal=(False, True))
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _long_stub(long=True, avg_px_open=100.0)
    low_ok = 100.0 * (100.0 - 10.0) / 100.0 + 0.01
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, low_ok, 99.0))
    assert calls == []
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, low_ok - 0.01, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_blocks_same_bar_entry_signal():
    stub, calls, _ = _long_stub(long=True, signal=(True, False), avg_px_open=100.0)
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 100.0 * (100.0 - 10.0) / 100.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _long_stub(long=True, open_positions=[])
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_with_record_rebuilds_stop_from_average_entry():
    stub, calls, _ = _long_stub(long=True, avg_px_open=200.0)
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(201.0, 200.0 * (100.0 - 10.0) / 100.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _long_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    RsiMaCombinationStrategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
