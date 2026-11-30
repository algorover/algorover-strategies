from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_ema_multi_period_dynamic_crossover_quantitative_trading_system as strategy_package
from strategies.macd_ema_multi_period_dynamic_crossover_quantitative_trading_system.strategy import MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig
from strategies.macd_ema_multi_period_dynamic_crossover_quantitative_trading_system.strategy import macd_position_signal


PACKAGE_DIR = Path(__file__).parents[1]


class SignalRulesTest(unittest.TestCase):
    def test_crossover_enters_only_when_flat(self) -> None:
        self.assertEqual(macd_position_signal(-1.0, -0.5, 0.5, 0.0, False), "ENTER_LONG")
        self.assertIsNone(macd_position_signal(-1.0, -0.5, 0.5, 0.0, True))

    def test_crossunder_exits_only_when_long(self) -> None:
        self.assertEqual(macd_position_signal(1.0, 0.5, -0.5, 0.0, True), "EXIT_LONG")
        self.assertIsNone(macd_position_signal(1.0, 0.5, -0.5, 0.0, False))

    def test_non_crossing_values_do_nothing(self) -> None:
        self.assertIsNone(macd_position_signal(1.0, 0.5, 1.5, 1.0, False))
        self.assertIsNone(macd_position_signal(-1.0, -0.5, -1.5, -1.0, True))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            ema_10_length=10,
            ema_20_length=20,
            ema_50_length=50,
            ema_100_length=100,
            ema_200_length=200,
            warmup_days=10,
            initial_capital=5000.0,
            order_fraction=0.0122266,
        )
        self.assertEqual((config.fast_length, config.slow_length, config.signal_smoothing), (12, 26, 9))
        self.assertEqual(
            (
                config.ema_10_length,
                config.ema_20_length,
                config.ema_50_length,
                config.ema_100_length,
                config.ema_200_length,
            ),
            (10, 20, 50, 100, 200),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_200_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_ema_multi_period_dynamic_crossover_quantitative_trading_system",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystem",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystem",
                "MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        payload = json.loads((PACKAGE_DIR / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "macd-ema-multi-period-dynamic-crossover-quantitative-trading-system",
        )
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_english_only(self) -> None:
        chinese_text = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        for path in PACKAGE_DIR.rglob("*.py"):
            self.assertIsNone(chinese_text.search(path.read_text(encoding="utf-8")), str(path))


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

from strategies.macd_ema_multi_period_dynamic_crossover_quantitative_trading_system import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystem
SLUG = "macd-ema-multi-period-dynamic-crossover-quantitative-trading-system"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
    return strategy_module.MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.02},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.01},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'leverage': 0.5},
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
    assert strategy.config.order_fraction == pytest.approx(1.0 * 61.133 / 5000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}





def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(low), close=value(close),
                           volume=value(1.0))


BUY, SELL = (True, False), (False, True)


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_sell_signal_closes_long_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=SELL)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=BUY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.01, 98.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(97.0, 98.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(194.5, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(194.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
