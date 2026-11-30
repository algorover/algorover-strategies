from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.multi_indicator_configurable_strategy_generator as package
from strategies.multi_indicator_configurable_strategy_generator.strategy import MultiIndicatorConfigurableStrategy
from strategies.multi_indicator_configurable_strategy_generator.strategy import MultiIndicatorConfigurableStrategyConfig
from strategies.multi_indicator_configurable_strategy_generator.strategy import _RollingRma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MultiIndicatorConfigurableStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.multi_indicator_configurable_strategy_generator")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.multi_indicator_configurable_strategy_generator")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(configs, [MultiIndicatorConfigurableStrategyConfig])
        self.assertEqual(strategies, [MultiIndicatorConfigurableStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("multi_indicator_configurable_strategy_generator", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MultiIndicatorConfigurableStrategy)
        self.assertIs(descriptor.config_cls, MultiIndicatorConfigurableStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = MultiIndicatorConfigurableStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            ema_fast_length=50,
            ema_middle_length=100,
            ema_slow_length=200,
            rsi_short_threshold=52.0,
            rsi_long_threshold=48.0,
            rsi_length=14,
            stochastic_k_length=14,
            stochastic_k_smoothing=1,
            stochastic_d_smoothing=3,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            adx_smoothing=14,
            adx_di_length=14,
            adx_threshold=25.0,
            long_stop_loss_pct=0.4,
            short_stop_loss_pct=0.4,
            long_take_profit_pct=0.5,
            short_take_profit_pct=0.5,
            max_consecutive_direction=3,
        )
        self.assertEqual(config.ema_slow_length, 200)
        self.assertEqual(config.rsi_short_threshold, 52.0)
        self.assertEqual(config.long_stop_loss_pct, 0.4)
        self.assertEqual(config.short_take_profit_pct, 0.5)
        self.assertEqual(config.max_consecutive_direction, 3)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MultiIndicatorConfigurableStrategyConfig, payload["strategy"])
        self.assertLess(config.ema_fast_length, config.ema_middle_length)
        self.assertLess(config.ema_middle_length, config.ema_slow_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreaterEqual(config.warmup_days * 288, config.ema_slow_length)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_signal_direction_preserves_all_default_filters(self) -> None:
        config = self._source_config()
        signal = MultiIndicatorConfigurableStrategy._signal_direction
        common = {
            "config": config,
            "close": 90.0,
            "ema_fast": 110.0,
            "ema_middle": 100.0,
            "ema_slow": 90.0,
            "rsi": 47.0,
            "stochastic_k": 51.0,
            "stochastic_d": 50.0,
            "histogram": -0.1,
            "positive_histogram_average": 0.2,
            "negative_histogram_average": -0.2,
            "adx": 26.0,
        }
        self.assertEqual(signal(**common), 1)
        common.update(
            ema_fast=90.0,
            ema_middle=100.0,
            ema_slow=110.0,
            rsi=53.0,
            stochastic_k=49.0,
            stochastic_d=50.0,
            histogram=0.1,
        )
        self.assertEqual(signal(**common), -1)
        common["adx"] = 25.0
        self.assertEqual(signal(**common), 0)

    def test_direction_limit_allows_initial_and_opposite_trades(self) -> None:
        allowed = MultiIndicatorConfigurableStrategy._direction_is_allowed_for_history
        self.assertTrue(allowed(1, [], 3))
        self.assertFalse(allowed(1, [1, 1, 1], 3))
        self.assertTrue(allowed(-1, [1, 1, 1], 3))

    def test_rma_uses_complete_sma_seed(self) -> None:
        average = _RollingRma(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)

    @staticmethod
    def _source_config() -> MultiIndicatorConfigurableStrategyConfig:
        return MultiIndicatorConfigurableStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
if __name__ == "__main__":
    unittest.main()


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

from strategies.multi_indicator_configurable_strategy_generator import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = MultiIndicatorConfigurableStrategy
SLUG = "multi-indicator-configurable-strategy-generator"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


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
    return MultiIndicatorConfigurableStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'long_stop_loss_pct': 0.001},
    {'short_stop_loss_pct': 100.0},
    {'short_take_profit_pct': 100.0},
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
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0 * 61.133, rel=1e-4)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["long_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["short_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, signal=0, open_orders=(), inflight=(), avg_px_open=100.0,
              open_positions=None, history=()):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=1.5)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "open": list(open_orders), "inflight": list(inflight)}
    factory = SimpleNamespace(
        stop_market=lambda **kw: SimpleNamespace(kind="stop_market", is_closed=False, **kw),
        limit=lambda **kw: SimpleNamespace(kind="limit", is_closed=False, **kw),
    )
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(make_price=lambda raw: round(raw, 6)),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, long_stop_loss_pct=0.4,
                               short_stop_loss_pct=0.4, long_take_profit_pct=0.5,
                               short_take_profit_pct=0.5, max_consecutive_direction=3),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["open"],
                              orders_inflight=lambda **kw: state["inflight"]),
        order_factory=factory, log=SimpleNamespace(warning=lambda msg: None),
        closed_directions=list(history), active_direction=0, protective_orders=[],
        _exit_pending=False,
        _update_indicators=lambda bar: signal,
        _direction_is_allowed_for_history=CLS._direction_is_allowed_for_history,
        submit_order=lambda order: calls.append(("submit", order.kind, order.order_side,
                                                 getattr(order, "reduce_only", None))),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_market_order=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_protect", "_current_direction", "_direction_is_allowed"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, close=value(close))


PROTECTED = (SimpleNamespace(kind="stop_market"),)


def test_flat_signal_submits_managed_entry():
    stub, calls, _ = _bar_stub(signal=1)
    CLS.on_bar(stub, _market_bar())
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_direction_history_limit_blocks_repeat():
    stub, calls, _ = _bar_stub(signal=1, history=(1, 1, 1))
    CLS.on_bar(stub, _market_bar())
    assert calls == []


def test_protected_position_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=1, open_orders=PROTECTED)
    CLS.on_bar(stub, _market_bar())
    assert calls == []


def test_restart_position_protection_rebuilt_reduce_only_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, signal=-1, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar())
    assert calls == [("submit", "stop_market", OrderSide.SELL, True),
                     ("submit", "limit", OrderSide.SELL, True)]
    stop, take = stub.protective_orders
    assert float(stop.trigger_price) == pytest.approx(200.0 * (1 - 0.4 / 100))
    assert float(take.price) == pytest.approx(200.0 * (1 + 0.5 / 100))
    assert stop.quantity == 1.5 and stub.active_direction == 1


def test_short_protection_levels_from_avg_px_open():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_position_opened(stub, SimpleNamespace())
    stop, take = stub.protective_orders
    assert stop.order_side == OrderSide.BUY and stop.reduce_only and take.reduce_only
    assert float(stop.trigger_price) == pytest.approx(100.4)
    assert float(take.price) == pytest.approx(99.5)


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar())
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(signal=1, open_orders=PROTECTED)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["open"] = []
    CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
