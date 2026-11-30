from __future__ import annotations

import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.model.data import BarType
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_moving_average_trend_trading_strategy import DynamicMovingAverageTrendTradingStrategy
from strategies.dynamic_moving_average_trend_trading_strategy import DynamicMovingAverageTrendTradingStrategyConfig
from strategies.dynamic_moving_average_trend_trading_strategy.strategy import PineEma
from strategies.dynamic_moving_average_trend_trading_strategy.strategy import PineRsi
from strategies.dynamic_moving_average_trend_trading_strategy.strategy import explosion_signal
from strategies.dynamic_moving_average_trend_trading_strategy.strategy import population_band_width


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_source_config(**overrides) -> DynamicMovingAverageTrendTradingStrategyConfig:
    """Return explicit FMZ defaults with optional field replacements."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "sensitivity": 150.0,
        "fast_ema_period": 20,
        "slow_ema_period": 40,
        "channel_period": 20,
        "band_multiplier": 1.5,
        "rsi_period": 14,
        "rsi_threshold": 40.0,
        "warmup_days": 65,
    }
    values.update(overrides)
    return DynamicMovingAverageTrendTradingStrategyConfig(**values)


class DynamicMovingAverageTrendTradingStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = DynamicMovingAverageTrendTradingStrategy(make_source_config())
        self.assertEqual(float(strategy.config.sensitivity), 150.0)
        self.assertEqual(strategy.config.fast_ema_period, 20)
        self.assertEqual(strategy.config.slow_ema_period, 40)
        self.assertEqual(strategy.config.channel_period, 20)
        self.assertEqual(float(strategy.config.band_multiplier), 1.5)
        self.assertEqual(float(strategy.config.rsi_threshold), 40.0)

    def test_invalid_period_order_threshold_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DynamicMovingAverageTrendTradingStrategy(make_source_config(fast_ema_period=40))
        with self.assertRaises(ValueError):
            DynamicMovingAverageTrendTradingStrategy(make_source_config(rsi_threshold=101.0))
        with self.assertRaises(ValueError):
            DynamicMovingAverageTrendTradingStrategy(make_source_config(warmup_days=40))

    def test_pine_ema_uses_sma_seed_then_recursive_updates(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_rsi_matches_wilder_seed_and_direction(self) -> None:
        rsi = PineRsi(3)
        self.assertIsNone(rsi.update(10.0))
        self.assertIsNone(rsi.update(11.0))
        self.assertIsNone(rsi.update(10.0))
        self.assertAlmostEqual(rsi.update(12.0), 75.0)
        self.assertGreater(rsi.update(13.0), 75.0)

    def test_bollinger_width_uses_population_deviation(self) -> None:
        values: deque[float] = deque([1.0, 2.0, 3.0], maxlen=3)
        self.assertAlmostEqual(population_band_width(values, 1.5), 2.449489742783178)

    def test_signal_preserves_long_only_entry_and_exit_rules(self) -> None:
        common = {
            "previous_macd": 1.0,
            "sensitivity": 150.0,
            "band_width": 10.0,
            "rsi_threshold": 40.0,
        }
        self.assertEqual(explosion_signal(macd=1.1, rsi=41.0, **common), "LONG")
        self.assertIsNone(explosion_signal(macd=1.1, rsi=40.0, **common))
        self.assertEqual(explosion_signal(macd=0.9, rsi=20.0, **common), "EXIT_LONG")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = document["strategy"]
        config = DynamicMovingAverageTrendTradingStrategyConfig(**strategy_values)
        DynamicMovingAverageTrendTradingStrategy(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(document["backtest"]["days"], 90)

    def test_discovery_resolves_local_strategy(self) -> None:
        resolved = resolve_strategy(
            "dynamic_moving_average_trend_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DynamicMovingAverageTrendTradingStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_moving_average_trend_trading_strategy import strategy as strategy_module  # noqa: E402

Strategy = DynamicMovingAverageTrendTradingStrategy
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dynamic-moving-average-trend-trading-strategy"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = Strategy._qty(stub, 100.0)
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
    return DynamicMovingAverageTrendTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.03},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_v3_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue["default_leverage"] == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 1860.175 / 100000.0, abs=0.0001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _process_bar=lambda bar, trade: calls.append(("process", trade)),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 90.01, 91.0))
    assert calls == [("process", True)]
    Strategy.on_bar(stub, _market_bar(101.0, 90.0, 91.0))
    assert calls[1:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True),
                         ("process", False)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls and ("process", True) not in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and calls[-1] == ("process", False)
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("process", True)


def test_entry_goes_through_sizing_and_is_skipped_when_rejected_or_exposed():
    submitted = []
    positions = []
    stub = SimpleNamespace(
        instrument=object(), config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        cache=SimpleNamespace(positions_open=lambda **kw: positions),
        _qty=lambda price: None,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=submitted.append,
    )
    Strategy._enter_long(stub, 100.0)
    assert submitted == []
    stub._qty = lambda price: 1.5
    Strategy._enter_long(stub, 100.0)
    assert submitted == [{"instrument_id": V3_INSTRUMENT, "order_side": OrderSide.BUY,
                          "quantity": 1.5}]
    positions.append(object())
    Strategy._enter_long(stub, 100.0)
    assert len(submitted) == 1


if __name__ == "__main__":
    unittest.main()
