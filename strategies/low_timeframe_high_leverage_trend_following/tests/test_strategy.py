from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.low_timeframe_high_leverage_trend_following import LowTimeframeHighLeverageTrendFollowing
from strategies.low_timeframe_high_leverage_trend_following import LowTimeframeHighLeverageTrendFollowingConfig
from strategies.low_timeframe_high_leverage_trend_following.strategy import TrendSignalModel


class SignalModelTest(unittest.TestCase):
    def test_source_defaults_require_cross_rsi_and_volume(self) -> None:
        model = TrendSignalModel(
            ema_length=9,
            rsi_length=14,
            rsi_threshold=50.0,
            volume_sma_length=50,
            volume_multiplier=1.5,
            stop_loss_percent=1.3,
            risk_reward_ratio=2.0,
        )
        for close in [100.0 - index * 0.1 for index in range(50)]:
            self.assertIsNone(model.update(close, 100.0))
        signal = model.update(110.0, 1000.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "LONG")
        self.assertAlmostEqual(signal.stop_loss, 108.57)
        self.assertAlmostEqual(signal.take_profit, 112.86)

    def test_short_prices_preserve_source_risk_reward_formula(self) -> None:
        model = TrendSignalModel(
            ema_length=2,
            rsi_length=1,
            rsi_threshold=50.0,
            volume_sma_length=2,
            volume_multiplier=1.0,
            stop_loss_percent=1.3,
            risk_reward_ratio=2.0,
        )
        self.assertIsNone(model.update(100.0, 100.0))
        self.assertIsNone(model.update(101.0, 100.0))
        signal = model.update(90.0, 1000.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "SHORT")
        self.assertAlmostEqual(signal.stop_loss, 91.17)
        self.assertAlmostEqual(signal.take_profit, 87.66)


class PackageContractTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_defaults_and_hourly_bars(self) -> None:
        config = LowTimeframeHighLeverageTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema_length, 9)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_threshold, 50.0)
        self.assertEqual(config.volume_sma_length, 50)
        self.assertEqual(config.volume_multiplier, 1.5)
        self.assertEqual(config.stop_loss_percent, 1.3)
        self.assertEqual(config.risk_reward_ratio, 2.0)
        self.assertEqual(config.signal_bar_spec, "1-HOUR-LAST-EXTERNAL")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = LowTimeframeHighLeverageTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            ema_length=strategy["ema_length"],
            rsi_length=strategy["rsi_length"],
            rsi_threshold=strategy["rsi_threshold"],
            volume_sma_length=strategy["volume_sma_length"],
            volume_multiplier=strategy["volume_multiplier"],
            stop_loss_percent=strategy["stop_loss_percent"],
            risk_reward_ratio=strategy["risk_reward_ratio"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.bar_type), f"{config.instrument_id}-{config.signal_bar_spec}")
        self.assertGreaterEqual(config.warmup_days * 24, config.volume_sma_length)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.low_timeframe_high_leverage_trend_following as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [LowTimeframeHighLeverageTrendFollowingConfig])
        self.assertEqual(strategies, [LowTimeframeHighLeverageTrendFollowing])

    def test_strategy_is_discoverable(self) -> None:
        resolved = resolve_strategy(
            "low_timeframe_high_leverage_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, LowTimeframeHighLeverageTrendFollowing)
        self.assertIs(resolved.config_cls, LowTimeframeHighLeverageTrendFollowingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.low_timeframe_high_leverage_trend_following import strategy as strategy_module  # noqa: E402
from strategies.low_timeframe_high_leverage_trend_following.strategy import TradeSignal  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowTimeframeHighLeverageTrendFollowing
CONFIG_CLS = strategy_module.LowTimeframeHighLeverageTrendFollowingConfig
SIZE_METHOD = "_qty"
SLUG = "low-timeframe-high-leverage-trend-following"
LEGACY_NOTIONAL = 1.0 * 63924.6 / 100000.0
INVALID = [{"order_fraction": 0.5}, {"stop_loss_percent": 0.05}, {"stop_loss_percent": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_percent"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



# --- Bracket / reversal / restart behaviour (stubbed engine) -------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
LONG_SIGNAL = TradeSignal("LONG", 98.7, 102.6)
SHORT_SIGNAL = TradeSignal("SHORT", 101.3, 97.4)
BOUND = ["_process_bar", "_is_flat", "_rebuild_protection"]


def _hour_bar(close=100.0):
    return SimpleNamespace(close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _stub(*, long=False, short=False, pending=False, inflight=False, signal=None,
          avg_px_open=100.0, open_positions=None):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=2.0)] if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    model = SimpleNamespace(update=lambda close, volume: signal, stop_loss_fraction=0.013,
                            risk_reward_ratio=2.0)
    factory = SimpleNamespace(
        stop_market=lambda **kw: ("stop_market", kw),
        limit=lambda **kw: ("limit", kw),
    )
    stub = SimpleNamespace(
        id="S-1", model=model, order_factory=factory,
        instrument=SimpleNamespace(make_qty=lambda v: v, make_price=lambda v: round(v, 6)),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _deferred_signal=None, stop_order=None, take_profit_order=None,
        _has_pending_orders=lambda: pending, _has_inflight_orders=lambda: inflight,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _submit_bracket=lambda sig, price: calls.append(("bracket", sig.direction, price)),
        _refresh_protection=lambda sig: calls.append(("refresh", sig.direction)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_submits_bracket_only_after_position_closed():
    stub, calls, state = _stub(short=True, pending=True, signal=LONG_SIGNAL)
    stub._process_bar(_hour_bar(), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_signal == (LONG_SIGNAL, 100.0)
    state["positions"], state["short"] = [], False
    stub._has_pending_orders = lambda: False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("bracket", "LONG", 100.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, pending=True, signal=SHORT_SIGNAL)
    stub._process_bar(_hour_bar(), allow_orders=True)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "bracket"]
    stub2, calls2, state2 = _stub(long=True, pending=True, signal=SHORT_SIGNAL)
    stub2._process_bar(_hour_bar(), allow_orders=True)
    state2["positions"], state2["long"] = [], False
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "bracket"]
    assert calls2[-1] == ("cancel", INSTRUMENT)


def test_same_side_signal_refreshes_protection_without_adding_exposure():
    stub, calls, _ = _stub(long=True, pending=True, signal=LONG_SIGNAL)
    stub._process_bar(_hour_bar(), allow_orders=True)
    assert calls == [("refresh", "LONG")]


def test_flat_signal_submits_sized_bracket_and_skips_with_pending_orders():
    stub, calls, _ = _stub(signal=SHORT_SIGNAL)
    stub._process_bar(_hour_bar(), allow_orders=True)
    assert calls == [("bracket", "SHORT", 100.0)]
    stub, calls, _ = _stub(signal=SHORT_SIGNAL, pending=True)
    stub._process_bar(_hour_bar(), allow_orders=True)
    assert calls == []


def test_restart_position_without_orders_rebuilds_stop_and_target_from_average_entry():
    stub, calls, _ = _stub(long=True, pending=False, signal=SHORT_SIGNAL, avg_px_open=200.0)
    stub._process_bar(_hour_bar(), allow_orders=True)
    submitted = [c[1] for c in calls if c[0] == "submit"]
    assert [kind for kind, _ in submitted] == ["stop_market", "limit"]
    stop, target = submitted[0][1], submitted[1][1]
    assert stop["order_side"] == OrderSide.SELL and stop["reduce_only"] is True
    assert stop["trigger_price"] == pytest.approx(200.0 * (1 - 0.013))
    assert target["price"] == pytest.approx(200.0 + 200.0 * 0.013 * 2.0)
    assert stop["quantity"] == 2.0 and target["reduce_only"] is True
    assert not [c for c in calls if c[0] == "bracket"]
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    stub._process_bar(_hour_bar(), allow_orders=True)
    stop = [c[1] for c in calls if c[0] == "submit"][0][1]
    assert stop["order_side"] == OrderSide.BUY
    assert stop["trigger_price"] == pytest.approx(101.3)


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    stub._process_bar(_hour_bar(), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]


def test_historical_bars_never_trade():
    stub, calls, _ = _stub(signal=LONG_SIGNAL)
    stub._process_bar(_hour_bar(), allow_orders=False)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
