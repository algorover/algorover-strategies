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

import strategies.dual_moving_average_bollinger_bands_trend_following as package
from strategies.dual_moving_average_bollinger_bands_trend_following.strategy import _BandState
from strategies.dual_moving_average_bollinger_bands_trend_following.strategy import DualMovingAverageBollingerBandsStrategy
from strategies.dual_moving_average_bollinger_bands_trend_following.strategy import DualMovingAverageBollingerBandsStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DualMovingAverageBollingerBandsStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_moving_average_bollinger_bands_trend_following")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_moving_average_bollinger_bands_trend_following")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [DualMovingAverageBollingerBandsStrategyConfig])
        self.assertEqual(concrete_strategies, [DualMovingAverageBollingerBandsStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_bollinger_bands_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageBollingerBandsStrategy)
        self.assertIs(descriptor.config_cls, DualMovingAverageBollingerBandsStrategyConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageBollingerBandsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            trade_on_simple=False,
            trade_on_augmented=True,
            periods=20,
            std_multiplier=2.0,
            max_spread_bb=20000.0,
            entry_source="close",
            take_profit_band="middle",
            stop_loss_percent=3.0,
            trailing=False,
            trailing_percent=6.0,
            sell_profit_only=False,
            initial_capital=5000.0,
            warmup_days=1,
        )
        self.assertFalse(config.trade_on_simple)
        self.assertTrue(config.trade_on_augmented)
        self.assertEqual(config.periods, 20)
        self.assertEqual(config.std_multiplier, 2.0)
        self.assertEqual(config.max_spread_bb, 20000.0)
        self.assertEqual(config.stop_loss_percent, 3.0)
        self.assertEqual(config.trailing_percent, 6.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualMovingAverageBollingerBandsStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.periods)

    def test_augmented_bands_use_ema_of_high_and_low(self) -> None:
        state = _BandState(periods=2, multiplier=2.0)
        self.assertIsNone(state.update(close=10.0, high=12.0, low=8.0))
        bands = state.update(close=14.0, high=18.0, low=9.0)
        assert bands is not None
        self.assertEqual(bands["simple_middle"], 12.0)
        self.assertEqual(bands["simple_upper"], 16.0)
        self.assertEqual(bands["simple_lower"], 8.0)
        self.assertAlmostEqual(bands["augmented_middle"], 12.666666666666666)
        self.assertEqual(bands["augmented_upper"], 20.0)
        self.assertAlmostEqual(bands["augmented_lower"], 4.666666666666667)

    def test_exit_priority_preserves_protective_stops(self) -> None:
        reason = DualMovingAverageBollingerBandsStrategy._exit_reason(
            low=94.0,
            high=106.0,
            target=105.0,
            fixed_stop=95.0,
            trailing_stop=96.0,
            sell_profit_only=False,
            profitable=True,
        )
        self.assertEqual(reason, "fixed_stop")

    def test_profit_filter_does_not_disable_stop(self) -> None:
        reason = DualMovingAverageBollingerBandsStrategy._exit_reason(
            low=94.0,
            high=106.0,
            target=105.0,
            fixed_stop=95.0,
            trailing_stop=0.0,
            sell_profit_only=True,
            profitable=False,
        )
        self.assertEqual(reason, "fixed_stop")

    def test_marketplace_version_not_below_assigned(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (2, 0, 3))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dual_moving_average_bollinger_bands_trend_following import strategy as strategy_module
from strategies.dual_moving_average_bollinger_bands_trend_following.strategy import DualMovingAverageBollingerBandsStrategy as CLS
from strategies.dual_moving_average_bollinger_bands_trend_following.strategy import DualMovingAverageBollingerBandsStrategyConfig as CONFIG_CLS

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_percent': 0.05}, {'stop_loss_percent': 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
BANDS = {"simple_middle": 100.0, "simple_upper": 110.0, "simple_lower": 90.0,
         "augmented_middle": 105.0, "augmented_upper": 115.0, "augmented_lower": 95.0}


def _bar_stub(*, long=True, bands=BANDS, stop=0.0, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    holder = {"positions": positions if open_positions is None else open_positions, "long": long,
              "open": [], "inflight": []}
    cfg = {**_preset()["strategy"]}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT, "bar_type": SIGNAL_BAR}),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"],
                              orders_open=lambda **kw: holder["open"],
                              orders_inflight=lambda **kw: holder["inflight"]),
        _exit_pending=False, _stop_price=stop, _trailing_stop=0.0,
        _update_bands=lambda bar: bands,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda close: calls.append(("enter", close)),
    )
    for name in ("_stop_hit", "_latch_exit", "_has_pending", "_manage_position",
                 "_average_entry_price", "_profit_target", "_entry_signal"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    stub._exit_reason = CLS._exit_reason
    stub._bar_source = CLS._bar_source
    return stub, calls, holder


def _bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=SIGNAL_BAR, open=value(close), high=value(high),
                           low=value(low), close=value(close))


def test_fixed_stop_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(stop=97.0)
    CLS.on_bar(stub, _bar(101.0, 96.9, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], open=["order"])
    CLS.on_bar(stub, _bar(101.0, 90.0, 94.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["open"] = []
    CLS.on_bar(stub, _bar(101.0, 90.0, 94.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 94.0)


def test_unknown_signal_stop_falls_back_to_actual_average_entry():
    stub, calls, _ = _bar_stub(stop=0.0, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(101.0, 97.01, 99.0))
    assert calls == []
    CLS.on_bar(stub, _bar(101.0, 97.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_fallback_stop_runs_during_indicator_warmup():
    stub, calls, _ = _bar_stub(bands=None, avg_px_open=100.0)
    CLS.on_bar(stub, _bar(101.0, 97.0, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(open_positions=[])
    CLS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_profit_target_exit_latches_and_does_not_add():
    stub, calls, _ = _bar_stub(stop=90.0)
    CLS.on_bar(stub, _bar(106.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
