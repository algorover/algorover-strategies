from __future__ import annotations

from collections import deque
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

import strategies.dual_stochastics_vwma_trend as package
from strategies.dual_stochastics_vwma_trend.strategy import DualStochasticsVwmaTrendStrategy
from strategies.dual_stochastics_vwma_trend.strategy import DualStochasticsVwmaTrendStrategyConfig
from strategies.dual_stochastics_vwma_trend.strategy import _RollingSma
from strategies.dual_stochastics_vwma_trend.strategy import _RollingVwma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DualStochasticsVwmaTrendStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_stochastics_vwma_trend")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_stochastics_vwma_trend")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [DualStochasticsVwmaTrendStrategyConfig])
        self.assertEqual(strategies, [DualStochasticsVwmaTrendStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_stochastics_vwma_trend", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualStochasticsVwmaTrendStrategy)
        self.assertIs(descriptor.config_cls, DualStochasticsVwmaTrendStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = DualStochasticsVwmaTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_period=30,
            long_period=90,
            smoothing=2,
            vwma_period=30,
        )

        self.assertEqual(config.short_period, 30)
        self.assertEqual(config.long_period, 90)
        self.assertEqual(config.smoothing, 2)
        self.assertEqual(config.vwma_period, 30)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualStochasticsVwmaTrendStrategyConfig, payload["strategy"])

        self.assertGreater(config.short_period, 0)
        self.assertGreaterEqual(config.long_period, config.short_period)
        self.assertGreaterEqual(config.warmup_days, config.long_period + config.smoothing + config.vwma_period)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_transition_actions_match_the_source_color_changes(self) -> None:
        action = DualStochasticsVwmaTrendStrategy._transition_action

        self.assertEqual(action(0, 1), 1)
        self.assertEqual(action(0, -1), -1)
        self.assertEqual(action(1, -1), 0)
        self.assertEqual(action(-1, 1), 0)
        self.assertEqual(action(1, 1), 0)

    def test_trend_color_requires_both_series_to_move_together(self) -> None:
        color = DualStochasticsVwmaTrendStrategy._trend_color

        self.assertEqual(color(previous_ts=90.0, current_ts=91.0, previous_tsl=95.0, current_tsl=96.0), 1)
        self.assertEqual(color(previous_ts=91.0, current_ts=90.0, previous_tsl=96.0, current_tsl=95.0), -1)
        self.assertEqual(color(previous_ts=90.0, current_ts=91.0, previous_tsl=96.0, current_tsl=95.0), 0)
        self.assertEqual(color(previous_ts=None, current_ts=91.0, previous_tsl=None, current_tsl=96.0), 0)

    def test_stochastic_uses_close_high_low_order_and_smoothing(self) -> None:
        highs: deque[float] = deque(maxlen=2)
        lows: deque[float] = deque(maxlen=2)
        average = _RollingSma(2)
        update = DualStochasticsVwmaTrendStrategy._update_stochastic

        self.assertIsNone(update(high=10.0, low=0.0, close=5.0, highs=highs, lows=lows, average=average))
        self.assertIsNone(update(high=20.0, low=5.0, close=15.0, highs=highs, lows=lows, average=average))
        self.assertAlmostEqual(
            update(high=30.0, low=10.0, close=20.0, highs=highs, lows=lows, average=average),
            (75.0 + 60.0) / 2.0,
        )

    def test_vwma_weights_the_derived_series_by_bar_volume(self) -> None:
        vwma = _RollingVwma(3)

        self.assertIsNone(vwma.update(10.0, 1.0))
        self.assertIsNone(vwma.update(20.0, 2.0))
        self.assertAlmostEqual(vwma.update(40.0, 1.0), 22.5)
        self.assertAlmostEqual(vwma.update(50.0, 2.0), 36.0)

    def test_marketplace_declares_a_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.dual_stochastics_vwma_trend import strategy as _module
from strategies.dual_stochastics_vwma_trend.strategy import DualStochasticsVwmaTrendStrategy as _Strategy
from strategies.dual_stochastics_vwma_trend.strategy import DualStochasticsVwmaTrendStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-stochastics-vwma-trend"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.639393)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
_INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stop_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stop_stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def _long_stub(action, **kwargs):
    stub, calls, state = _stop_stub(**kwargs)
    stub._update_indicators = lambda bar: action
    return stub, calls, state


def _long_bar(high, low, close):
    return _market_bar(high, low, close)


def test_long_only_stop_uses_actual_average_entry():
    stub, _, _ = _long_stub(0, long=True, avg_px_open=100.0)
    assert _Strategy._stop_hit(stub, 90.01) is False
    assert _Strategy._stop_hit(stub, 90.0) is True
    stub2, _, _ = _long_stub(0, long=True, open_positions=[])
    assert _Strategy._stop_hit(stub2, 99.0) is True


def test_stop_loss_cancels_and_closes_reduce_only_and_blocks_entry():
    stub, calls, _ = _long_stub(1, long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _long_bar(101.0, 89.9, 90.5))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _long_stub(1, pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_entry_skipped_while_long_or_pending_and_signal_exit_is_reduce_only():
    stub, calls, _ = _long_stub(1, long=True)
    _Strategy.on_bar(stub, _long_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _long_stub(1, pending=True)
    _Strategy.on_bar(stub2, _long_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []
    stub3, calls3, _ = _long_stub(-1, long=True)
    _Strategy.on_bar(stub3, _long_bar(101.0, 99.0, 100.0))
    assert calls3 == [("close", _INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
