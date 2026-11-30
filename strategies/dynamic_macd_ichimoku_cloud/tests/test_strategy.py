from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_macd_ichimoku_cloud import __all__
from strategies.dynamic_macd_ichimoku_cloud.strategy import _DonchianMidpoint
from strategies.dynamic_macd_ichimoku_cloud.strategy import _Macd
from strategies.dynamic_macd_ichimoku_cloud.strategy import (
    DynamicMacdIchimokuCloudStrategyConfig,
)
from strategies.dynamic_macd_ichimoku_cloud.strategy import evaluate_signal


class SignalTests(unittest.TestCase):
    def test_long_requires_bullish_crossover_and_cloud_confirmation(self) -> None:
        self.assertEqual(
            evaluate_signal(
                previous_macd=0.0,
                previous_signal=0.1,
                macd=0.2,
                signal=0.1,
                close=110.0,
                tenkan=105.0,
                kijun=100.0,
                span_a=102.5,
                span_b=101.0,
                displaced_tenkan=99.0,
            ),
            "LONG",
        )

    def test_short_preserves_displaced_tenkan_filter(self) -> None:
        values = dict(
            previous_macd=0.1,
            previous_signal=0.0,
            macd=-0.2,
            signal=-0.1,
            close=90.0,
            tenkan=95.0,
            kijun=100.0,
            span_a=97.5,
            span_b=98.0,
        )
        self.assertEqual(evaluate_signal(**values, displaced_tenkan=97.0), "SHORT")
        self.assertIsNone(evaluate_signal(**values, displaced_tenkan=98.0))

    def test_no_crossover_produces_no_signal(self) -> None:
        self.assertIsNone(
            evaluate_signal(
                previous_macd=0.2,
                previous_signal=0.1,
                macd=0.3,
                signal=0.1,
                close=110.0,
                tenkan=105.0,
                kijun=100.0,
                span_a=102.5,
                span_b=101.0,
                displaced_tenkan=99.0,
            )
        )


class IndicatorTests(unittest.TestCase):
    def test_donchian_midpoint_waits_for_full_window(self) -> None:
        midpoint = _DonchianMidpoint(3)
        self.assertIsNone(midpoint.update(11.0, 8.0))
        self.assertIsNone(midpoint.update(13.0, 9.0))
        self.assertEqual(midpoint.update(12.0, 7.0), 10.0)

    def test_macd_uses_first_observation_as_pine_ema_seed(self) -> None:
        macd = _Macd(2, 3, 2)
        self.assertEqual(macd.update(1.0), (0.0, 0.0))
        current = macd.update(2.0)
        self.assertIsNotNone(current)
        assert current is not None
        self.assertGreater(current[0], 0.0)


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DynamicMacdIchimokuCloudStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            tenkan_length=9,
            kijun_length=26,
            senkou_length=52,
            displacement=26,
            stop_loss_ticks=5.0,
            take_profit_ticks=10.0,
            warmup_days=3,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.tenkan_length, 9)
        self.assertEqual(config.kijun_length, 26)
        self.assertEqual(config.senkou_length, 52)
        self.assertEqual(config.displacement, 26)
        self.assertEqual(config.stop_loss_ticks, 5.0)
        self.assertEqual(config.take_profit_ticks, 10.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = DynamicMacdIchimokuCloudStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "DynamicMacdIchimokuCloudStrategy",
                "DynamicMacdIchimokuCloudStrategyConfig",
            ],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        self.assertIsNotNone(
            resolve_strategy(
                "dynamic_macd_ichimoku_cloud",
                strategies_root=Path(__file__).resolve().parents[2],
            )
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dynamic_macd_ichimoku_cloud import strategy as _module
from strategies.dynamic_macd_ichimoku_cloud.strategy import DynamicMacdIchimokuCloudStrategy as _Strategy
from strategies.dynamic_macd_ichimoku_cloud.strategy import DynamicMacdIchimokuCloudStrategyConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dynamic-macd-ichimoku-cloud"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_ticks": 0.5},
    {"fast_length": 30},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    # Former fixed 1 HYPE at the benchmark-window median close 61.133 USDT.
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(61.133, rel=1e-3)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    assert profile["shorting_required"] is True


_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, records=True):
    calls = []
    state = {"positions": [_NS(avg_px_open=avg_px_open)] if (long or short) and records else [],
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(price_increment=_px(0.01), multiplier=1.0),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"], order=lambda i: None),
        _exit_pending=False, _deferred_entry=None, _entry_order_ids=set(), _exit_order_ids=set(),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_required", "_latch_exit", "_is_flat", "_route", "_guard",
                 "_cancel_exit_orders", "_forget_order"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_tick_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    assert _module._tick_stop_breached(100.0, 101.0, 99.95, 0.05, is_long=True)
    assert not _module._tick_stop_breached(100.0, 101.0, 99.96, 0.05, is_long=True)
    assert _module._tick_stop_breached(100.0, 100.05, 99.0, 0.05, is_long=False)
    assert not _module._tick_stop_breached(100.0, 100.04, 99.0, 0.05, is_long=False)
    assert _module._tick_stop_breached(None, 101.0, 99.0, 0.05, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_stop_backstop_latches_and_blocks_signal():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    stub._update_signal = lambda bar: "SHORT"
    _Strategy.on_bar(stub, _bar(101.0, 99.95, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    orphan, orphan_calls, _ = _stub(short=True, records=False)
    orphan._update_signal = lambda bar: None
    _Strategy.on_bar(orphan, _bar(100.0, 100.0, 100.0))
    assert ("close", _INSTRUMENT, True) in orphan_calls


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, avg_px_open=100.0)
    stub._update_signal = lambda bar: "LONG"
    _Strategy.on_bar(stub, _bar(100.04, 99.0, 99.5))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 99.5)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 99.5) and stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True)
    stub._route(_Side.SELL, 99.0, in_position=True)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(long=True)
    stub2._route(_Side.SELL, 99.0, in_position=True)
    state2["positions"], state2["pending"] = [], True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_and_denied_entry_is_forgotten():
    stub, calls, _ = _stub()
    stub._update_signal = lambda bar: "LONG"
    _Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub._entry_order_ids.add("O-1")
    _Strategy.on_order_denied(stub, _NS(client_order_id="O-1"))
    assert stub._entry_order_ids == set()


if __name__ == "__main__":
    unittest.main()
