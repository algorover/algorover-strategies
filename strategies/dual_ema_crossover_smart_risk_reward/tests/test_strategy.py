import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_crossover_smart_risk_reward import (
    DualEmaCrossoverSmartRiskReward,
)
from strategies.dual_ema_crossover_smart_risk_reward import (
    DualEmaCrossoverSmartRiskRewardConfig,
)


class StrategyTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        }
        values.update(overrides)
        return DualEmaCrossoverSmartRiskRewardConfig(**values)

    def test_fmz_source_defaults_construct_explicitly(self):
        config = self.make_config(
            short_ema_length=15,
            long_ema_length=50,
            stop_lookback=2,
            risk_reward_ratio=2.0,
        )
        self.assertEqual(config.short_ema_length, 15)
        self.assertEqual(config.long_ema_length, 50)
        self.assertEqual(config.stop_lookback, 2)
        self.assertEqual(config.risk_reward_ratio, 2.0)
        self.assertEqual(config.order_fraction, 0.3)

    def test_cross_direction_matches_both_fmz_signals(self):
        signal = DualEmaCrossoverSmartRiskReward._cross_direction
        self.assertEqual(signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(signal(101.0, 100.0, 102.0, 100.0), 0)

    def test_risk_levels_use_only_prior_two_opens(self):
        long_levels = DualEmaCrossoverSmartRiskReward._risk_levels(
            direction=1,
            close_price=105.0,
            prior_opens=(100.0, 102.0),
            risk_reward_ratio=2.0,
        )
        short_levels = DualEmaCrossoverSmartRiskReward._risk_levels(
            direction=-1,
            close_price=95.0,
            prior_opens=(100.0, 102.0),
            risk_reward_ratio=2.0,
        )
        self.assertEqual(long_levels, (100.0, 115.0))
        self.assertEqual(short_levels, (102.0, 81.0))

    def test_indicator_path_emits_both_cross_directions(self):
        strategy = DualEmaCrossoverSmartRiskReward(
            self.make_config(short_ema_length=2, long_ema_length=3)
        )
        bars = [
            (30.0, 30.0),
            (20.0, 20.0),
            (10.0, 10.0),
            (20.0, 20.0),
            (30.0, 30.0),
            (20.0, 20.0),
        ]
        results = [
            strategy._advance(open_price=open_price, close_price=close, trade=True)
            for open_price, close in bars
        ]
        self.assertEqual(results[-2], (1, 10.0, 70.0))
        self.assertEqual(results[-1], (-1, 30.0, 0.0))

    def test_nonpositive_short_target_does_not_disable_stop(self):
        strategy = DualEmaCrossoverSmartRiskReward(self.make_config())
        strategy._stop_price = 30.0
        strategy._take_profit_price = 0.0
        self.assertTrue(strategy._bracket_hit(is_long=False, high=31.0, low=10.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualEmaCrossoverSmartRiskRewardConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_ema_length, config.long_ema_length)
        self.assertGreaterEqual(config.warmup_days, config.long_ema_length)

    def test_invalid_length_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "short_ema_length"):
            DualEmaCrossoverSmartRiskReward(
                self.make_config(short_ema_length=50, long_ema_length=15)
            )

    def test_discovery_resolves_package(self):
        resolved = resolve_strategy("dual_ema_crossover_smart_risk_reward", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DualEmaCrossoverSmartRiskReward)
        self.assertIs(resolved.config_cls, DualEmaCrossoverSmartRiskRewardConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.dual_ema_crossover_smart_risk_reward import strategy as _module
from strategies.dual_ema_crossover_smart_risk_reward.strategy import DualEmaCrossoverSmartRiskReward as _Strategy
from strategies.dual_ema_crossover_smart_risk_reward.strategy import DualEmaCrossoverSmartRiskRewardConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "dual-ema-crossover-smart-risk-reward"


def _preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((_PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._quantity(stub, 100.0)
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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"short_ema_length": 60}])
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
    assert cfg.leverage * cfg.order_fraction == _pytest.approx(0.3)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    assert profile["shorting_required"] is True


# Behaviour helpers: bar and on_bar stubs.

_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close),
               open=_px(close if open_ is None else open_), volume=_px(1.0), ts_event=0)


def _order_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
                open_positions=None, **attrs):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0, price_increment=_px(0.01)),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        signal_bar_type=_BAR_TYPE,
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short,
                      is_flat=lambda i: not (long or short),
                      net_position=lambda i: 1 if long else (-1 if short else 0)),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@_pytest.mark.skipif(not hasattr(_module, "_stop_breached"), reason="source stop kept")
def test_v3_stop_boundary_is_inclusive_and_unknown_entry_fails_closed():
    pct = 10.0
    assert _module._stop_breached(100.0, 101.0, 90.0, pct, is_long=True)
    assert not _module._stop_breached(100.0, 101.0, 90.01, pct, is_long=True)
    assert _module._stop_breached(100.0, 110.0, 99.0, pct, is_long=False)
    assert not _module._stop_breached(100.0, 109.99, 99.0, pct, is_long=False)
    assert _module._stop_breached(None, 101.0, 99.0, pct, is_long=True)


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _order_stub(long=True)
    assert _Strategy._latch_exit(stub, True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert _Strategy._latch_exit(stub, False) is True and stub._exit_pending is True
    state["pending"] = False
    assert _Strategy._latch_exit(stub, False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def _srr_stub(direction=0, stop=0.0, target=0.0, **kw):
    stub, calls, state = _order_stub(**kw)
    stub._advance = lambda **k: (direction, 95.0 if direction > 0 else 105.0,
                                 110.0 if direction > 0 else 90.0)
    stub._stop_price, stub._take_profit_price = stop, target
    for name in ("_bracket_hit", "_clear_brackets", "_open"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_flat_cross_enters_through_sizing_and_sets_bracket():
    stub, calls, _ = _srr_stub(1)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price) == (95.0, 110.0)


def test_v3_reversal_closes_first_and_opens_with_bracket_after_close():
    stub, calls, state = _srr_stub(-1, stop=95.0, target=120.0, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0, 105.0, 90.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.SELL, 100.0, 105.0, 90.0)
    state["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.SELL, 100.0)
    assert (stub._stop_price, stub._take_profit_price) == (105.0, 90.0)


def test_v3_bracket_stop_cancels_closes_and_latches_without_entry():
    stub, calls, _ = _srr_stub(-1, stop=95.0, target=120.0, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_position_without_bracket_levels_fails_closed():
    stub, calls, _ = _srr_stub(0, short=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls


def test_v3_latched_exit_blocks_entry_until_flat():
    stub, calls, state = _srr_stub(1, pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
