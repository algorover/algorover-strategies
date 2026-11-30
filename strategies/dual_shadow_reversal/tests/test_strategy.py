"""Focused tests for the dual shadow reversal strategy."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_shadow_reversal.strategy import _Candle
from strategies.dual_shadow_reversal.strategy import DualShadowReversal
from strategies.dual_shadow_reversal.strategy import DualShadowReversalConfig
from strategies.dual_shadow_reversal import strategy as strategy_module


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = PACKAGE_ROOT
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strategy = DualShadowReversal
CONFIG_CLS = DualShadowReversalConfig
SIZE_METHOD = "_qty"
SLUG = "dual-shadow-reversal"
# Legacy fixed 1 HYPE at the benchmark-window median close 61.133 on 100000 USDT.
LEGACY_NOTIONAL = 0.00061133
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class DualShadowReversalTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "dual_shadow_reversal", strategies_root=STRATEGIES_ROOT,
        )

        self.assertIs(descriptor.strategy_cls, DualShadowReversal)
        self.assertIs(descriptor.config_cls, DualShadowReversalConfig)

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = DualShadowReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.bars_until_close, 1)
        self.assertTrue(config.backtest_on_twice_alert)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads(
            (PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        config = instantiate_config_class(DualShadowReversalConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.bars_until_close, 0)
        self.assertGreater(config.order_fraction, 0)
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_shadowless_conditions_preserve_direction(self) -> None:
        previous = _Candle(open=99.0, high=101.0, low=98.0, close=100.0)
        bullish = _Candle(open=100.0, high=102.0, low=100.0, close=102.0)
        bearish = _Candle(open=100.0, high=100.0, low=98.0, close=98.0)

        self.assertTrue(DualShadowReversal._is_up(bullish, previous))
        self.assertFalse(DualShadowReversal._is_down(bullish, previous))
        self.assertTrue(DualShadowReversal._is_down(bearish, previous))
        self.assertFalse(DualShadowReversal._is_up(bearish, previous))

    def test_wicks_and_non_directional_closes_do_not_signal(self) -> None:
        previous = _Candle(open=99.0, high=101.0, low=98.0, close=100.0)
        upper_wick = _Candle(open=100.0, high=103.0, low=100.0, close=102.0)
        lower_wick = _Candle(open=100.0, high=102.0, low=99.0, close=102.0)
        unchanged = _Candle(open=100.0, high=100.0, low=100.0, close=100.0)

        self.assertFalse(DualShadowReversal._is_up(upper_wick, previous))
        self.assertFalse(DualShadowReversal._is_up(lower_wick, previous))
        self.assertFalse(DualShadowReversal._is_up(unchanged, previous))
        self.assertFalse(DualShadowReversal._is_down(unchanged, previous))

    def test_barssince_resets_on_either_signal_direction(self) -> None:
        value = DualShadowReversal._next_bars_since_signal(None, False)
        self.assertIsNone(value)
        value = DualShadowReversal._next_bars_since_signal(value, True)
        self.assertEqual(value, 0)
        value = DualShadowReversal._next_bars_since_signal(value, False)
        self.assertEqual(value, 1)
        value = DualShadowReversal._next_bars_since_signal(value, True)
        self.assertEqual(value, 0)

    def test_marketplace_keeps_assigned_identity(self) -> None:
        marketplace = json.loads(
            (PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"),
        )

        self.assertEqual(marketplace["slug"], "dual-shadow-reversal")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar(open_, high, low, close):
    return SimpleNamespace(bar_type=BAR, open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


BAR = "HYPE-BAR"


def _stub(*, long=False, short=False, pending=False, enter=False, close=False,
          avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _candle=DualShadowReversal._candle,
        _advance_pattern=lambda current: (enter, close),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_submits_one_sized_limit_entry_and_pending_blocks():
    stub, calls, state = _stub(enter=True)
    Strategy.on_bar(stub, _bar(100.0, 101.0, 100.0, 101.0))
    assert calls == [("enter", 101.0)]
    state["pending"] = True
    Strategy.on_bar(stub, _bar(100.0, 101.0, 100.0, 101.0))
    assert calls == [("enter", 101.0)]


def test_long_position_blocks_additional_entry_and_uses_timed_exit():
    stub, calls, _ = _stub(long=True, enter=True, close=True)
    Strategy.on_bar(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_loss_boundary_cancels_closes_and_latches():
    stub, calls, _ = _stub(long=True, enter=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _bar(100.0, 101.0, 95.01, 96.0))
    assert calls == []
    Strategy.on_bar(stub, _bar(100.0, 101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, enter=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(100.0, 101.0, 100.0, 101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _bar(100.0, 101.0, 100.0, 101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 101.0)


def test_limit_entry_uses_managed_quantity():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        instrument=SimpleNamespace(make_price=lambda px: px),
        _qty=lambda price: 0.5 if price == 61.0 else None,
        order_factory=SimpleNamespace(limit=lambda **kw: kw),
        submit_order=submitted.append,
    )
    Strategy._enter_long(stub, 61.0)
    assert submitted[0]["quantity"] == 0.5 and submitted[0]["price"] == 61.0
    stub._qty = lambda price: None
    Strategy._enter_long(stub, 61.0)
    assert len(submitted) == 1


if __name__ == "__main__":
    unittest.main()
