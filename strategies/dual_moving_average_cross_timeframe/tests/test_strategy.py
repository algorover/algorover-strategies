import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.dual_moving_average_cross_timeframe import (
    DualMovingAverageCrossTimeframe,
    DualMovingAverageCrossTimeframeConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


STRATEGIES_ROOT = Path(__file__).resolve().parents[2]


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = DualMovingAverageCrossTimeframeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=6,
            slow_length=14,
            trade_type="LONG",
            use_stop_loss=False,
            stop_loss_pct=2.5,
            take_profit_pct=5.0,
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.36,
        )
        strategy = DualMovingAverageCrossTimeframe(config)
        self.assertEqual(strategy.config.fast_length, 6)
        self.assertEqual(strategy.config.slow_length, 14)

    def test_signal_helper_emits_crosses_after_warmup(self):
        config = DualMovingAverageCrossTimeframeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.36,
        )
        strategy = DualMovingAverageCrossTimeframe(config)
        signals = []
        closes = [100.0] * 20 + [80.0] * 8 + [140.0] * 8 + [70.0] * 8
        for index, close in enumerate(closes, start=1):
            signals.append(strategy._advance(_bar(close, index), trade=True))
        self.assertTrue(any(up for up, _ in signals))
        self.assertTrue(any(down for _, down in signals))

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy("dual_moving_average_cross_timeframe", strategies_root=STRATEGIES_ROOT)
        config = instantiate_config_class(descriptor.config_cls, preset["strategy"])
        DualMovingAverageCrossTimeframe(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_length + 1)

    def test_local_discovery_resolves_single_pair(self):
        descriptor = resolve_strategy("dual_moving_average_cross_timeframe", strategies_root=STRATEGIES_ROOT)
        self.assertIs(descriptor.strategy_cls, DualMovingAverageCrossTimeframe)
        self.assertIs(descriptor.config_cls, DualMovingAverageCrossTimeframeConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_cross_timeframe import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossTimeframe
V3_CONFIG = strategy_module.DualMovingAverageCrossTimeframeConfig
SIZING = V3_CLASS._qty
SLUG = "dual-moving-average-cross-timeframe"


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"hard_stop_loss_pct": 0.05}, {"hard_stop_loss_pct": 100.0}, {"trade_type": "UP"}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _signal_stub(*, long=False, short=False, pending=False, cross=(False, False),
                 trade_type="LONG", avg_px_open=100.0, records=True):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "records": records}

    def positions_open(**kw):
        if not (state["long"] or state["short"]):
            return []
        return [SimpleNamespace(avg_px_open=avg_px_open)] if state["records"] else []

    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=V3_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, hard_stop_loss_pct=10.0,
                               trade_type=trade_type),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=positions_open),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: cross,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_stop_hit", "_is_flat", "_close_position"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_default_long_cross_down_closes_without_short():
    stub, calls, _ = _signal_stub(long=True, cross=(False, True))
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None
    stub, calls, _ = _signal_stub(cross=(True, False))
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]


def test_v3_both_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _signal_stub(short=True, cross=(True, False), trade_type="BOTH")
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert not _entries(calls) and ("close", V3_INSTRUMENT, True) in calls
    _closed(stub)
    assert not _entries(calls)  # still exposed
    stub, calls, state = _signal_stub(short=True, cross=(True, False), trade_type="BOTH")
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    state["short"] = False
    state["pending"] = True
    _closed(stub)
    assert not _entries(calls)  # pending order
    stub, calls, state = _signal_stub(short=True, cross=(True, False), trade_type="BOTH")
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    state["short"] = False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None


def test_v3_hard_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _signal_stub(long=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.01, 95.0))
    assert calls == []
    stub, calls, state = _signal_stub(long=True, cross=(True, False), avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.0)


def test_v3_short_stop_and_unrecorded_position_close():
    stub, calls, _ = _signal_stub(short=True, trade_type="SHORT", avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _v3_bar(109.99, 99.0, 105.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True, records=False)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


if __name__ == "__main__":
    unittest.main()
