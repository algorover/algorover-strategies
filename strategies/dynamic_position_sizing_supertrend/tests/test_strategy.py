import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_position_sizing_supertrend import DynamicPositionSizingSuperTrend
from strategies.dynamic_position_sizing_supertrend import (
    DynamicPositionSizingSuperTrendConfig,
)
from strategies.dynamic_position_sizing_supertrend.strategy import _group_exit_price
from strategies.dynamic_position_sizing_supertrend.strategy import _SuperTrendSignal
from strategies.dynamic_position_sizing_supertrend.strategy import risk_size_multiplier
from strategies.dynamic_position_sizing_supertrend import strategy as _sizing_module


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_are_available_through_explicit_config(self):
        config = DynamicPositionSizingSuperTrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertEqual(config.risk_fraction, 0.01)
        self.assertEqual(config.reward_risk_ratio, 5.0)

    def test_signal_helper_preserves_source_reversal_direction(self):
        signal = _SuperTrendSignal(atr_period=3, atr_multiplier=3.0)

        self.assertIsNone(signal.update(11.0, 9.0, 10.0))
        self.assertIsNone(signal.update(11.0, 9.0, 10.0))
        self.assertEqual(signal.update(11.0, 9.0, 10.0), (1, 4.0, False, False))
        self.assertEqual(signal.update(6.0, 4.0, 5.0)[2:], (False, False))
        self.assertEqual(signal.update(4.0, 2.0, 3.0)[2:], (False, True))
        self.assertEqual(signal.update(20.0, 18.0, 19.0)[2:], (True, False))

    def test_group_exit_uses_source_stop_target_and_intrabar_order(self):
        self.assertEqual(
            _group_exit_price(OrderSide.BUY, 100.0, 106.0, 98.0, 99.0, 105.0),
            99.0,
        )
        self.assertEqual(
            _group_exit_price(OrderSide.SELL, 100.0, 102.0, 94.0, 101.0, 95.0),
            101.0,
        )
        self.assertIsNone(
            _group_exit_price(OrderSide.BUY, 100.0, 104.0, 100.0, 99.0, 105.0),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DynamicPositionSizingSuperTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id.value, market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.atr_period)
        self.assertGreater(config.reward_risk_ratio, 0.0)

    def test_package_exports_and_discovery_are_unambiguous(self):
        descriptor = resolve_strategy(
            "dynamic_position_sizing_supertrend",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DynamicPositionSizingSuperTrend)
        self.assertIs(descriptor.config_cls, DynamicPositionSizingSuperTrendConfig)

    def test_marketplace_version_matches_assigned_release(self):
        manifest_path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["slug"], "dynamic-position-sizing-supertrend")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")


PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(_sizing_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicPositionSizingSuperTrend._qty(strategy, 100.0, **kwargs)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(
        leverage=leverage,
        max_equivalent_leverage=max(leverage, _preset()["max_equivalent_leverage"]),
    )
    c = strategy.config
    quantity = _size(strategy)
    assert float(quantity) == pytest.approx(
        c.initial_capital * leverage * c.order_fraction / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-position-sizing-supertrend"
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "balance_free", "account_for_venue"}]
    assert reads == []


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    backtest = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]
    for venue in backtest["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue["default_leverage"] == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0


def _px(value: float):
    return SimpleNamespace(as_double=lambda: value)


class _Harness:
    """Patch portfolio/cache/order hooks on a real strategy instance."""

    def __init__(self, strategy, *, side: str = "flat", avg: float = 100.0, pending: bool = False):
        self.strategy = strategy
        self.state = {"side": side, "pending": pending, "avg": avg}
        self.calls = []
        state = self.state
        self.portfolio = SimpleNamespace(
            is_net_long=lambda ident: state["side"] == "long",
            is_net_short=lambda ident: state["side"] == "short",
            is_flat=lambda ident: state["side"] == "flat",
        )
        self.cache = SimpleNamespace(
            positions_open=lambda **kw: ([SimpleNamespace(
                avg_px_open=state["avg"], quantity=_px(1.0),
                side=SimpleNamespace(name="LONG" if state["side"] == "long" else "SHORT"),
            )] if state["side"] != "flat" else []),
            orders_open=lambda **kw: [object()] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
            instrument=lambda ident: strategy.instrument,
        )

    def __enter__(self):
        cls = type(self.strategy)
        self._patches = [
            patch.object(cls, "portfolio", property(lambda s: self.portfolio)),
            patch.object(cls, "cache", property(lambda s: self.cache)),
            patch.object(cls, "order_factory", property(
                lambda s: SimpleNamespace(market=lambda **kw: kw))),
            patch.object(self.strategy, "cancel_all_orders", lambda *a, **k: self.calls.append("cancel")),
            patch.object(self.strategy, "close_all_positions",
                         lambda ident, reduce_only=False, **k: self.calls.append(("close", reduce_only))),
            patch.object(self.strategy, "submit_order", lambda order, *a, **k: self.calls.append(("submit", order))),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self._patches):
            item.stop()


INSTRUMENT = InstrumentId.from_str("HYPEUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def test_risk_multiplier_is_bounded_and_scales_order(capsys):
    assert risk_size_multiplier(0.01, 100.0, 2.0) == pytest.approx(0.5)
    assert risk_size_multiplier(0.01, 100.0, 0.5) == 1.0
    assert risk_size_multiplier(0.01, 100.0, 0.0) == 0.0
    strategy = _sizing_strategy()
    c = strategy.config
    full = _size(strategy, size_multiplier=1.0)
    assert float(full) * 200.0 <= c.initial_capital * c.max_equivalent_leverage
    half = _size(strategy, size_multiplier=0.5)
    assert float(half) == pytest.approx(float(full) / 2.0, abs=0.01)


def _live(**kw):
    strategy = DynamicPositionSizingSuperTrend(
        DynamicPositionSizingSuperTrendConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = object()
    strategy._qty = Mock(return_value=_px(1.0))
    return strategy, _Harness(strategy, **kw)


def _hour_bar(*, open_: float = 100.0, high: float = 101.0, low: float = 99.0, close: float = 100.0):
    return SimpleNamespace(bar_type=BAR_TYPE, open=_px(open_), high=_px(high), low=_px(low),
                           close=_px(close))


def test_group_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="long")
    strategy._group_stop = 95.0
    strategy._group_target = 125.0
    strategy._update_signal = lambda bar: (1, 95.0, False, False)
    with harness:
        strategy.on_bar(_hour_bar(low=94.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_hour_bar(low=99.0))  # still long: keep closing
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.on_bar(_hour_bar())  # flat, nothing pending: latch clears
        assert not strategy._exit_pending
    strategy._qty.assert_not_called()


def test_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    strategy._update_signal = lambda bar: (1, 95.0, True, False)
    with harness:
        strategy.on_bar(_hour_bar())
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._qty.assert_not_called()


def test_reversal_opens_only_when_flat_without_pending():
    strategy, harness = _live(side="long")
    strategy._group_stop, strategy._group_target = 90.0, 150.0
    strategy._update_signal = lambda bar: (-1, 102.0, False, True)
    with harness:
        strategy.on_bar(_hour_bar())
        assert harness.calls == [("close", True)]
        strategy._qty.assert_not_called()
        event = SimpleNamespace(instrument_id=INSTRUMENT)
        strategy.on_position_closed(event)  # still long according to portfolio
        strategy._qty.assert_not_called()
        strategy._pending_entry = (_sizing_module.OrderSide.SELL, 100.0, 102.0)
        harness.state["side"] = "flat"
        strategy.on_position_closed(event)
    strategy._qty.assert_called_once_with(100.0, pytest.approx(0.5))
    assert harness.calls[-1][1]["order_side"] == _sizing_module.OrderSide.SELL


def test_restart_rebuilds_group_from_avg_px_open_or_latches():
    strategy, harness = _live(side="long", avg=100.0)
    strategy._update_signal = lambda bar: (1, 96.0, False, False)
    with harness:
        strategy.on_bar(_hour_bar(low=97.0))  # rebuilt stop 96, target 100 + 5 x 4
        assert (strategy._group_stop, strategy._group_target) == (96.0, 120.0)
        assert harness.calls == [] and not strategy._exit_pending
        strategy.on_bar(_hour_bar(low=95.0))  # rebuilt stop triggers the latch
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
    for signal, positions in (((-1, 104.0, False, False), None), ((1, 96.0, False, False), [])):
        orphan, orphan_harness = _live(side="long")
        orphan._update_signal = lambda bar, signal=signal: signal
        if positions is not None:
            orphan_harness.cache.positions_open = lambda **kw: []
        with orphan_harness:
            orphan.on_bar(_hour_bar())
        assert orphan_harness.calls == ["cancel", ("close", True)] and orphan._exit_pending
        orphan._qty.assert_not_called()


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionSizingSuperTrend(DynamicPositionSizingSuperTrendConfig(
            **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionSizingSuperTrend(DynamicPositionSizingSuperTrendConfig(
            **base, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="risk_fraction"):
        DynamicPositionSizingSuperTrend(DynamicPositionSizingSuperTrendConfig(
            **base, risk_fraction=1.5))


if __name__ == "__main__":
    unittest.main()
