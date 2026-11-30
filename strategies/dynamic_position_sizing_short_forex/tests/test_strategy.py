import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_position_sizing_short_forex import (
    DynamicPositionSizingShortForex,
    DynamicPositionSizingShortForexConfig,
)
from strategies.dynamic_position_sizing_short_forex import strategy as _sizing_module
from strategies.dynamic_position_sizing_short_forex.strategy import (
    risk_size_multiplier,
    short_stop_hit,
)
from strategies.dynamic_position_sizing_short_forex.strategy import short_exit_triggered


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicPositionSizingShortForexConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_duration_bars=7,
            price_drop_pct=30.0,
            risk_per_trade_pct=2.0,
            stop_loss_pct=2.0,
            take_profit_pct=30.0,
        )
        strategy = DynamicPositionSizingShortForex(config)
        self.assertEqual(strategy.config.short_duration_bars, 7)
        self.assertEqual(strategy.config.risk_per_trade_pct, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = DynamicPositionSizingShortForexConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertGreater(config.stop_loss_pct, 0.0)
        self.assertGreater(config.risk_per_trade_pct, 0.0)

    def test_short_exit_thresholds_and_duration(self):
        common = {
            "entry_price": 100.0,
            "exit_bar_index": 7,
            "price_drop_pct": 30.0,
            "stop_loss_pct": 2.0,
            "take_profit_pct": 30.0,
        }
        self.assertFalse(short_exit_triggered(close=100.0, bar_index=6, **common))
        self.assertTrue(short_exit_triggered(close=100.0, bar_index=7, **common))
        self.assertTrue(short_exit_triggered(close=102.0, bar_index=1, **common))
        self.assertTrue(short_exit_triggered(close=70.0, bar_index=1, **common))

    def test_source_risk_sizing_maps_to_bounded_multiplier(self):
        # Source: 100000 x 2% / (50000 x 2%) = 2 units = 1.0 x equity notional.
        self.assertEqual(risk_size_multiplier(2.0, 2.0), 1.0)
        self.assertEqual(risk_size_multiplier(1.0, 4.0), 0.25)
        self.assertEqual(risk_size_multiplier(5.0, 2.0), 1.0)

    def test_source_parameter_bounds(self):
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "price_drop_pct"):
            DynamicPositionSizingShortForex(
                DynamicPositionSizingShortForexConfig(**base, price_drop_pct=101.0),
            )
        with self.assertRaisesRegex(ValueError, "risk_per_trade_pct"):
            DynamicPositionSizingShortForex(
                DynamicPositionSizingShortForexConfig(**base, risk_per_trade_pct=0.05),
            )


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
        result = DynamicPositionSizingShortForex._qty(strategy, 100.0, **kwargs)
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
    assert event["strategy_slug"] == "dynamic-position-sizing-short-forex"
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


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def test_risk_multiplier_scales_order_and_maximum_stays_inside_cap(capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    full = _size(strategy, size_multiplier=risk_size_multiplier(2.0, 2.0))
    assert float(full) * 200.0 <= c.initial_capital * c.max_equivalent_leverage
    quarter = _size(strategy, size_multiplier=risk_size_multiplier(1.0, 4.0))
    assert float(quarter) == pytest.approx(float(full) / 4.0, abs=0.01)


def test_short_stop_uses_entry_and_fails_closed():
    assert not short_stop_hit(101.99, 100.0, 2.0)
    assert short_stop_hit(102.0, 100.0, 2.0)
    assert short_stop_hit(50.0, None, 2.0)


def _live(**kw):
    strategy = DynamicPositionSizingShortForex(
        DynamicPositionSizingShortForexConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = object()
    strategy._qty = Mock(return_value=_px(1.0))
    return strategy, _Harness(strategy, **kw)


def _daily_bar(close: float):
    return SimpleNamespace(bar_type=BAR_TYPE, close=_px(close))


def test_entry_is_short_and_sized_with_risk_multiplier():
    strategy, harness = _live(side="flat")
    with harness:
        strategy.on_bar(_daily_bar(100.0))
    strategy._qty.assert_called_once_with(100.0, 1.0)
    assert harness.calls[-1][0] == "submit"
    assert harness.calls[-1][1]["order_side"] == _sizing_module.OrderSide.SELL


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="short", avg=100.0)
    strategy._entry_price = 100.0
    strategy._exit_bar_index = 99
    with harness:
        strategy.on_bar(_daily_bar(103.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_daily_bar(99.0))  # still short, recovered: keep closing
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.on_bar(_daily_bar(99.0))  # flat and nothing pending: clear, no entry
        assert not strategy._exit_pending
    strategy._qty.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    with harness:
        strategy.on_bar(_daily_bar(100.0))
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._qty.assert_not_called()


def test_missing_entry_reference_falls_back_to_actual_fill():
    strategy, harness = _live(side="short", avg=100.0)
    with harness:
        strategy.on_bar(_daily_bar(101.0))
        assert harness.calls == []
        strategy.on_bar(_daily_bar(102.5))
        assert harness.calls == ["cancel", ("close", True)]


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionSizingShortForex(DynamicPositionSizingShortForexConfig(
            **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionSizingShortForex(DynamicPositionSizingShortForexConfig(
            **base, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DynamicPositionSizingShortForex(DynamicPositionSizingShortForexConfig(
            **base, stop_loss_pct=0.01))


if __name__ == "__main__":
    unittest.main()
