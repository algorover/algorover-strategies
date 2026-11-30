from __future__ import annotations

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_sma_crossover_bull_market_support_band import strategy as module
from strategies.ema_sma_crossover_bull_market_support_band.strategy import EmaSmaCrossoverBullMarketSupportBandStrategy, EmaSmaCrossoverBullMarketSupportBandConfig

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_sma_crossover_bull_market_support_band import EmaSmaCrossoverBullMarketSupportBandConfig
from strategies.ema_sma_crossover_bull_market_support_band import EmaSmaCrossoverBullMarketSupportBandStrategy
from strategies.ema_sma_crossover_bull_market_support_band.strategy import SourceEma
from strategies.ema_sma_crossover_bull_market_support_band.strategy import SourceSma
from strategies.ema_sma_crossover_bull_market_support_band.strategy import confirmed_direction
from strategies.ema_sma_crossover_bull_market_support_band.strategy import crossover_direction


PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-sma-crossover-bull-market-support-band"
CLS = EmaSmaCrossoverBullMarketSupportBandStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> EmaSmaCrossoverBullMarketSupportBandConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaSmaCrossoverBullMarketSupportBandConfig(**values)


def test_recommended_preset_is_loadable_and_consistent():
    preset = _preset()
    config = _config_from_preset()
    CLS(config)
    market = preset["backtest"]["markets"][0]
    venue = preset["backtest"]["venues"][market["venue"]]
    assert str(config.instrument_id) == market["instrument_id"]
    assert str(config.bar_type) == market["bar_type"]
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity", "entry_quantity"):
        assert legacy not in preset["strategy"]
    assert config.initial_capital == venue["starting_balance"]
    assert config.leverage == venue["default_leverage"]
    # Legacy fixed 1.0 HYPE at the 2026-05-22..08-19 median close 61.133 on 1000 x 1.
    assert config.leverage * config.order_fraction == pytest.approx(0.06113, rel=1e-3)
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0
    assert config.max_equivalent_leverage >= config.leverage


def test_manifest_declarations_match_preset():
    manifest = _manifest()
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert list(definitions) == list(preset["strategy"])
    for item in definitions.values():
        assert set(item) <= {"name", "path", "role", "value_source", "editable", "value_type",
                              "unit", "constraints", "description"}
        assert item["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private"
    assert envelope["editable"] is False
    for name in ('stop_loss_pct',):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = preset["strategy"]["leverage"]
    assert profile["default_leverage"] == leverage
    assert profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["benchmark_directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == leverage
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"leverage": 0.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.05},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(_preset()["strategy"])
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction
    )


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# --------------------------------------------------------- order-path harness


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _sbar(low=100.0, high=110.0, close=105.0, open_=104.0, bar_type="signal", ts=0):
    return SimpleNamespace(
        bar_type=bar_type, low=_num(low), high=_num(high), close=_num(close), open=_num(open_),
        ts_event=ts,
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), close_fills=False, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, avg=avg, orders=list(open_orders))

    def close_all(ident, reduce_only=False):
        calls.append(("close", ident, reduce_only))
        if close_fills:
            state.long = state.short = False
            strategy.on_position_closed(object())

    values = dict(_preset()["strategy"])
    values.update(instrument_id="TEST", bar_type="signal")
    values.update(config)
    real = CLS(_config_from_preset())
    strategy = SimpleNamespace(**vars(real))
    vars(strategy).update(
        config=SimpleNamespace(**values),
        id="strategy",
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=_num(3.0))]
                if (state.long or state.short) else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
            bracket=lambda **kw: SimpleNamespace(kind="bracket", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        submit_order_list=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=close_all,
        log=SimpleNamespace(warning=lambda *a, **k: None, error=lambda *a, **k: None,
                            info=lambda *a, **k: None),
    )
    for attr in ("signal_bar_type", "base_bar_type"):
        if attr in vars(strategy):
            setattr(strategy, attr, "signal")
    for klass in reversed(CLS.__mro__):
        if klass.__module__ != module.__name__:
            continue
        for name, value in vars(klass).items():
            if isinstance(value, FunctionType) and name not in ("__init__",):
                setattr(strategy, name, MethodType(value, strategy))
    strategy._qty = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


# ---------------------------------------------------- original signal tests

class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = EmaSmaCrossoverBullMarketSupportBandConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sma_period=20,
            ema_period=21,
        )
        self.assertEqual(config.sma_period, 20)
        self.assertEqual(config.ema_period, 21)

    def test_sma_tracks_current_and_previous_full_windows(self) -> None:
        sma = SourceSma(3)
        for value in (1.0, 2.0, 3.0):
            sma.update(value)
        self.assertTrue(sma.initialized)
        self.assertEqual(sma.value, 2.0)
        self.assertIsNone(sma.previous)
        sma.update(6.0)
        self.assertEqual(sma.previous, 2.0)
        self.assertEqual(sma.value, 11.0 / 3.0)

    def test_ema_uses_source_seed_and_multiplier(self) -> None:
        ema = SourceEma(3)
        ema.update(10.0)
        ema.update(12.0)
        ema.update(14.0)
        self.assertTrue(ema.initialized)
        self.assertEqual(ema.previous, 11.0)
        self.assertEqual(ema.value, 12.5)

    def test_cross_direction_uses_ema_against_sma(self) -> None:
        self.assertEqual(
            crossover_direction(
                previous_sma=10.0,
                previous_ema=10.0,
                current_sma=10.0,
                current_ema=11.0,
            ),
            1,
        )
        self.assertEqual(
            crossover_direction(
                previous_sma=10.0,
                previous_ema=10.0,
                current_sma=10.0,
                current_ema=9.0,
            ),
            -1,
        )

    def test_confirmation_preserves_close_direction_filter(self) -> None:
        self.assertEqual(
            confirmed_direction(
                cross_direction=1,
                previous_close=100.0,
                current_close=101.0,
            ),
            1,
        )
        self.assertEqual(
            confirmed_direction(
                cross_direction=1,
                previous_close=100.0,
                current_close=99.0,
            ),
            0,
        )
        self.assertEqual(
            confirmed_direction(
                cross_direction=-1,
                previous_close=100.0,
                current_close=99.0,
            ),
            -1,
        )


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = EmaSmaCrossoverBullMarketSupportBandConfig(**strategy)
        self.assertEqual(config.sma_period, 15)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        self.assertGreaterEqual(config.warmup_days, max(config.sma_period, config.ema_period))
        self.assertGreater(payload["backtest"]["venues"]["BINANCE"]["starting_balance"], 0)

    def test_package_exports_and_discovery(self) -> None:
        descriptor = resolve_strategy(
            "ema_sma_crossover_bull_market_support_band",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, EmaSmaCrossoverBullMarketSupportBandConfig)
        self.assertIs(descriptor.strategy_cls, EmaSmaCrossoverBullMarketSupportBandStrategy)


# --------------------------------------------------------- behaviour


def _cross(strategy, direction, confirmed, close=100.0):
    def process(bar, *, allow_orders):
        if allow_orders and direction:
            strategy._apply_cross(cross_direction=direction, confirmed=confirmed, close=close)
    strategy._process_bar = process


def test_confirmed_flat_cross_sizes_one_entry():
    strategy, calls, _ = _harness()
    _cross(strategy, 1, True, close=60.0)
    strategy.on_bar(_sbar(ts=5))
    strategy._qty.assert_called_once_with(60.0)
    (order,) = _submitted(calls)
    assert order.order_side == OrderSide.BUY and order.quantity == 3.0


def test_trade_start_gate_blocks_orders():
    strategy, calls, _ = _harness(trade_start_ns=10)
    _cross(strategy, 1, True)
    strategy.on_bar(_sbar(ts=5))
    assert calls == []


def test_unconfirmed_cross_closes_opposite_reduce_only():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _cross(strategy, 1, False)
    strategy.on_bar(_sbar(low=99.0, high=101.0, ts=5))
    assert calls == [("close", "TEST", True)]
    strategy._qty.assert_not_called()


def test_reversal_does_not_open_while_opposite_side_open():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _cross(strategy, 1, True, close=101.0)
    strategy.on_bar(_sbar(low=99.0, high=102.0, ts=5))
    assert calls == [("close", "TEST", True)]
    strategy._qty.assert_not_called()
    assert strategy._pending_entry == (1, 101.0)
    strategy.on_order_canceled(object())
    strategy._qty.assert_not_called()


def test_reversal_opens_single_size_after_flat():
    strategy, calls, _ = _harness(short=True, avg=100.0, close_fills=True)
    _cross(strategy, 1, True, close=101.0)
    strategy.on_bar(_sbar(low=99.0, high=102.0, ts=5))
    strategy._qty.assert_called_once_with(101.0)
    assert calls[0] == ("close", "TEST", True)
    (order,) = _submitted(calls)
    assert order.order_side == OrderSide.BUY and order.quantity == 3.0


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    _cross(strategy, -1, True)
    strategy.on_bar(_sbar(ts=5))
    strategy._qty.assert_not_called()


def test_fill_stop_latches_until_flat_and_blocks_entries():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _cross(strategy, -1, True)
    strategy.on_bar(_sbar(low=90.0, high=100.0, ts=5))  # 10% below 100
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    state.long = False
    calls.clear()
    strategy.on_bar(_sbar(ts=6))
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is False
    strategy._qty.assert_not_called()


def test_short_stop_not_hit_just_below_threshold():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _cross(strategy, 0, False)
    strategy.on_bar(_sbar(low=100.0, high=109.99, ts=5))
    assert calls == []


def test_restart_stop_rebuilt_from_average_fill():
    strategy, calls, _ = _harness(short=True, avg=50.0)
    _cross(strategy, 0, False)
    strategy.on_bar(_sbar(low=50.0, high=55.0, ts=5))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_stop_drops_pending_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.unsubscribe_bars = lambda bar_type: None
    strategy._pending_entry = (-1, 1.0)
    strategy.on_stop()
    assert strategy._pending_entry is None
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
