import ast
import unittest
from datetime import datetime, timezone
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_sma15_cross_rr_bracket_flip import strategy as module
from strategies.ema_sma15_cross_rr_bracket_flip.strategy import EmaSma15CrossRrBracketFlip, EmaSma15CrossRrBracketFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-sma15-cross-rr-bracket-flip"
CLS = EmaSma15CrossRrBracketFlip


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> EmaSma15CrossRrBracketFlipConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaSma15CrossRrBracketFlipConfig(**values)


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
    # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
    assert config.leverage * config.order_fraction == pytest.approx(0.3, rel=1e-3)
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
    for name in ():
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


def _bar(low=100.0, high=110.0, close=105.0, open_=104.0, bar_type="signal", ts=0):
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


def _nt_bar(*, open_: float, close: float, index: int) -> Bar:
    ts = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 5:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("50.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaSma15CrossRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        EmaSma15CrossRrBracketFlip(config)

    def test_advance_warmup_path(self) -> None:
        config = EmaSma15CrossRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            sma_length=3,
            fast_ema_length=2,
            slow_ema_length=3,
            warmup_days=30,
        )
        strategy = EmaSma15CrossRrBracketFlip(config)
        for idx in range(3):
            strategy._advance(
                _nt_bar(open_=100.0 + idx, close=101.0 + idx, index=idx),
                trade=False,
            )
        long_sig, short_sig, _, _, _ = strategy._advance(
            _nt_bar(open_=104.0, close=105.0, index=4),
            trade=True,
        )
        self.assertFalse(long_sig)
        self.assertFalse(short_sig)

    def test_two_bullish_uses_warmup_prev_ohlc(self) -> None:
        config = EmaSma15CrossRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            sma_length=3,
            fast_ema_length=2,
            slow_ema_length=3,
            warmup_days=30,
        )
        strategy = EmaSma15CrossRrBracketFlip(config)
        strategy._advance(_nt_bar(open_=100.0, close=101.0, index=0), trade=False)
        strategy._advance(_nt_bar(open_=102.0, close=103.0, index=1), trade=False)
        self.assertIsNotNone(strategy._prev_close)
        self.assertGreater(strategy._prev_close, strategy._prev_open)


# --------------------------------------------------------- behaviour


def _signals(strategy, long_sig=False, short_sig=False):
    strategy._advance = lambda bar, trade: (
        long_sig, short_sig, bar.close.as_double(), bar.high.as_double(), bar.low.as_double(),
    )


def test_bracket_stop_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True)
    strategy._vol_stop, strategy._take_profit_price = 95.0, 200.0
    _signals(strategy)
    strategy.on_bar(_bar(low=94.0, high=99.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(low=99.0, high=101.0))  # still long: keep closing
    assert ("close", "TEST", True) in calls
    state.long, state.orders = False, [object()]
    calls.clear()
    _signals(strategy, long_sig=True)
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._qty.assert_not_called()


def test_short_target_hit_closes_reduce_only():
    strategy, calls, _ = _harness(short=True)
    strategy._vol_stop, strategy._take_profit_price = 120.0, 101.0
    _signals(strategy)
    strategy.on_bar(_bar(low=100.0, high=106.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_restart_position_without_recorded_stop_is_closed():
    strategy, calls, _ = _harness(long=True)
    assert strategy._vol_stop == 0.0
    _signals(strategy)
    strategy.on_bar(_bar(low=104.0, high=106.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_no_bracket_hit_keeps_position():
    strategy, calls, _ = _harness(long=True)
    strategy._vol_stop, strategy._take_profit_price = 90.0, 200.0
    _signals(strategy)
    strategy.on_bar(_bar(low=96.0, high=103.0))
    assert calls == []


def test_flat_long_signal_sizes_one_opening_and_records_bracket():
    strategy, calls, _ = _harness()
    _signals(strategy, long_sig=True)
    strategy.on_bar(_bar(low=100.0, close=105.0))
    strategy._qty.assert_called_once_with(105.0)
    orders = _submitted(calls)
    assert len(orders) == 1 and orders[0].order_side == OrderSide.BUY
    assert strategy._vol_stop == 100.0
    assert strategy._take_profit_price == pytest.approx(105.0 + 4.0 * 5.0)


def test_rejected_sizing_records_no_bracket():
    strategy, calls, _ = _harness()
    strategy._qty.return_value = None
    _signals(strategy, short_sig=True)
    strategy.on_bar(_bar())
    assert _submitted(calls) == []
    assert strategy._vol_stop == 0.0


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    _signals(strategy, long_sig=True)
    strategy.on_bar(_bar())
    strategy._qty.assert_not_called()
    assert calls == []


def test_reversal_does_not_open_while_opposite_side_open():
    strategy, calls, _ = _harness(short=True)
    strategy._vol_stop, strategy._take_profit_price = 150.0, 50.0
    _signals(strategy, long_sig=True)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    assert calls == [("close", "TEST", True)]
    strategy._qty.assert_not_called()
    assert strategy._pending_entry[0] == OrderSide.BUY
    strategy.on_order_canceled(object())
    strategy._qty.assert_not_called()


def test_reversal_opens_after_flat_with_no_orders():
    strategy, calls, _ = _harness(short=True, close_fills=True)
    strategy._vol_stop, strategy._take_profit_price = 150.0, 50.0
    _signals(strategy, long_sig=True)
    strategy.on_bar(_bar(low=100.0, high=106.0, close=105.0))
    strategy._qty.assert_called_once_with(105.0)
    assert calls[0] == ("close", "TEST", True)
    assert _submitted(calls)[0].order_side == OrderSide.BUY
    assert strategy._pending_entry is None
    assert strategy._vol_stop == 100.0


def test_stop_drops_pending_flip_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.unsubscribe_bars = lambda bar_type: None
    strategy._pending_entry = (OrderSide.SELL, 1.0, 2.0, 0.5)
    strategy.on_stop()
    assert strategy._pending_entry is None
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
