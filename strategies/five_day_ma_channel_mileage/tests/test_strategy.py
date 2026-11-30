from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.five_day_ma_channel_mileage.strategy import FiveDayMaChannelMileageConfig
from strategies.five_day_ma_channel_mileage.strategy import channel_averages
from strategies.five_day_ma_channel_mileage.strategy import mileage_buy_signal
from strategies.five_day_ma_channel_mileage.strategy import mileage_sell_signal
from strategies.five_day_ma_channel_mileage.strategy import source_signals


class SourceSignalTest(unittest.TestCase):
    def test_source_default_is_constructible_explicitly(self) -> None:
        config = FiveDayMaChannelMileageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            channel_length=5,
            warmup_days=14,
            trade_start_ns=1,
        )
        self.assertEqual(config.channel_length, 5)

    def test_channel_averages_include_current_bar(self) -> None:
        bars = [
            (9.0, 11.0, 8.0, 10.0),
            (10.0, 13.0, 9.0, 12.0),
            (12.0, 14.0, 11.0, 13.0),
        ]
        self.assertEqual(channel_averages(bars, 3), (38.0 / 3.0, 28.0 / 3.0))
        self.assertIsNone(channel_averages(bars, 4))

    def test_buy_pattern_requires_all_three_prior_body_comparisons(self) -> None:
        previous = [
            (9.0, 10.0, 8.0, 9.5),
            (9.5, 10.5, 9.0, 10.0),
            (10.0, 11.0, 9.5, 10.5),
        ]
        current = (11.0, 13.5, 10.5, 13.0)
        self.assertTrue(mileage_buy_signal(current, previous))
        self.assertFalse(mileage_buy_signal((11.0, 15.0, 10.5, 13.0), previous))

    def test_sell_pattern_preserves_source_average_high_requirement(self) -> None:
        previous = [
            (10.0, 10.5, 9.0, 9.5),
            (10.5, 11.0, 9.0, 9.5),
            (11.0, 11.5, 9.0, 9.5),
        ]
        current = (14.0, 14.5, 10.0, 11.5)
        self.assertTrue(mileage_sell_signal(current, previous, average_high=11.0))
        self.assertFalse(mileage_sell_signal(current, previous, average_high=12.0))

    def test_combined_signals_preserve_channel_direction_and_exits(self) -> None:
        previous = [
            (9.0, 10.0, 8.0, 9.5),
            (9.5, 10.5, 9.0, 10.0),
            (10.0, 11.0, 9.5, 10.5),
        ]
        self.assertEqual(
            source_signals(
                (11.0, 13.5, 10.5, 13.0),
                previous,
                average_high=12.0,
                average_low=9.0,
            ),
            (True, False, False, True),
        )
        self.assertEqual(
            source_signals(
                (10.0, 10.5, 7.0, 8.0),
                previous,
                average_high=12.0,
                average_low=9.0,
            )[2:],
            (True, False),
        )


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = FiveDayMaChannelMileageConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            channel_length=strategy["channel_length"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.channel_length)

    def test_strategy_is_discoverable(self) -> None:
        resolved = resolve_strategy(
            "five_day_ma_channel_mileage",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.config_cls, FiveDayMaChannelMileageConfig)



# ============================================================ V3 managed runtime

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import FunctionType as _FunctionType, MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import Mock as _Mock, patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.five_day_ma_channel_mileage import strategy as _module
from strategies.five_day_ma_channel_mileage.strategy import FiveDayMaChannelMileageStrategy as _Strategy
from strategies.five_day_ma_channel_mileage.strategy import FiveDayMaChannelMileageConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "five-day-ma-channel-mileage"
_SIZER = "_qty"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _v3_config(**overrides):
    values = dict(_v3_preset()["strategy"])
    values["instrument_id"] = _InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = _BarType.from_str(values["bar_type"])
    values.update(overrides)
    return _Config(**values)


def test_v3_preset_loads_and_matches_manifest():
    preset = _v3_preset()
    _Strategy(_v3_config())
    strategy = preset["strategy"]
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    assert manifest["slug"] == _SLUG == _module.STRATEGY_SLUG
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = strategy["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == leverage
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == leverage
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    assert strategy["max_equivalent_leverage"] >= leverage * strategy["order_fraction"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _sizing_strategy(**config):
    values = dict(
        instrument_id="TEST-PERP.BINANCE",
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_equivalent_leverage=5.0,
        max_total_exposure_fraction=0.4,
    )
    values.update(config)
    return _NS(
        config=_NS(**values),
        portfolio=object(),
        cache=object(),
        instrument=_NS(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price, **kwargs)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


@_pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_v3_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    quantity = _size(_sizing_strategy(leverage=leverage))
    assert float(quantity) == _pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0), abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    assert event["context"]["target_notional"] == _pytest.approx(30000.0 * leverage)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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
    assert event["strategy_slug"] == _SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Name)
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
    attributes = {node.attr for node in _ast.walk(tree) if isinstance(node, _ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# ------------------------------------------------------------ order-path harness


def _v3_bar(*, low=100.0, high=110.0, close=105.0, open_=None):
    return _NS(
        bar_type="signal",
        open=_NS(as_double=lambda: close if open_ is None else open_),
        low=_NS(as_double=lambda: low),
        high=_NS(as_double=lambda: high),
        close=_NS(as_double=lambda: close),
        volume=_NS(as_double=lambda: 100.0),
        ts_event=10,
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    cfg = dict(_v3_preset()["strategy"])
    cfg.update(instrument_id="TEST", bar_type="signal")
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, multiplier=1.0,
                       make_qty=lambda raw, round_down=True: raw),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=_NS(market=lambda **kw: _NS(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(_Strategy).items():
        if isinstance(value, _FunctionType):
            setattr(strategy, name, _MethodType(value, strategy))
    for name, value in {**_harness_attrs(), **(attrs or {})}.items():
        setattr(strategy, name, value)
    setattr(strategy, _SIZER, _Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long, state.short, state.positions = False, False, []

from collections import deque as _deque


def _harness_attrs():
    return {"_pending_reversal": None, "_exit_pending": False, "_bars": _deque(maxlen=4)}


def _run(strategy, bar, signals=(False, False, False, False), averages=(110.0, 90.0)):
    with _patch.object(_module, "source_signals", return_value=signals), _patch.object(
        _module, "channel_averages", return_value=averages,
    ):
        strategy._process_bar(bar, allow_orders=True)


_LONG = (True, False, False, True)
_SHORT = (False, True, True, False)
_LONG_CLOSE = (False, False, True, False)


def test_v3_order_fraction_maps_legacy_one_eth_at_median_price():
    strategy = _v3_preset()["strategy"]
    notional = strategy["initial_capital"] * strategy["leverage"] * strategy["order_fraction"]
    assert notional == _pytest.approx(1860.175, rel=0.001)  # 1.0 ETH x median daily close


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.05},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness()
    _run(strategy, _v3_bar(low=104.5, high=105.0, close=105.0), _LONG)
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.BUY


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()])
    _run(strategy, _v3_bar(low=104.5, high=105.0, close=105.0), _LONG)
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0)
    _run(strategy, _v3_bar(low=104.5, high=105.0, close=105.0), _LONG)
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_channel_exit_closes_long_reduce_only():
    strategy, calls, _ = _harness(long=True, avg=105.0)
    _run(strategy, _v3_bar(low=100.0, high=105.0, close=100.0), _LONG_CLOSE)
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_opposite_entry_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, avg=105.0)
    _run(strategy, _v3_bar(low=104.5, high=105.0, close=105.0), _LONG)
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the short is open
    assert strategy._pending_reversal == (_OrderSide.BUY, 105.0)
    state.orders = [object()]
    _flatten(state)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.BUY


def test_v3_latch_blocks_entry_signal():
    strategy, calls, _ = _harness()
    strategy._exit_pending = True
    _run(strategy, _v3_bar(low=104.5, high=105.0, close=105.0), _LONG)
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_percent_stop_from_average_fill_latches_until_flat():
    strategy, calls, state = _harness(long=True, avg=100.0)
    _run(strategy, _v3_bar(low=90.01, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    _run(strategy, _v3_bar(low=90.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    _run(strategy, _v3_bar(low=100.0, high=100.0, close=100.0), _LONG)
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_percent_stop_from_average_fill():
    strategy, calls, _ = _harness(short=True, avg=100.0)
    _run(strategy, _v3_bar(low=100.0, high=109.99, close=100.0))
    assert ("close", "TEST", True) not in calls
    _run(strategy, _v3_bar(low=100.0, high=110.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_uses_average_fill_stop_or_fails_closed():
    strategy, calls, _ = _harness(long=True, avg=100.0)
    _run(strategy, _v3_bar(low=89.0, high=100.0, close=100.0), averages=None)  # warming up
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    missing, calls2, _ = _harness(long=True, avg=0.0)
    _run(missing, _v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls2[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert missing._exit_pending is True


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_source_short_pattern_can_never_open():
    # The sell pattern requires close > average_high; its channel gate requires close < average_low.
    previous = [(10.0, 10.5, 9.0, 9.5), (10.5, 11.0, 9.0, 9.5), (11.0, 11.5, 9.0, 9.5)]
    for close in (8.0, 10.0, 11.5, 13.0):
        assert _module.source_signals((14.0, 14.5, 7.0, close), previous, 11.0, 9.0)[1] is False
