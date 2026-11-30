from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import full_crypto_swing_alma_cross_macd as strategy_package
from strategies.full_crypto_swing_alma_cross_macd.strategy import FullCryptoSwingAlmaCrossMacdConfig
from strategies.full_crypto_swing_alma_cross_macd.strategy import _Alma
from strategies.full_crypto_swing_alma_cross_macd.strategy import alma_cross_signal
from strategies.full_crypto_swing_alma_cross_macd.strategy import protective_exit_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_alma_crossover_and_rising_histogram(self) -> None:
        self.assertEqual(alma_cross_signal(9.0, 10.0, 11.0, 10.0, 0.2, 0.1), "ENTER_LONG")
        self.assertIsNone(alma_cross_signal(9.0, 10.0, 11.0, 10.0, 0.1, 0.2))
        self.assertIsNone(alma_cross_signal(11.0, 10.0, 12.0, 10.0, 0.2, 0.1))

    def test_short_requires_alma_crossunder_and_falling_histogram(self) -> None:
        self.assertEqual(alma_cross_signal(11.0, 10.0, 9.0, 10.0, -0.2, -0.1), "ENTER_SHORT")
        self.assertIsNone(alma_cross_signal(11.0, 10.0, 9.0, 10.0, -0.1, -0.2))

    def test_histogram_direction_does_not_require_zero_cross(self) -> None:
        self.assertEqual(alma_cross_signal(9.0, 10.0, 11.0, 10.0, -0.1, -0.2), "ENTER_LONG")
        self.assertEqual(alma_cross_signal(11.0, 10.0, 9.0, 10.0, 0.1, 0.2), "ENTER_SHORT")

    def test_asymmetric_protective_distances_match_source_defaults(self) -> None:
        defaults = (2.0, 0.2, 0.05, 1.0)
        self.assertEqual(
            protective_exit_signal("LONG", 100.0, 100.0, 120.0, 79.0, *defaults),
            "EXIT_LONG_STOP",
        )
        self.assertEqual(
            protective_exit_signal("LONG", 100.0, 100.0, 301.0, 90.0, *defaults),
            "EXIT_LONG_TARGET",
        )
        self.assertEqual(
            protective_exit_signal("SHORT", 100.0, 100.0, 120.0, 94.0, *defaults),
            "EXIT_SHORT_TARGET",
        )
        self.assertEqual(
            protective_exit_signal("SHORT", 100.0, 100.0, 201.0, 99.0, *defaults),
            "EXIT_SHORT_STOP",
        )

    def test_alma_uses_newest_weight_at_configured_offset(self) -> None:
        average = _Alma(3, 1.0, 6.0)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertFalse(average.initialized)
        average.update_raw(10.0)
        self.assertTrue(average.initialized)
        self.assertGreater(average.value, 9.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = FullCryptoSwingAlmaCrossMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_alma_length=20,
            slow_alma_length=40,
            alma_offset=0.9,
            alma_sigma=5.0,
            macd_fast_length=6,
            macd_slow_length=25,
            macd_signal_length=9,
            take_profit_long=2.0,
            stop_loss_long=0.2,
            take_profit_short=0.05,
            stop_loss_short=1.0,
            use_heikin_ashi=False,
            order_fraction=0.128638,
            warmup_days=3,
        )
        self.assertEqual((config.fast_alma_length, config.slow_alma_length), (20, 40))
        self.assertEqual((config.macd_fast_length, config.macd_slow_length, config.macd_signal_length), (6, 25, 9))
        self.assertEqual(
            (config.take_profit_long, config.stop_loss_long, config.take_profit_short, config.stop_loss_short),
            (2.0, 0.2, 0.05, 1.0),
        )
        self.assertFalse(config.use_heikin_ashi)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = FullCryptoSwingAlmaCrossMacdConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_alma_length, config.slow_alma_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_alma_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "full_crypto_swing_alma_cross_macd", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "FullCryptoSwingAlmaCrossMacd")
        self.assertEqual(descriptor.config_cls.__name__, "FullCryptoSwingAlmaCrossMacdConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["FullCryptoSwingAlmaCrossMacd", "FullCryptoSwingAlmaCrossMacdConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "full-crypto-swing-alma-cross-macd")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()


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

from strategies.full_crypto_swing_alma_cross_macd import strategy as _module
from strategies.full_crypto_swing_alma_cross_macd.strategy import FullCryptoSwingAlmaCrossMacd as _Strategy
from strategies.full_crypto_swing_alma_cross_macd.strategy import FullCryptoSwingAlmaCrossMacdConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "full-crypto-swing-alma-cross-macd"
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
    for legacy in ("notional_fraction", "quantity", "trade_size", "trade_quantity"):
        assert legacy not in strategy
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_pct', 'stop_loss_long', 'stop_loss_short'):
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


@_pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
        {"leverage": 0.5},
        {"stop_loss_pct": 100.0},
        {"stop_loss_pct": 0.05},
        {"stop_loss_long": 0.0005},
        {"stop_loss_short": 0.0001},
    ],
)
def test_v3_invalid_managed_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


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


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_Strategy, _SIZER)(strategy, price)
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
    )


def _harness(*, long=False, short=False, qty=1.0, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    positions = []
    if long or short:
        positions.append(_NS(quantity=qty, is_long=long, is_short=short, avg_px_open=avg))
    state = _NS(long=long, short=short, positions=positions, orders=list(open_orders))
    defaults = _v3_config()
    cfg = {field: getattr(defaults, field) for field in _Config.__struct_fields__}
    cfg.update(instrument_id="TEST", bar_type="signal")
    cfg.update(config)
    strategy = _NS(
        config=_NS(**cfg),
        id="strategy",
        signal_bar_type="signal",
        instrument=_NS(make_price=lambda value: value, make_qty=lambda value, round_down=False: value,
                       multiplier=1.0),
        portfolio=_NS(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=_NS(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
            order=lambda ident: None,
        ),
        order_factory=_NS(
            market=lambda **kw: _NS(kind="market", is_closed=False, **kw),
            stop_market=lambda **kw: _NS(kind="stop", is_closed=False, **kw),
            limit=lambda **kw: _NS(kind="limit", is_closed=False, **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        log=_NS(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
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


def _harness_attrs():
    return {"_pending_reversal": None, "_exit_pending": False, "entry_price": None, "_process_bar": lambda *args, **kwargs: None}


def _long_signal():
    return {"_process_bar": lambda *args, **kwargs: "ENTER_LONG"}


def _short_signal():
    return {"_process_bar": lambda *args, **kwargs: "ENTER_SHORT"}


def test_v3_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == _OrderSide.SELL


def test_v3_pending_order_blocks_opening():
    strategy, calls, _ = _harness(open_orders=[object()], attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_same_side_signal_keeps_existing_position():
    strategy, calls, _ = _harness(long=True, avg=105.0, attrs=_long_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == [] and ("close", "TEST", True) not in calls


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(long=True, avg=105.0, attrs=_short_signal())
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert ("close", "TEST", True) in calls
    getattr(strategy, _SIZER).assert_not_called()  # never sized while the long is open
    assert strategy._pending_reversal == (_OrderSide.SELL, 105.0)
    state.orders = [object()]
    _flatten(state)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    state.orders = []
    strategy.on_order_canceled(object())
    getattr(strategy, _SIZER).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == _OrderSide.SELL


def test_v3_latch_blocks_entry_and_pending_reversal():
    strategy, calls, state = _harness(open_orders=[object()], attrs=_long_signal())
    strategy._exit_pending = True
    strategy.on_bar(_v3_bar(low=104.5, high=105.0, close=105.0))
    assert strategy._exit_pending is True  # an order is still working
    strategy._pending_reversal = (_OrderSide.BUY, 105.0)
    strategy.on_position_closed(object())
    getattr(strategy, _SIZER).assert_not_called()
    assert _submitted(calls) == []


def test_v3_percent_stop_from_average_fill_latches_until_flat():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, state = _harness(long=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=100.0 - pct + 0.01, high=100.0, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=100.0 - pct, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy._process_bar = _short_signal()["_process_bar"]
    strategy.on_bar(_v3_bar(low=100.0, high=100.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    _flatten(state)
    strategy.on_position_closed(object())
    assert strategy._exit_pending is False
    getattr(strategy, _SIZER).assert_not_called()


def test_v3_short_percent_stop_uses_bar_high():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, _ = _harness(short=True, avg=100.0)
    strategy.on_bar(_v3_bar(low=99.0, high=100.0 + pct - 0.01, close=100.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=99.0, high=100.0 + pct, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_restart_position_uses_average_fill_stop_or_fails_closed():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    strategy, calls, _ = _harness(short=True, avg=100.0)  # no strategy-local state after restart
    strategy.on_bar(_v3_bar(low=100.0, high=100.0 + pct + 1.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    strategy, calls, _ = _harness(long=True, avg=0.0)
    strategy.on_bar(_v3_bar(low=100.0, high=101.0, close=100.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_stop_drops_stale_reversal_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy._pending_reversal = (_OrderSide.SELL, 100.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


def test_v3_source_stop_uses_restart_average_fill_and_latches():
    strategy, calls, _ = _harness(long=True, avg=100.0, attrs={"_process_bar": lambda *a, **k: ""})
    strategy.on_bar(_v3_bar(low=95.0, high=101.0, close=100.0))
    assert strategy.entry_price == 100.0 and ("close", "TEST", True) not in calls
    # long stop = entry - close x 0.2 = 100 - 92 x 0.2 = 81.6; the 10% percent stop fires first at 90
    strategy.on_bar(_v3_bar(low=90.5, high=95.0, close=92.0))
    assert ("close", "TEST", True) not in calls
    strategy.on_bar(_v3_bar(low=90.0, high=95.0, close=92.0))
    assert calls[-2:] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_v3_source_target_closes_reduce_only_without_latch():
    strategy, calls, _ = _harness(short=True, avg=100.0, attrs={"_process_bar": lambda *a, **k: "", "entry_price": 100.0})
    strategy.on_bar(_v3_bar(low=94.0, high=99.0, close=96.0))  # short target = 100 - 96 x 0.05 = 95.2
    assert ("close", "TEST", True) in calls and strategy._exit_pending is False
    assert strategy.entry_price is None
