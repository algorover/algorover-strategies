import ast
import json
import unittest
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy as NautilusStrategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_trend_precision_tp_sl import strategy as strategy_module
from strategies.dynamic_trend_precision_tp_sl import DynamicTrendPrecisionTpSl
from strategies.dynamic_trend_precision_tp_sl import DynamicTrendPrecisionTpSlConfig
from strategies.dynamic_trend_precision_tp_sl.strategy import _PineEma
from strategies.dynamic_trend_precision_tp_sl.strategy import _PriceBar
from strategies.dynamic_trend_precision_tp_sl.strategy import _evaluate_signal

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Strategy = DynamicTrendPrecisionTpSl
CONFIG_CLS = DynamicTrendPrecisionTpSlConfig
SIZE_METHOD = "_qty"
SLUG = "dynamic-trend-precision-tp-sl"
LEGACY_NOTIONAL = 0.3
STOP_PARAM = "lookback_period"
INVALID = [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"lookback_period": 0},
]


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicTrendPrecisionTpSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            filter_number=1.5,
            ema_trend_period=50,
            lookback_period=20,
        )
        strategy = DynamicTrendPrecisionTpSl(config)
        self.assertEqual(float(strategy.config.filter_number), 1.5)
        self.assertEqual(int(strategy.config.ema_trend_period), 50)
        self.assertEqual(int(strategy.config.lookback_period), 20)

    def test_package_exposes_exactly_one_config_and_strategy(self):
        import strategies.dynamic_trend_precision_tp_sl as package

        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, NautilusStrategy)
        ]
        self.assertEqual(concrete_configs, [DynamicTrendPrecisionTpSlConfig])
        self.assertEqual(concrete_strategies, [DynamicTrendPrecisionTpSl])

    def test_buy_signal_preserves_pine_body_comparisons(self):
        bars = (
            _PriceBar(100.0, 104.5, 99.5, 104.0),
            _PriceBar(104.0, 106.5, 103.5, 106.0),
            _PriceBar(106.0, 111.0, 105.5, 110.0),
        )
        self.assertEqual(_evaluate_signal(bars, 105.0, 5.0), (True, False))
        self.assertEqual(_evaluate_signal(bars, 105.0, 5.5), (False, False))

    def test_sell_signal_preserves_pine_body_comparisons(self):
        bars = (
            _PriceBar(110.0, 110.5, 105.5, 106.0),
            _PriceBar(106.0, 106.5, 103.5, 104.0),
            _PriceBar(104.0, 104.5, 98.5, 99.0),
        )
        self.assertEqual(_evaluate_signal(bars, 105.0, 5.0), (False, True))

    def test_range_ema_uses_sma_seed_then_recursive_updates(self):
        ema = _PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = DynamicTrendPrecisionTpSlConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            filter_number=strategy_data["filter_number"],
            ema_trend_period=strategy_data["ema_trend_period"],
            lookback_period=strategy_data["lookback_period"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days), int(config.ema_trend_period))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dynamic_trend_precision_tp_sl", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicTrendPrecisionTpSl)
        self.assertIs(descriptor.config_cls, DynamicTrendPrecisionTpSlConfig)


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


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close=None):
    close = (high + low) / 2 if close is None else close
    return SimpleNamespace(
        bar_type=BAR,
        open=SimpleNamespace(as_double=lambda: close),
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(monkeypatch, *, long=False, short=False, pending=False, signal=(False, False),
              levels=(None, None, None, None), open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    monkeypatch.setattr(strategy_module, "_evaluate_signal", lambda *a: signal)
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, filter_number=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bars=deque([None, None, None], maxlen=3),
        _highs=deque([110.0], maxlen=20), _lows=deque([90.0], maxlen=20),
        _update_history=lambda bar: (100.0, 1.0),
        _to_price_bar=DynamicTrendPrecisionTpSl._to_price_bar,
        _long_target=levels[0], _long_stop=levels[1],
        _short_target=levels[2], _short_stop=levels[3],
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_average_entry", "_latch_exit", "_is_flat", "_enter_if_needed"):
        setattr(stub, name, MethodType(getattr(DynamicTrendPrecisionTpSl, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed(monkeypatch):
    stub, calls, state = _bar_stub(monkeypatch, short=True, signal=(True, False),
                                   levels=(None, None, 80.0, 120.0))
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    DynamicTrendPrecisionTpSl.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_reversal_not_opened_while_still_exposed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, signal=(False, True),
                               levels=(120.0, 80.0, None, None))
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DynamicTrendPrecisionTpSl.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_structure_stop_latches_reduce_only(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, levels=(120.0, 95.0, None, None))
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(99.0, 94.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_stop is None


def test_levels_rebuilt_when_position_has_none(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, short=True)
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and (stub._short_target, stub._short_stop) == (90.0, 110.0)


def test_net_position_without_strategy_record_is_closed(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, long=True, open_positions=[])
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(monkeypatch):
    stub, calls, _ = _bar_stub(monkeypatch, pending=True, signal=(True, False))
    stub._exit_pending = True
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DynamicTrendPrecisionTpSl.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)
