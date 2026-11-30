from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_mean_reversion_breakout_strategy import __all__
from strategies.rsi_mean_reversion_breakout_strategy.strategy import MeanReversionSetupDetector
from strategies.rsi_mean_reversion_breakout_strategy.strategy import RsiMeanReversionBreakoutConfig


class MeanReversionSetupDetectorTest(unittest.TestCase):
    def test_source_defaults_require_all_three_entry_conditions(self) -> None:
        detector = MeanReversionSetupDetector()
        for index in range(9):
            signal = detector.update(101.0 + index, 100.0 + index, 100.8 + index)
            self.assertFalse(signal.is_setup)

        signal = detector.update(112.0, 99.0, 109.0)
        self.assertTrue(signal.is_setup)
        self.assertEqual(signal.entry_trigger, 112.01)
        self.assertEqual(signal.initial_stop, 99.0)

    def test_rejects_close_below_upper_quartile(self) -> None:
        detector = MeanReversionSetupDetector(lookback=3)
        detector.update(101.0, 100.0, 100.9)
        detector.update(102.0, 101.0, 101.9)
        signal = detector.update(110.0, 99.0, 105.0)
        self.assertFalse(signal.is_setup)

    def test_zero_range_matches_pine_na_comparison(self) -> None:
        detector = MeanReversionSetupDetector(lookback=1)
        signal = detector.update(100.0, 100.0, 100.0)
        self.assertFalse(signal.is_setup)

    def test_reset_requires_a_fresh_warmup(self) -> None:
        detector = MeanReversionSetupDetector(lookback=2)
        detector.update(101.0, 100.0, 100.9)
        self.assertTrue(detector.update(103.0, 99.0, 102.5).is_setup)
        detector.reset()
        self.assertFalse(detector.update(103.0, 99.0, 102.5).is_setup)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiMeanReversionBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback, 10)
        self.assertEqual(float(config.close_threshold), 0.75)
        self.assertEqual(float(config.tick_size), 0.01)
        self.assertEqual(float(config.order_fraction), 0.001860175)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy = defaults["strategy"]
        market = defaults["backtest"]["markets"][0]
        config = RsiMeanReversionBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            lookback=strategy["lookback"],
            close_threshold=strategy["close_threshold"],
            tick_size=strategy["tick_size"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.lookback)
        self.assertTrue(marketplace["version"])

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.rsi_mean_reversion_breakout_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "rsi_mean_reversion_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_mean_reversion_breakout_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiMeanReversionBreakout
_CFG = _module.RsiMeanReversionBreakoutConfig
_SLUG = "rsi-mean-reversion-breakout-strategy"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.01860175
_STOP_PARAMS = []
_INVALID = [{'order_fraction': 0.005}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


from algorover_backtest_core.order_sizing import OrderSizingError as _OrderSizingError  # noqa: E402,F401
from strategies.rsi_mean_reversion_breakout_strategy.strategy import MeanReversionSetup as _Setup  # noqa: E402


def _stub(*, long=False, position_qty=2.5, stop_loss=None, setup=None, sized=0.9, bad_price=False, entry=None):
    calls = []
    state = {"long": long}
    cfg = _config()

    def make_price(v):
        if bad_price:
            raise ValueError("precision")
        return v

    def stop_market(**kw):
        order = _NS(is_open=True, **kw)
        calls.append(("stop_market", kw["order_side"], kw["quantity"], kw["trigger_price"], kw["reduce_only"]))
        return order

    stub = _NS(
        id="S-1", config=_NS(**{**{k: getattr(cfg, k) for k in cfg.__struct_fields__}, "instrument_id": _INSTRUMENT}),
        instrument=_NS(make_qty=lambda v, round_down=False: v, make_price=make_price),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: [_NS(quantity=position_qty)] if state["long"] else []),
        detector=_NS(update=lambda h, l, c: setup or _Setup(False, None, None)),
        order_factory=_NS(stop_market=stop_market),
        submit_order=lambda o: calls.append(("submit", o.order_side, o.reduce_only)),
        cancel_order=lambda o: calls.append(("cancel_order", o.order_side)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        log=_NS(warning=lambda m: None),
        _entry_order=entry, _stop_order=None, _stop_loss=stop_loss,
    )
    for name in ("_process_bar", "_replace_entry_order", "_replace_stop_order", "_cancel_if_open"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._qty = lambda price: calls.append(("size", price)) or sized
    return stub, calls, state


def test_v3_setup_submits_sized_stop_market_entry_and_replaces_old_one():
    old = _NS(is_open=True, order_side=_Side.BUY)
    stub, calls, _ = _stub(setup=_Setup(True, 105.0, 95.0), entry=old)
    stub._process_bar(_market_bar(), allow_orders=True)
    assert calls == [("cancel_order", _Side.BUY), ("size", 105.0),
                     ("stop_market", _Side.BUY, 0.9, 105.0, False), ("submit", _Side.BUY, False)]
    assert stub._stop_loss == 95.0


def test_v3_rejected_sizing_places_no_entry():
    stub, calls, _ = _stub(setup=_Setup(True, 105.0, 95.0), sized=None)
    stub._process_bar(_market_bar(), allow_orders=True)
    assert calls == [("size", 105.0)] and stub._entry_order is None


def test_v3_long_cancels_entry_and_stop_covers_actual_position_reduce_only():
    entry = _NS(is_open=True, order_side=_Side.BUY)
    stub, calls, _ = _stub(long=True, stop_loss=95.0, entry=entry)
    stub._process_bar(_market_bar(low=97.0), allow_orders=True)
    assert calls == [("cancel_order", _Side.BUY), ("stop_market", _Side.SELL, 2.5, 97.0, True),
                     ("submit", _Side.SELL, True)]
    assert not [c for c in calls if c[0] == "size"]


def test_v3_restart_without_stop_level_rebuilds_stop_at_bar_low():
    stub, calls, _ = _stub(long=True, stop_loss=None)
    stub._process_bar(_market_bar(low=98.0), allow_orders=True)
    assert calls == [("stop_market", _Side.SELL, 2.5, 98.0, True), ("submit", _Side.SELL, True)]


def test_v3_unbuildable_stop_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop_loss=95.0, bad_price=True)
    stub._process_bar(_market_bar(low=97.0), allow_orders=True)
    assert calls == [("close", _INSTRUMENT, True)]


def test_v3_fixed_quantity_mapping_meets_venue_minimum():
    cfg = _preset()["strategy"]
    per_order = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"]
    assert per_order == _pytest.approx(1860.175)
    assert per_order >= 20.0  # Binance ETHUSDT perpetual min_notional


if __name__ == "__main__":
    unittest.main()
