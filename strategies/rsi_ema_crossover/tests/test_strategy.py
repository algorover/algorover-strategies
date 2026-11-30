import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ema_crossover import RsiEmaCrossoverStrategy
from strategies.rsi_ema_crossover import RsiEmaCrossoverStrategyConfig
from strategies.rsi_ema_crossover.strategy import source_signals
from strategies.rsi_ema_crossover.strategy import update_ema


class RsiEmaCrossoverStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.rsi_ema_crossover", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["RsiEmaCrossoverStrategy", "RsiEmaCrossoverStrategyConfig"],
        )
        self.assertTrue(issubclass(RsiEmaCrossoverStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiEmaCrossoverStrategy, Strategy))
        descriptor = resolve_strategy(
            "rsi_ema_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiEmaCrossoverStrategy)
        self.assertIs(descriptor.config_cls, RsiEmaCrossoverStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = RsiEmaCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=26,
            rsi_oversold_level=30.0,
            rsi_overbought_level=70.0,
            rsi_medium_level=42.0,
            ema_fast_period=17,
            ema_medium_period=35,
            ema_slow_period=142,
            warmup_days=6,
        )
        self.assertIsInstance(RsiEmaCrossoverStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiEmaCrossoverStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.rsi_oversold_level, config.rsi_medium_level)
        self.assertLess(config.rsi_medium_level, config.rsi_overbought_level)
        self.assertLess(config.ema_fast_period, config.ema_medium_period)
        self.assertLess(config.ema_medium_period, config.ema_slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_slow_period)

    def test_entry_matches_source_level_gate_without_cross_requirement(self) -> None:
        entry, exit_signal = source_signals(
            close=110.0,
            ema_fast=105.0,
            ema_medium=103.0,
            ema_slow=100.0,
            previous_rsi=50.0,
            current_rsi=50.0,
            rsi_medium_level=42.0,
            rsi_overbought_level=70.0,
            previous_fast_minus_medium=1.0,
        )
        self.assertTrue(entry)
        self.assertFalse(exit_signal)

    def test_entry_uses_strict_price_and_overbought_bounds(self) -> None:
        common = {
            "ema_fast": 105.0,
            "ema_medium": 103.0,
            "ema_slow": 100.0,
            "previous_rsi": 50.0,
            "rsi_medium_level": 42.0,
            "rsi_overbought_level": 70.0,
            "previous_fast_minus_medium": 1.0,
        }
        self.assertFalse(source_signals(close=105.0, current_rsi=50.0, **common)[0])
        self.assertFalse(source_signals(close=110.0, current_rsi=70.0, **common)[0])

    def test_exit_preserves_both_crossunder_directions(self) -> None:
        common = {
            "close": 90.0,
            "ema_fast": 99.0,
            "ema_medium": 100.0,
            "ema_slow": 101.0,
            "rsi_medium_level": 42.0,
            "rsi_overbought_level": 70.0,
        }
        self.assertTrue(
            source_signals(
                previous_rsi=50.0,
                current_rsi=50.0,
                previous_fast_minus_medium=1.0,
                **common,
            )[1]
        )
        self.assertTrue(
            source_signals(
                previous_rsi=42.0,
                current_rsi=41.0,
                previous_fast_minus_medium=-1.0,
                **common,
            )[1]
        )

    def test_ema_formula_matches_source(self) -> None:
        self.assertEqual(update_ema(None, 100.0, 17), 100.0)
        self.assertAlmostEqual(update_ema(100.0, 118.0, 17), 102.0)

    def test_marketplace_version_is_semver(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        parts = marketplace["version"].split(".")
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(part.isdigit() for part in parts))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_ema_crossover import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiEmaCrossoverStrategy
_CFG = _module.RsiEmaCrossoverStrategyConfig
_SLUG = "rsi-ema-crossover"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.006113
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{'order_fraction': 0.01}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}]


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


def _stub(*, long=False, pending=False, avg=100.0, signals=(False, False), ready=True):
    calls = []
    state = {"long": long, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, rsi=_NS(initialized=ready),
        portfolio=_NS(is_net_long=lambda i: state["long"]),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["long"] and avg is not None else [])),
        _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only, tags=None: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_average_entry", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_signal_state = lambda bar: signals
    stub._enter_long = lambda price: calls.append(("enter", price))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_entry_from_flat_and_signal_exit_is_reduce_only():
    stub, calls, _ = _stub(signals=(True, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, signals=(True, True))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)]
    stub, calls, _ = _stub(long=True, signals=(True, False))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_percent_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, signals=(True, False))
    _CLS.on_bar(stub, _market_bar(low=92.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=92.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(long=True, avg=100.0, ready=False)
    _CLS.on_bar(stub, _market_bar(low=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(long=True, avg=None)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", 100.0)


def test_v3_shutdown_closes_reduce_only():
    calls = []
    stub = _NS(config=_config(),
               cancel_all_orders=lambda i: calls.append(("cancel", i)),
               close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
               unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)))
    _CLS.on_stop(stub)
    assert calls[:2] == [("cancel", _IID), ("close", _IID, True)]

if __name__ == "__main__":
    unittest.main()
