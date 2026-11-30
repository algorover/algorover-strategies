import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_ema_dual_filter import RsiEmaDualFilterStrategy
from strategies.rsi_ema_dual_filter import RsiEmaDualFilterStrategyConfig
from strategies.rsi_ema_dual_filter.strategy import _MovingAverage
from strategies.rsi_ema_dual_filter.strategy import _WilderRsi
from strategies.rsi_ema_dual_filter.strategy import source_entry_signals
from strategies.rsi_ema_dual_filter.strategy import source_exit_levels


class RsiEmaDualFilterStrategyTest(unittest.TestCase):
    def test_package_exports_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.rsi_ema_dual_filter", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["RsiEmaDualFilterStrategy", "RsiEmaDualFilterStrategyConfig"],
        )
        self.assertTrue(issubclass(RsiEmaDualFilterStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiEmaDualFilterStrategy, Strategy))
        descriptor = resolve_strategy(
            "rsi_ema_dual_filter", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiEmaDualFilterStrategy)
        self.assertIs(descriptor.config_cls, RsiEmaDualFilterStrategyConfig)

    def test_explicit_fmz_defaults_construct(self) -> None:
        config = RsiEmaDualFilterStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=2,
            rsi_overbought=90.0,
            rsi_oversold=10.0,
            slow_ma_length=200,
            fast_ma_length=50,
            ma_type="EMA",
            ticker_size=0.5,
            trend_filter=True,
            trailing_stop_percent=1.0,
            stop_loss_percent=0.3,
            warmup_days=9,
        )
        self.assertIsInstance(RsiEmaDualFilterStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiEmaDualFilterStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_ma_length)

    def test_entry_signals_preserve_direction_filter_and_strict_thresholds(self) -> None:
        defaults = {
            "close_price": 110.0,
            "rsi_value": 9.0,
            "fast_ma": 105.0,
            "slow_ma": 100.0,
            "trend_filter": True,
            "rsi_overbought": 90.0,
            "rsi_oversold": 10.0,
        }
        self.assertEqual(source_entry_signals(**defaults), (True, False))
        self.assertEqual(source_entry_signals(**{**defaults, "rsi_value": 10.0}), (False, False))
        self.assertEqual(source_entry_signals(**{**defaults, "close_price": 99.0}), (False, False))
        short_values = {
            **defaults,
            "close_price": 90.0,
            "rsi_value": 91.0,
            "fast_ma": 95.0,
            "slow_ma": 100.0,
        }
        self.assertEqual(source_entry_signals(**short_values), (False, True))
        self.assertEqual(
            source_entry_signals(**{**short_values, "close_price": 101.0, "trend_filter": False}),
            (False, True),
        )

    def test_wilder_rsi_and_moving_average_initialization(self) -> None:
        rsi = _WilderRsi(2)
        for close_price in (100.0, 110.0, 100.0):
            rsi.update(close_price)
        self.assertTrue(rsi.initialized)
        self.assertAlmostEqual(rsi.value, 50.0)
        ema = _MovingAverage(2, "EMA")
        ema.update(10.0)
        ema.update(20.0)
        ema.update(30.0)
        self.assertAlmostEqual(ema.value, 25.0)

    def test_exit_levels_preserve_tick_conversion_and_short_stop_direction(self) -> None:
        long_levels = source_exit_levels(
            position_direction=1,
            close_price=100.0,
            highest_price=110.0,
            lowest_price=90.0,
            ticker_size=0.5,
            trailing_stop_percent=1.0,
            stop_loss_percent=0.3,
        )
        self.assertEqual(long_levels, (99.7, 109.0))
        short_levels = source_exit_levels(
            position_direction=-1,
            close_price=100.0,
            highest_price=110.0,
            lowest_price=90.0,
            ticker_size=0.5,
            trailing_stop_percent=1.0,
            stop_loss_percent=0.3,
        )
        self.assertEqual(short_levels, (99.7, 91.0))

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

from strategies.rsi_ema_dual_filter import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiEmaDualFilterStrategy
_CFG = _module.RsiEmaDualFilterStrategyConfig
_SLUG = "rsi-ema-dual-filter"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.006113
_STOP_PARAMS = ["stop_loss_percent", "trailing_stop_percent"]
_INVALID = [{'order_fraction': 0.01}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_percent': 0.001}, {'trailing_stop_percent': 0.001}]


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


def _stub(*, side=0, pending=False, avg=100.0, signal=0, ready=True):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = _config()
    rsi, fast, slow = {1: (5.0, 110.0, 90.0), -1: (95.0, 90.0, 110.0), 0: (50.0, 110.0, 90.0)}[signal]
    stub = _NS(
        id="S-1", instrument=object(), config=cfg,
        rsi=_NS(value=rsi), fast_ma=_NS(value=fast), slow_ma=_NS(value=slow),
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _state_direction=0, _exit_pending=False, _pending_reversal=0, _last_close=None,
        _last_long_entry_ns=0, _last_short_entry_ns=0, _highest_price=0.0, _lowest_price=0.0,
        _fixed_stop=None, _trailing_stop=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only, tags=None: calls.append(("close", i, reduce_only)),
    )
    for name in ("_direction", "_latch_exit", "_sync_exit_state", "_has_pending", "_stop_was_touched",
                 "_refresh_exit_levels", "_submit_target", "_clear_exit_state"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_indicators = lambda bar: None
    stub._indicators_ready = lambda: ready
    stub._enter = lambda d, price: calls.append(("enter", d, price))
    return stub, calls, state


_IID = _config().instrument_id
_HOUR = 3_600_000_000_000


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(signal=1)
    _CLS.on_bar(stub, _market_bar(ts_event=_HOUR))
    assert _orders(calls) == [("enter", 1, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=-1, signal=1)
    stub._state_direction = -1
    _CLS.on_bar(stub, _market_bar(ts_event=_HOUR))
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == 1
    _CLS.on_position_closed(stub, None)  # still short
    assert not [c for c in calls if c[0] == "enter"]
    stub._pending_reversal = 1
    state["side"] = 0
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", 1, 100.0)


def test_v3_restart_position_trail_rebuilt_from_average_fill_then_stops():
    stub, calls, _ = _stub(side=1, avg=100.0)
    _CLS.on_bar(stub, _market_bar(high=101.0, low=99.5, close=100.0, ts_event=_HOUR))
    assert _orders(calls) == [] and stub._state_direction == 1
    assert stub._highest_price == 101.0 and stub._trailing_stop == _pytest.approx(100.0)
    _CLS.on_bar(stub, _market_bar(high=100.5, low=99.0, close=99.5, ts_event=2 * _HOUR))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(side=1, avg=None, ready=False)
    _CLS.on_bar(stub, _market_bar(ts_event=_HOUR))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=1)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(ts_event=_HOUR))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(ts_event=2 * _HOUR))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", 1, 100.0)

if __name__ == "__main__":
    unittest.main()
