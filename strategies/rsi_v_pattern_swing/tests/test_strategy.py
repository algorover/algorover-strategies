import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_v_pattern_swing import RsiVPatternSwingStrategy
from strategies.rsi_v_pattern_swing import RsiVPatternSwingStrategyConfig
from strategies.rsi_v_pattern_swing.strategy import source_entry_signal
from strategies.rsi_v_pattern_swing.strategy import source_exit_fraction
from strategies.rsi_v_pattern_swing.strategy import rounded_quantity_or_none


class RsiVPatternSwingStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.rsi_v_pattern_swing", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["RsiVPatternSwingStrategy", "RsiVPatternSwingStrategyConfig"],
        )
        self.assertTrue(issubclass(RsiVPatternSwingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiVPatternSwingStrategy, Strategy))
        descriptor = resolve_strategy(
            "rsi_v_pattern_swing",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiVPatternSwingStrategy)
        self.assertIs(descriptor.config_cls, RsiVPatternSwingStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = RsiVPatternSwingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=5,
            stop_loss_percent=8.0,
            warmup_days=3,
        )
        self.assertIsInstance(RsiVPatternSwingStrategy(config), Strategy)

    def test_sub_increment_partial_exit_is_skipped(self) -> None:
        instrument = Mock()
        instrument.make_qty.side_effect = ValueError("rounded to zero")

        self.assertIsNone(rounded_quantity_or_none(instrument, 0.005))
        instrument.make_qty.assert_called_once_with(0.005, round_down=True)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiVPatternSwingStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.spec.step, 1)
        self.assertGreaterEqual(config.warmup_days * 24, 50)
        self.assertLess(config.stop_loss_percent, 100.0)

    def test_source_entry_requires_ema_v_pattern_and_rsi_crossover(self) -> None:
        values = {
            "short_ema": 101.0,
            "long_ema": 100.0,
            "prior_lows": (95.0, 97.0, 96.0),
            "prior_rsis": (29.0, 28.0),
            "current_rsi": 31.0,
        }
        self.assertTrue(source_entry_signal(**values))
        self.assertFalse(source_entry_signal(**{**values, "short_ema": 99.0}))
        self.assertFalse(source_entry_signal(**{**values, "prior_lows": (98.0, 97.0, 96.0)}))
        self.assertFalse(source_entry_signal(**{**values, "current_rsi": 29.5}))

    def test_partial_exit_fractions_preserve_source_order_sizes(self) -> None:
        common = {
            "close": 105.0,
            "average_entry_price": 100.0,
            "stop_loss_percent": 8.0,
        }
        self.assertEqual(
            source_exit_fraction(previous_rsi=92.0, current_rsi=85.0, **common),
            0.75,
        )
        self.assertEqual(
            source_exit_fraction(previous_rsi=72.0, current_rsi=65.0, **common),
            0.5,
        )
        self.assertEqual(
            source_exit_fraction(previous_rsi=92.0, current_rsi=65.0, **common),
            1.0,
        )

    def test_full_exit_preserves_close_stop_and_rsi_ten_cross(self) -> None:
        self.assertEqual(
            source_exit_fraction(
                previous_rsi=20.0,
                current_rsi=9.0,
                close=100.0,
                average_entry_price=100.0,
                stop_loss_percent=8.0,
            ),
            1.0,
        )
        self.assertEqual(
            source_exit_fraction(
                previous_rsi=50.0,
                current_rsi=45.0,
                close=91.99,
                average_entry_price=100.0,
                stop_loss_percent=8.0,
            ),
            1.0,
        )
        self.assertEqual(
            source_exit_fraction(
                previous_rsi=69.0,
                current_rsi=71.0,
                close=99.0,
                average_entry_price=100.0,
                stop_loss_percent=8.0,
            ),
            1.0,
        )

    def test_assigned_marketplace_version_is_preserved(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy  # noqa: E402
from strategies.rsi_v_pattern_swing import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiVPatternSwingStrategy
_CFG = _module.RsiVPatternSwingStrategyConfig
_SLUG = "rsi-v-pattern-swing"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.006531
_STOP_PARAMS = ['stop_loss_percent']
_INVALID = [{'order_fraction': 0.01}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_percent': 0.05}, {'stop_loss_percent': 100.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    for key, value in list(cfg.items()):
        if key == "instrument_id":
            cfg[key] = _InstrumentId.from_str(value)
        elif key.endswith("bar_type"):
            cfg[key] = _BarType.from_str(value)
    return _CFG(**cfg)


_IID = _config().instrument_id
_BAR = _config().bar_type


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


def test_v3_package_discovery_resolves_strategy():
    descriptor = _resolve_strategy("rsi_v_pattern_swing", strategies_root=_Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is _CLS
    assert descriptor.config_cls is _CFG


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BAR, high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event, ts_init=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel", "reduce")]


def _stub(*, long=False, short=False, pending=False, avg=100.0, qty=1.0, record=True,
          entry=False, rsi=50.0, prev_rsi=50.0, initialized=True):
    calls = []
    st = {"long": long, "short": short, "pending": pending}
    position = _NS(avg_px_open=avg, quantity=_NS(as_double=lambda: qty))
    stub = _NS(
        id="S-1", config=_config(),
        instrument=_NS(make_qty=lambda raw, round_down: _NS(as_double=lambda: raw, raw=raw)),
        portfolio=_NS(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"]),
        cache=_NS(orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([position]
                                               if (st["long"] or st["short"]) and record else [])),
        _exit_pending=False, prior_rsis=[prev_rsi], rsi=_NS(initialized=initialized),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("reduce", order["order_side"], order["quantity"].raw,
                                                 order["reduce_only"])),
    )
    for name in ("_position", "_has_pending", "_latch_exit", "_reduce"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_signal_state = lambda bar: (entry, rsi)
    stub._enter = lambda price: calls.append(("enter", _OrderSide.BUY, price))
    return stub, calls, st


def test_v3_flat_entry_opens_through_sizing_path():
    stub, calls, _ = _stub(entry=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _OrderSide.BUY, 100.0)]


def test_v3_no_entry_while_long_or_pending():
    stub, calls, _ = _stub(long=True, entry=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, entry=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_source_stop_uses_actual_average_fill_and_latches():
    stub, calls, _ = _stub(long=True, avg=100.0)
    _CLS.on_bar(stub, _market_bar(close=92.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(close=91.99))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_partial_exit_is_reduce_only_fraction_of_actual_position():
    stub, calls, _ = _stub(long=True, qty=2.0, prev_rsi=72.0, rsi=65.0, avg=100.0)
    _CLS.on_bar(stub, _market_bar(close=105.0))
    assert _orders(calls) == [("reduce", _OrderSide.SELL, 1.0, True)]


def test_v3_restart_position_stop_rebuilt_or_closed():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _CLS.on_bar(stub, _market_bar(close=180.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(long=True, record=False)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(short=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(pending=True, entry=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
