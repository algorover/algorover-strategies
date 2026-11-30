from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.macd_sma_200_strategy import __all__
from strategies.macd_sma_200_strategy.strategy import MacdSma200Strategy
from strategies.macd_sma_200_strategy.strategy import MacdSma200StrategyConfig
from strategies.macd_sma_200_strategy.strategy import _MacdSma200
from strategies.macd_sma_200_strategy.strategy import macd_sma_signal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalTest(unittest.TestCase):
    def test_bullish_source_filters_preserve_long_direction(self) -> None:
        self.assertEqual(
            macd_sma_signal(-0.1, 0.2, 1.0, 102.0, 101.0, 105.0, 100.0),
            "LONG",
        )

    def test_bearish_source_filters_preserve_short_direction(self) -> None:
        self.assertEqual(
            macd_sma_signal(0.1, -0.2, -1.0, 99.0, 100.0, 95.0, 98.0),
            "SHORT",
        )

    def test_cross_without_lagged_close_filter_is_rejected(self) -> None:
        self.assertIsNone(
            macd_sma_signal(-0.1, 0.2, 1.0, 102.0, 101.0, 99.0, 100.0),
        )

    def test_histogram_must_cross_instead_of_remain_positive(self) -> None:
        self.assertIsNone(
            macd_sma_signal(0.1, 0.2, 1.0, 102.0, 101.0, 105.0, 100.0),
        )


class IndicatorTest(unittest.TestCase):
    def test_source_windows_initialize_after_very_slow_period(self) -> None:
        indicator = _MacdSma200(12, 26, 9, 200)
        for close in range(200):
            indicator.update_raw(float(close))
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.very_slow.value, 99.5)

    def test_signal_line_uses_simple_moving_average(self) -> None:
        indicator = _MacdSma200(2, 3, 2, 3)
        for close in (1.0, 2.0, 4.0, 8.0):
            indicator.update_raw(close)
        self.assertAlmostEqual(indicator.macd, 6.0 - 14.0 / 3.0)
        self.assertAlmostEqual(indicator.signal.value, ((2.0 / 3.0) + (4.0 / 3.0)) / 2.0)


class ConfigTest(unittest.TestCase):
    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = MacdSma200StrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_period=12,
            slow_period=26,
            signal_period=9,
            very_slow_period=200,
            warmup_days=17,
        )
        self.assertEqual(int(config.fast_period), 12)
        self.assertEqual(int(config.very_slow_period), 200)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        config = MacdSma200StrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            signal_period=strategy["signal_period"],
            very_slow_period=strategy["very_slow_period"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(int(config.fast_period), int(config.slow_period))
        self.assertGreaterEqual(int(config.warmup_days) * 12, int(config.very_slow_period))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["MacdSma200Strategy", "MacdSma200StrategyConfig"])
        self.assertTrue(issubclass(MacdSma200StrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(MacdSma200Strategy, Strategy))


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.macd_sma_200_strategy import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MacdSma200Strategy
_CFG = _module.MacdSma200StrategyConfig
_SLUG = "macd-sma-200-strategy"
_LEGACY_NOTIONAL = 0.00075065
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"]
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_BAR_TYPE = _BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: close))


_PCT = _preset()["strategy"].get("stop_loss_pct", 10.0)
_QUIET = (100.0 + _PCT / 4, 100.0 - _PCT / 4, 100.0 + _PCT / 8)


def _flip_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, _QUIET[2])
    state["positions"] = []
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, _QUIET[2])
    assert stub._deferred_entry is None


def test_v3_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _flip_stub(short=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(short=True)
    _CLS._trade(stub2, _market_bar(*_QUIET), True, False)
    state2["positions"] = []
    state2["pending"] = True
    _CLS.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_long_stop_cancels_and_closes_reduce_only_and_latches():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(long=True, avg_px_open=100.0)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), False, False)
    assert calls == []
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), False, True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(short=True, avg_px_open=100.0)
    _CLS._trade(stub, _market_bar(100.0 + pct - 0.01, 99.0, 100.0), False, False)
    assert calls == []
    _CLS._trade(stub, _market_bar(100.0 + pct, 99.0, 100.0), False, False)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    # Fresh instance state (no in-memory entry): the stop derives from avg_px_open.
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls
    # A net position without a strategy position record is closed via the latch.
    stub2, calls2, _ = _flip_stub(long=True, open_positions=[])
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flip_stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _flip_stub(long=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    assert calls == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
