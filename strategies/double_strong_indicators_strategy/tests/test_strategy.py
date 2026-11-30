import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.double_strong_indicators_strategy import DoubleStrongIndicatorsStrategy
from strategies.double_strong_indicators_strategy import DoubleStrongIndicatorsStrategyConfig
from strategies.double_strong_indicators_strategy.strategy import _signal_flags


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(bar_type: BarType, close: float, timestamp: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10.0:.2f}"),
        low=Price.from_str(f"{close - 10.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class DoubleStrongIndicatorsStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DoubleStrongIndicatorsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma=12,
            slow_ma=26,
            signal_length=9,
            rsi_oversold=35.0,
            rsi_overbought=80.0,
            rsi_length=14,
        )
        strategy = DoubleStrongIndicatorsStrategy(config)
        self.assertEqual(config.fast_ma, 12)
        self.assertEqual(config.slow_ma, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.rsi_length, 14)
        self.assertIsInstance(strategy, DoubleStrongIndicatorsStrategy)

    def test_signal_flags_preserve_six_bar_rsi_gates(self) -> None:
        enter_long, close_long = _signal_flags(
            previous_macd=-1.0,
            previous_signal=-0.5,
            macd=0.25,
            signal=0.0,
            recent_rsi=(34.0, 45.0, 50.0, 55.0, 60.0, 65.0),
            oversold=35.0,
            overbought=80.0,
        )
        self.assertTrue(enter_long)
        self.assertFalse(close_long)

        enter_long, close_long = _signal_flags(
            previous_macd=1.0,
            previous_signal=0.5,
            macd=-0.25,
            signal=0.0,
            recent_rsi=(81.0, 70.0, 65.0, 60.0, 55.0, 50.0),
            oversold=35.0,
            overbought=80.0,
        )
        self.assertFalse(enter_long)
        self.assertTrue(close_long)

    def test_signal_requires_macd_cross_and_matching_rsi_extreme(self) -> None:
        self.assertEqual(
            _signal_flags(-1.0, -0.5, 0.25, 0.0, (36.0, 40.0), 35.0, 80.0),
            (False, False),
        )
        self.assertEqual(
            _signal_flags(-1.0, -0.5, -0.75, -0.5, (30.0, 40.0), 35.0, 80.0),
            (False, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        config = DoubleStrongIndicatorsStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        self.assertLess(config.fast_ma, config.slow_ma)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_indicator_path_initializes_from_daily_bars(self) -> None:
        config = DoubleStrongIndicatorsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma=3,
            slow_ma=5,
            signal_length=3,
            rsi_length=3,
        )
        strategy = DoubleStrongIndicatorsStrategy(config)
        results = []
        for index in range(20):
            close = 1000.0 + index * 4.0 + (8.0 if index % 3 == 0 else 0.0)
            results.append(strategy._advance(_bar(self.bar_type, close, index)))
        self.assertTrue(any(result is not None for result in results))



# --- Strategy Refactor V3 contract (shared G07 block) ------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.double_strong_indicators_strategy import strategy as _strategy_module  # noqa: E402

_PKG = _Path(__file__).resolve().parents[1]
_STRATEGY = _strategy_module.DoubleStrongIndicatorsStrategy
_CONFIG = _strategy_module.DoubleStrongIndicatorsStrategyConfig
_SIZING = "_order_quantity"
_SLUG = "double-strong-indicators-strategy"


def _preset() -> dict:
    return _json.loads((_PKG / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((_PKG / "marketplace.json").read_text())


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
    with _patch.object(_strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_STRATEGY, _SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PKG / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _STRATEGY(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _STRATEGY(_config())
    c = strategy.config
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venues = [*preset["backtest"]["venues"].values(),
              *[v for variant in preset["backtest"].get("venue_variants", {}).values()
                for v in variant["venues"].values()]]
    for venue in venues:
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue["default_leverage"]
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(30000.0, rel=0.01)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name and definition["value_type"] == "number":
            bounds = definition.get("constraints", {})
            assert bounds.get("minimum", 0) > 0 or bounds.get("exclusive_minimum", -1) >= 0, name
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



from types import MethodType as _MethodType  # noqa: E402

_IID = "SOLUSDT-PERP.BINANCE"
_BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
_ENTER = (True, False)
_EXIT = (False, True)


def _bar_stub(*, long=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", instrument=object(),
        signal_bar_type=_BAR, config=_NS(instrument_id=_IID, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signal,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_STRATEGY, name), stub))
    return stub, calls


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def test_v3_signal_entry_and_exit_paths_preserved():
    stub, calls = _bar_stub(signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls = _bar_stub(long=True, signal=_EXIT)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _IID, True)]
    stub, calls = _bar_stub(long=True, signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls = _bar_stub(long=True, signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    _STRATEGY.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, open_positions=[])
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _IID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, signal=_ENTER)
    stub._exit_pending = True
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    setattr(stub, "_has_pending_orders", lambda: False)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


if __name__ == "__main__":
    unittest.main()
