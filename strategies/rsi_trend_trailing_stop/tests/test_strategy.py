import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_trend_trailing_stop import RsiTrendTrailingStop
from strategies.rsi_trend_trailing_stop import RsiTrendTrailingStopConfig
from strategies.rsi_trend_trailing_stop.strategy import _MovingAverage, _WilderRsi


class RsiTrendTrailingStopTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiTrendTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=2,
            overbought_threshold=90.0,
            oversold_threshold=10.0,
            slow_ma_length=200,
            fast_ma_length=50,
            ma_type="EMA",
            tick_size=0.5,
            trend_filter=True,
            trailing_stop_pct=1.0,
        )
        strategy = RsiTrendTrailingStop(config)
        self.assertEqual(strategy.config.rsi_length, 2)
        self.assertEqual(strategy.config.trailing_stop_pct, 1.0)

    def test_signal_direction_and_optional_price_filter(self) -> None:
        self.assertEqual(
            RsiTrendTrailingStop.entry_signals(
                close=101.0,
                fast_ma=100.0,
                slow_ma=99.0,
                rsi=9.0,
                oversold_threshold=10.0,
                overbought_threshold=90.0,
                trend_filter=True,
            ),
            (True, False),
        )
        self.assertEqual(
            RsiTrendTrailingStop.entry_signals(
                close=98.0,
                fast_ma=99.0,
                slow_ma=100.0,
                rsi=91.0,
                oversold_threshold=10.0,
                overbought_threshold=90.0,
                trend_filter=True,
            ),
            (False, True),
        )
        self.assertEqual(
            RsiTrendTrailingStop.entry_signals(
                close=98.0,
                fast_ma=100.0,
                slow_ma=99.0,
                rsi=9.0,
                oversold_threshold=10.0,
                overbought_threshold=90.0,
                trend_filter=True,
            ),
            (False, False),
        )

    def test_pine_style_indicators_have_expected_values(self) -> None:
        ema = _MovingAverage(3, "EMA")
        for value in (10.0, 11.0, 12.0):
            ema.update(value)
        self.assertTrue(ema.initialized)
        self.assertAlmostEqual(float(ema.value), 11.25)

        rsi = _WilderRsi(2)
        for value in (10.0, 11.0, 10.0):
            rsi.update(value)
        self.assertTrue(rsi.initialized)
        self.assertAlmostEqual(float(rsi.value), 50.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RsiTrendTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertLess(config.fast_ma_length, config.slow_ma_length)
        self.assertLess(config.oversold_threshold, config.overbought_threshold)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "rsi_trend_trailing_stop", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiTrendTrailingStop)
        self.assertIs(descriptor.config_cls, RsiTrendTrailingStopConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_trend_trailing_stop import strategy as strategy_module
from strategies.rsi_trend_trailing_stop.strategy import RsiTrendTrailingStop, RsiTrendTrailingStopConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-trend-trailing-stop"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrendTrailingStop._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiTrendTrailingStopConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"trailing_stop_pct": 0.001}, {"trailing_stop_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrendTrailingStop(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrendTrailingStop(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.00061133)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("trailing_stop_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, trailing_stop_pct=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _trail_side=None, _trail_extreme=None, _trail_stop=None,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_avg_entry", "_latch_exit", "_is_flat", "_trailing_stop_hit", "_reset_trail"):
        setattr(stub, name, MethodType(getattr(RsiTrendTrailingStop, name), stub))
    return stub, calls, state


def test_restart_anchors_trail_at_average_entry_and_closes_reduce_only():
    # No recorded trail state: the first anchor uses avg_px_open, not the lower bar high.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    RsiTrendTrailingStop.on_bar(stub, _market_bar(95.0, 94.0, 94.5))
    assert calls == [("close", INSTRUMENT, True)]


def test_short_trail_anchor_uses_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    RsiTrendTrailingStop.on_bar(stub, _market_bar(100.5, 99.8, 100.0))
    assert calls == [] and stub._trail_stop == pytest.approx(100.8)
    restarted, calls2, _ = _bar_stub(short=True, avg_px_open=100.0)
    RsiTrendTrailingStop.on_bar(restarted, _market_bar(104.0, 103.0, 103.5))
    assert calls2 == [("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_latched_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiTrendTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    RsiTrendTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RsiTrendTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), avg_px_open=100.0)
    RsiTrendTrailingStop.on_bar(stub, _market_bar(100.5, 99.8, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    RsiTrendTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    RsiTrendTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_flat_entry_blocked_while_pending_and_same_side_ignored():
    stub, calls, _ = _bar_stub(pending=True, signals=(False, True))
    RsiTrendTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(long=True, signals=(True, False))
    RsiTrendTrailingStop.on_bar(stub2, _market_bar(100.5, 99.8, 100.0))
    assert calls == [] and calls2 == []
