import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.double_bollinger_band_breakout import (
    DoubleBollingerBandBreakout,
    DoubleBollingerBandBreakoutConfig,
)
from strategies.double_bollinger_band_breakout.strategy import _Indicators


class DoubleBollingerBandBreakoutTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DoubleBollingerBandBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            direction=0,
            rsi_length=14,
            slow_bb_length=45,
            fast_bb_length=31,
            use_stop_loss_take_profit=True,
            stop_type="strategy_stop",
            swing_lookback=10,
            swing_increment_pct=1.0,
            atr_length=14,
            atr_multiple=5.0,
            risk_reward_ratio=2.0,
            trailing_stop=False,
            use_strategy_close=True,
            allow_direct_reverse=True,
            reverse_trades=False,
        )
        strategy = DoubleBollingerBandBreakout(config)
        self.assertEqual(strategy.config.slow_bb_length, 45)
        self.assertEqual(strategy.config.fast_bb_length, 31)
        self.assertEqual(strategy.config.stop_type, "strategy_stop")

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DoubleBollingerBandBreakoutConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        DoubleBollingerBandBreakout(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_bb_length, config.slow_bb_length)

    def test_indicator_reports_upward_and_downward_slow_band_crosses(self):
        rising = _Indicators(2, 3, 2, 2)
        result = None
        for price in (10.0, 10.0, 10.0, 14.0):
            result = rising.update(price + 0.5, price - 0.5, price, 3, 2)
        self.assertIsNotNone(result)
        self.assertTrue(result["crossed_above"])
        self.assertGreater(result["rsi"], 50.0)

        falling = _Indicators(2, 3, 2, 2)
        for price in (10.0, 10.0, 10.0, 6.0):
            result = falling.update(price + 0.5, price - 0.5, price, 3, 2)
        self.assertIsNotNone(result)
        self.assertTrue(result["crossed_below"])
        self.assertLess(result["rsi"], 50.0)

    def test_strategy_stop_has_no_take_profit(self):
        config = DoubleBollingerBandBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DoubleBollingerBandBreakout(config)
        strategy._set_protection(True, 100.0, 105.0, 95.0, 2.0)
        self.assertAlmostEqual(strategy._stop_price, 94.05)
        self.assertEqual(strategy._take_profit_price, 0.0)

    def test_trailing_stop_advances_from_the_fixed_entry_offset(self):
        config = DoubleBollingerBandBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trailing_stop=True,
        )
        strategy = DoubleBollingerBandBreakout(config)
        strategy._set_protection(True, 100.0, 105.0, 95.0, 2.0)
        strategy._update_trailing_stop(True, 110.0, 100.0)
        strategy._update_trailing_stop(True, 111.0, 101.0)
        self.assertAlmostEqual(strategy._stop_price, 100.05)

    def test_discovery_resolves_package(self):
        resolved = resolve_strategy("double_bollinger_band_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DoubleBollingerBandBreakout)
        self.assertIs(resolved.config_cls, DoubleBollingerBandBreakoutConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.double_bollinger_band_breakout import strategy as strategy_module
from strategies.double_bollinger_band_breakout.strategy import DoubleBollingerBandBreakout as CLS
from strategies.double_bollinger_band_breakout.strategy import DoubleBollingerBandBreakoutConfig as CFG

PACKAGE = _V3Path(__file__).resolve().parents[1]
BAR = _V3BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
INSTRUMENT = str(BAR.instrument_id)


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.2}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if 'stop_loss_pct':
        assert definitions['stop_loss_pct']["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, volume=1000.0):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, open=_num(open_), high=_num(high), low=_num(low),
                           close=_num(close), volume=_num(volume), ts_event=0)

_VALUES = {"rsi": 60.0, "fast_upper": 99.0, "fast_lower": 90.0, "crossed_above": True,
           "crossed_below": False, "atr": 2.0}


def _dbb_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, use_sl=True, stop_price=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, reverse_trades=False,
                               direction=0, use_strategy_close=False, allow_direct_reverse=True,
                               trailing_stop=False, use_stop_loss_take_profit=use_sl,
                               stop_type="strategy_stop", swing_increment_pct=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=stop_price, _initial_stop_price=stop_price, _take_profit_price=0.0,
        _entry_high=0.0, _entry_low=0.0, _entry_price=0.0,
        _advance=lambda bar, trade: _VALUES,
        _entry_signals=lambda close, values: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_open_or_flip", "_enter_protected", "_latch_exit", "_backstop_hit", "_is_flat",
                 "_protective_exit_hit", "_clear_protection", "_set_protection"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_v3_reverse_closes_first_and_opens_with_protection_after_close():
    stub, calls, state = _dbb_stub(short=True, signals=(True, False), stop_price=200.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 101.0, 95.0, 2.0)
    assert stub._stop_price == 0.0
    state.update(positions=[], short=False)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._stop_price == pytest.approx(95.0 * 0.99)


def test_v3_deferred_reverse_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _dbb_stub(short=True, signals=(True, False), stop_price=200.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_rejected_sizing_sets_no_protection():
    stub, calls, _ = _dbb_stub(signals=(True, False))
    stub._enter = lambda side, price: False
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._stop_price == 0.0


def test_v3_source_protective_stop_latches_reduce_only():
    stub, calls, _ = _dbb_stub(long=True, stop_price=96.0)
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_v3_backstop_only_when_source_stop_inactive():
    stub, calls, _ = _dbb_stub(long=True, stop_price=80.0)
    CLS.on_bar(stub, _market_bar(101.0, 85.0, 90.0))
    assert calls == []
    stub2, calls2, _ = _dbb_stub(long=True, use_sl=False, stop_price=80.0)
    CLS.on_bar(stub2, _market_bar(101.0, 90.01, 95.0))
    assert calls2 == []
    CLS.on_bar(stub2, _market_bar(101.0, 90.0, 95.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub3, calls3, _ = _dbb_stub(short=True, stop_price=0.0)
    CLS.on_bar(stub3, _market_bar(110.0, 99.0, 105.0))
    assert calls3 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _dbb_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_v3_manifest_declares_short_trading():
    profile = _manifest()["execution_profile"]
    assert _preset()["strategy"]["direction"] == 0
    assert profile["shorting_supported"] is True and profile["shorting_required"] is True
    assert _manifest()["taxonomy"]["directionality"] == "long_short"


if __name__ == "__main__":
    unittest.main()
