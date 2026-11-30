import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.kst_ema_momentum_trend_following import KstEmaMomentumTrendFollowing
from strategies.kst_ema_momentum_trend_following import KstEmaMomentumTrendFollowingConfig
from strategies.kst_ema_momentum_trend_following.strategy import _KstEmaCalculator
from strategies.kst_ema_momentum_trend_following.strategy import _signal_from_values


class KstEmaMomentumTrendFollowingTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return KstEmaMomentumTrendFollowingConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        config = self.make_config(
            roc_length_1=10,
            roc_length_2=15,
            roc_length_3=20,
            roc_length_4=30,
            sma_length_1=10,
            sma_length_2=10,
            sma_length_3=10,
            sma_length_4=15,
            signal_length=9,
            ema_length=50,
            long_trail_pct=1.0,
            short_trail_pct=1.0,
            order_fraction=1.0,
            warmup_days=60,
        )
        strategy = KstEmaMomentumTrendFollowing(config)
        self.assertEqual(strategy.config.roc_length_4, 30)
        self.assertEqual(strategy.config.sma_length_4, 15)
        self.assertEqual(strategy.config.signal_length, 9)
        self.assertEqual(strategy.config.ema_length, 50)

    def test_signal_direction_and_zero_filters_match_source(self):
        self.assertEqual(
            _signal_from_values(-0.5, 0.25, -2.0, 101.0, 100.0),
            (True, False),
        )
        self.assertEqual(
            _signal_from_values(0.5, -0.25, 2.0, 99.0, 100.0),
            (False, True),
        )
        self.assertEqual(
            _signal_from_values(-0.5, 0.25, 2.0, 101.0, 100.0),
            (False, False),
        )

    def test_kst_warmup_and_ema_are_deterministic(self):
        calculator = _KstEmaCalculator(self.make_config())
        results = [calculator.update(100.0 + index) for index in range(60)]
        self.assertIsNone(results[51].signal)
        self.assertIsNotNone(results[52].signal)
        self.assertGreater(results[-1].ema, 100.0)
        self.assertLess(results[-1].ema, 159.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = KstEmaMomentumTrendFollowingConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 53)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)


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

from strategies.kst_ema_momentum_trend_following import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.KstEmaMomentumTrendFollowing
_CFG = _module.KstEmaMomentumTrendFollowingConfig
_SLUG = "kst-ema-momentum-trend-following"
_LEGACY_NOTIONAL = 1.0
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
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


_BAR_TYPE = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: close))


def _trail_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
                buy=False, sell=False, submitted=True):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending, "buy": buy, "sell": sell}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR_TYPE,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _calculator=_NS(update=lambda close: _NS(buy=state["buy"], sell=state["sell"])),
        _long_stop=0.0, _short_stop=0.0, _entry_submitted=submitted,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_restore_stop", "_latch_exit", "_is_flat", "_reset_stops"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _trail_stub(short=True, buy=True)
    stub._short_stop = 200.0
    _CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 101.0)
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still open: never opens
    stub._deferred_entry = (_Side.BUY, 101.0)
    state["positions"] = []
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 101.0)


def test_v3_trailing_stop_hit_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _trail_stub(long=True, buy=True)
    stub._long_stop = 99.0
    _CLS.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [] and stub._long_stop == 99.0
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 99.2))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    trail = _preset()["strategy"]["long_trail_pct"]
    stub, calls, _ = _trail_stub(long=True, avg_px_open=200.0, submitted=False)
    _CLS.on_bar(stub, _market_bar(201.0, 200.0 * (1 - trail / 100.0), 199.0))
    assert ("close", _INSTRUMENT, True) in calls
    stub2, calls2, _ = _trail_stub(long=True, open_positions=[], submitted=False)
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_fresh_entry_keeps_source_trailing_start():
    stub, calls, _ = _trail_stub(long=True, avg_px_open=100.0, submitted=True)
    _CLS.on_bar(stub, _market_bar(101.0, 50.0, 100.0))
    assert calls == []
    assert stub._long_stop == _pytest.approx(100.0 * (1 - _preset()["strategy"]["long_trail_pct"] / 100.0))


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _trail_stub(pending=True, buy=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"long_trail_pct": 0.05},
    {"short_trail_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
