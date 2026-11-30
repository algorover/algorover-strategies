from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triple_ema_trend_following_strategy as package
from strategies.triple_ema_trend_following_strategy.strategy import crossed_under
from strategies.triple_ema_trend_following_strategy.strategy import triple_crossover
from strategies.triple_ema_trend_following_strategy.strategy import update_atr
from strategies.triple_ema_trend_following_strategy.strategy import update_volatility_stop
from strategies.triple_ema_trend_following_strategy.strategy import VolatilityStopState
from strategies.triple_ema_trend_following_strategy.strategy import (
    TripleEmaTrendFollowingStrategy,
)
from strategies.triple_ema_trend_following_strategy.strategy import (
    TripleEmaTrendFollowingStrategyConfig,
)


class TripleEmaTrendFollowingStrategyTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = TripleEmaTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.ema_short_period, 7)
        self.assertEqual(config.ema_mid_period, 12)
        self.assertEqual(config.ema_long_period, 21)
        self.assertEqual(config.take_profit_pct, 4.0)
        self.assertEqual(config.atr_period, 20)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertIsNotNone(TripleEmaTrendFollowingStrategy(config))

    def test_triple_crossover_requires_all_crosses_on_same_bar(self):
        self.assertTrue(
            triple_crossover(
                previous_close=99.0,
                close=104.0,
                previous_emas=(100.0, 101.0, 102.0),
                current_emas=(100.5, 101.5, 103.0),
            )
        )
        self.assertFalse(
            triple_crossover(
                previous_close=101.5,
                close=104.0,
                previous_emas=(100.0, 101.0, 102.0),
                current_emas=(100.5, 101.5, 103.0),
            )
        )

    def test_atr_uses_true_range_until_wilder_seed_is_ready(self):
        ranges: tuple[float, ...] = ()
        atr = None
        for value in (3.0, 6.0):
            ranges, atr = update_atr(
                previous_atr=atr,
                true_ranges=ranges,
                true_range=value,
                period=3,
            )
            self.assertIsNone(atr)
        ranges, atr = update_atr(
            previous_atr=atr,
            true_ranges=ranges,
            true_range=9.0,
            period=3,
        )
        self.assertEqual(ranges, ())
        self.assertEqual(atr, 6.0)
        ranges, atr = update_atr(
            previous_atr=atr,
            true_ranges=ranges,
            true_range=12.0,
            period=3,
        )
        self.assertEqual(atr, 8.0)

    def test_volatility_stop_and_crossunder_match_source(self):
        previous = VolatilityStopState(
            maximum=110.0,
            minimum=95.0,
            stop=100.0,
            uptrend=True,
        )
        current = update_volatility_stop(
            source=98.0,
            atr_margin=4.0,
            previous=previous,
        )

        self.assertFalse(current.uptrend)
        self.assertEqual(current.stop, 102.0)
        self.assertTrue(
            crossed_under(
                previous_close=101.0,
                close=98.0,
                previous_stop=100.0,
                stop=current.stop,
            )
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = TripleEmaTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )

        self.assertLess(config.ema_short_period, config.ema_mid_period)
        self.assertLess(config.ema_mid_period, config.ema_long_period)
        self.assertGreaterEqual(config.warmup_days, config.ema_long_period)
        self.assertIsNotNone(TripleEmaTrendFollowingStrategy(config))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [TripleEmaTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [TripleEmaTrendFollowingStrategy])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_ema_trend_following_strategy import strategy as _module
from strategies.triple_ema_trend_following_strategy.strategy import TripleEmaTrendFollowingStrategy as _Strategy
from strategies.triple_ema_trend_following_strategy.strategy import TripleEmaTrendFollowingStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triple-ema-trend-following-strategy"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, price=100.0, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: 1 HYPE x median close 61.133 / 10000.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch and restart behaviour -------------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, signal=(False, False)):
    calls = []
    live = {"long": long, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
    )
    stub._update_signal = lambda bar: live["signal"]
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "_stop_hit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_triple_cross_enters_long():
    stub, calls, _ = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_long_is_not_added_to():
    stub, calls, _ = _stub(long=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_source_take_profit_and_volatility_stop_close_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(close=104.0, high=104.5))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(close=104.1, high=104.5))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, signal=(False, True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
