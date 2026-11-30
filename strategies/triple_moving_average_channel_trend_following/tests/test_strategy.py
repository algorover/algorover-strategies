import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_moving_average_channel_trend_following import (
    TripleMovingAverageChannelTrendFollowing,
    TripleMovingAverageChannelTrendFollowingConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
INSTRUMENT_ID = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")


def _bar(close: float, ts: int, *, high: float | None = None, low: float | None = None) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high if high is not None else close:.2f}"),
        low=Price.from_str(f"{low if low is not None else close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class TripleMovingAverageChannelTrendFollowingTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = TripleMovingAverageChannelTrendFollowingConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            moving_average_type="EMA",
            fast_period=9,
            medium_period=21,
            slow_period=50,
            source_1="close",
            source_2="close",
            source_3="close",
            exit_by_moving_average=True,
            exit_by_take_profit_stop_loss=False,
            take_profit_pct=12,
            stop_loss_pct=1,
            initial_capital=1000.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            warmup_days=3,
        )
        strategy = TripleMovingAverageChannelTrendFollowing(config)
        self.assertEqual(config.fast_period, 9)
        self.assertEqual(config.medium_period, 21)
        self.assertEqual(config.slow_period, 50)
        self.assertTrue(config.exit_by_moving_average)
        self.assertFalse(config.exit_by_take_profit_stop_loss)
        self.assertIsInstance(strategy, TripleMovingAverageChannelTrendFollowing)

    def test_signal_direction_and_transition_semantics(self) -> None:
        config = TripleMovingAverageChannelTrendFollowingConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            fast_period=2,
            medium_period=3,
            slow_period=5,
        )
        strategy = TripleMovingAverageChannelTrendFollowing(config)

        strategy._advance(_bar(100, 1))
        rising = strategy._advance(_bar(110, 2))
        self.assertIsNotNone(rising)
        self.assertTrue(rising["long_entry"])
        self.assertFalse(rising["short_entry"])

        continued = strategy._advance(_bar(120, 3))
        self.assertIsNotNone(continued)
        self.assertFalse(continued["long_entry"])

        long_exit_seen = False
        short_entry_seen = False
        for index, close in enumerate((90, 80, 70, 60), start=4):
            signal = strategy._advance(_bar(close, index))
            self.assertIsNotNone(signal)
            long_exit_seen = long_exit_seen or signal["long_exit"]
            short_entry_seen = short_entry_seen or signal["short_entry"]
        self.assertTrue(long_exit_seen)
        self.assertTrue(short_entry_seen)

    def test_optional_exit_prices_follow_entry_close(self) -> None:
        config = TripleMovingAverageChannelTrendFollowingConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            exit_by_take_profit_stop_loss=True,
            take_profit_pct=12,
            stop_loss_pct=1,
        )
        strategy = TripleMovingAverageChannelTrendFollowing(config)
        strategy._set_exit_prices(OrderSide.BUY, 100.0)
        self.assertTrue(strategy._long_price_exit(_bar(100, 1, high=112, low=100)))
        self.assertTrue(strategy._long_price_exit(_bar(100, 2, high=100, low=99)))

        strategy._clear_exit_prices()
        strategy._set_exit_prices(OrderSide.SELL, 100.0)
        self.assertTrue(strategy._short_price_exit(_bar(100, 3, high=100, low=88)))
        self.assertTrue(strategy._short_price_exit(_bar(100, 4, high=101, low=100)))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = TripleMovingAverageChannelTrendFollowingConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        self.assertLess(config.fast_period, config.medium_period)
        self.assertLess(config.medium_period, config.slow_period)
        self.assertGreater(config.warmup_days * 24, config.slow_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "triple_moving_average_channel_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TripleMovingAverageChannelTrendFollowing)
        self.assertIs(descriptor.config_cls, TripleMovingAverageChannelTrendFollowingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_moving_average_channel_trend_following import strategy as _module
from strategies.triple_moving_average_channel_trend_following.strategy import TripleMovingAverageChannelTrendFollowing as _Strategy
from strategies.triple_moving_average_channel_trend_following.strategy import TripleMovingAverageChannelTrendFollowingConfig as _Config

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
    assert event["strategy_slug"] == "triple-moving-average-channel-trend-following"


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
    {'loss_exit_pct': 0.05},
    {'loss_exit_pct': 100.0},
    {'stop_loss_pct': 0.05},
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
    assert profile["shorting_required"] is True
    # Source sizing mapping: full-balance notional_fraction 1.0 -> order_fraction 1.0 (ruling).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["loss_exit_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- stop, latch and restart behaviour --------------------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["loss_exit_pct"]
_NOSIG = {"long_entry": False, "short_entry": False, "long_exit": False, "short_exit": False}


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **cfg_over):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config(**cfg_over)
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        _long_take_profit=None, _long_stop_loss=None, _short_take_profit=None, _short_stop_loss=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)) or True,
    )
    stub._advance = lambda bar: live["signal"]
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "_stop_hit",
                 "_set_exit_prices", "_clear_exit_prices", "_long_price_exit", "_short_price_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_alignment_enters_both_sides():
    stub, calls, _ = _stub(signal=_NOSIG | {"long_entry": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub(signal=_NOSIG | {"short_entry": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_open_position_blocks_opposite_entry():
    stub, calls, _ = _stub(long=True, signal=_NOSIG | {"short_entry": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_alignment_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True, signal=_NOSIG | {"long_exit": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_loss_exit_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True, signal=_NOSIG)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    live["signal"] = _NOSIG | {"long_entry": True}
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_loss_exit_at_exact_boundary():
    stub, calls, _ = _stub(short=True, signal=_NOSIG)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, signal=_NOSIG)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_optional_source_levels_when_enabled():
    stub, calls, _ = _stub(long=True, avg=200.0, signal=_NOSIG, exit_by_take_profit_stop_loss=True)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=199.0, close=200.0))
    assert stub._long_stop_loss == pytest.approx(198.0)
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=198.0, close=199.0))
    assert calls == [("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False, signal=_NOSIG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_NOSIG | {"long_entry": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
