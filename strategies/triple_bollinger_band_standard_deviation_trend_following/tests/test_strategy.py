from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triple_bollinger_band_standard_deviation_trend_following as package
from strategies.triple_bollinger_band_standard_deviation_trend_following.strategy import TripleBollingerBandTrendStrategy
from strategies.triple_bollinger_band_standard_deviation_trend_following.strategy import TripleBollingerBandTrendStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def signal_bars(
    closes: tuple[float, float, float],
    uppers: tuple[float, float, float],
    lowers: tuple[float, float, float],
) -> tuple[tuple[float, float, float, float, float], ...]:
    """Build compact pure-signal rows with deterministic candle extremes."""
    return tuple(
        (close, upper, lower, close - 2.0, close + 2.0)
        for close, upper, lower in zip(closes, uppers, lowers, strict=True)
    )


class TripleBollingerBandTrendStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.triple_bollinger_band_standard_deviation_trend_following",
            )
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.triple_bollinger_band_standard_deviation_trend_following",
            )
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [TripleBollingerBandTrendStrategyConfig])
        self.assertEqual(concrete_strategies, [TripleBollingerBandTrendStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "triple_bollinger_band_standard_deviation_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, TripleBollingerBandTrendStrategy)
        self.assertIs(descriptor.config_cls, TripleBollingerBandTrendStrategyConfig)

    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = TripleBollingerBandTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=20,
            multiplier=2.0,
            warmup_days=2,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.leverage * config.order_fraction, 0.1)
        self.assertEqual(TripleBollingerBandTrendStrategy._CONFIRMATION_BARS, 3)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(TripleBollingerBandTrendStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.length)
        self.assertFalse(payload["backtest"]["download"])

    def test_three_closes_above_upper_band_signal_long(self) -> None:
        bars = signal_bars((101.0, 103.0, 105.0), (100.0, 102.0, 104.0), (90.0, 91.0, 92.0))

        self.assertEqual(TripleBollingerBandTrendStrategy._signal_direction(bars), 1)

    def test_three_closes_below_lower_band_signal_short(self) -> None:
        bars = signal_bars((89.0, 87.0, 85.0), (100.0, 99.0, 98.0), (90.0, 88.0, 86.0))

        self.assertEqual(TripleBollingerBandTrendStrategy._signal_direction(bars), -1)

    def test_incomplete_breakout_has_no_signal(self) -> None:
        bars = signal_bars((101.0, 101.0, 105.0), (100.0, 102.0, 104.0), (90.0, 91.0, 92.0))

        self.assertEqual(TripleBollingerBandTrendStrategy._signal_direction(bars), 0)

    def test_risk_prices_use_earliest_candle_extreme_and_equal_reward(self) -> None:
        long_bars = signal_bars((101.0, 103.0, 105.0), (100.0, 102.0, 104.0), (90.0, 91.0, 92.0))
        short_bars = signal_bars((99.0, 97.0, 95.0), (110.0, 109.0, 108.0), (100.0, 98.0, 96.0))

        self.assertEqual(TripleBollingerBandTrendStrategy._risk_prices(1, 105.0, long_bars), (99.0, 111.0))
        self.assertEqual(TripleBollingerBandTrendStrategy._risk_prices(-1, 95.0, short_bars), (101.0, 89.0))

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_bollinger_band_standard_deviation_trend_following import strategy as _module
from strategies.triple_bollinger_band_standard_deviation_trend_following.strategy import TripleBollingerBandTrendStrategy as _Strategy
from strategies.triple_bollinger_band_standard_deviation_trend_following.strategy import TripleBollingerBandTrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "triple-bollinger-band-standard-deviation-trend-following"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}])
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    c = strategy.config
    assert c.leverage * c.order_fraction == pytest.approx(0.1)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in []:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    ns = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    ns.instrument_id = _INSTR
    for key, value in (cfg or {}).items():
        setattr(ns, key, value)
    stub = _NS(
        id="S-1", signal_bar_type=full.bar_type, instrument=object(), config=ns,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      is_flat=lambda i: not (live["long"] or live["short"])),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from nautilus_trader.model.enums import OrderType as _OrderType


def _stop_order():
    return _NS(order_type=_OrderType.STOP_MARKET, is_reduce_only=True)


def _s(direction=0, *, stop=True, **kw):
    stub, calls, live = _stub(_CONFIRMATION_BARS=3, _bars=[1, 2, 3], **kw)
    stub.cache.orders_open = lambda **k: ([_stop_order()] if stop and (live["long"] or live["short"])
                                          else [1] if live["pending"] else [])
    stub._append_ready_bar = lambda bar: None
    stub._current_direction = lambda: 1 if live["long"] else -1 if live["short"] else 0
    stub.direction = direction
    stub._signal_direction = lambda bars: stub.direction
    stub._risk_prices = lambda d, c, b: (90.0, 110.0) if d > 0 else (110.0, 90.0)
    stub._enter_with_bracket = lambda d, c, s, t: calls.append(("enter", _Side.BUY if d > 0 else _Side.SELL))
    stub._has_protective_stop = _MethodType(_Strategy._has_protective_stop, stub)
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters_with_bracket_both_sides():
    stub, calls, _ = _s(1)
    _Strategy.on_bar(stub, _sbar())
    stub.direction = -1
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_protected_position_blocks_new_entry():
    stub, calls, _ = _s(1, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [] and not stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(1, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_position_without_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _s(0, long=True, stop=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.direction = 1
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_short_without_stop_is_closed():
    stub, calls, _ = _s(0, short=True, stop=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)]


def test_real_bracket_children_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.identifiers import StrategyId, TraderId
    from nautilus_trader.model.objects import Price, Quantity

    factory = OrderFactory(TraderId("T-1"), StrategyId("S-1"), TestClock())
    orders = factory.bracket(
        instrument_id=_v3_config().instrument_id, order_side=_Side.BUY,
        quantity=Quantity.from_str("1"), entry_order_type=_OrderType.MARKET,
        sl_trigger_price=Price.from_str("90"), tp_price=Price.from_str("110"), tp_post_only=False,
    ).orders
    assert not orders[0].is_reduce_only
    assert all(order.is_reduce_only for order in orders[1:])

if __name__ == "__main__":
    unittest.main()
