from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import (
    TrailingStopLossDualMovingAverageConfig,
)
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import (
    advance_trailing_price,
)
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import crossed_above
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import crossed_below
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import (
    crossed_below_trailing_price,
)
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import (
    initial_trailing_price,
)


class TrailingStopLossDualMovingAverageTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = TrailingStopLossDualMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=21,
            slow_period=49,
            enable_trailing=True,
            trailing_deviation_percent=3.0,
            warmup_days=49,
        )

        self.assertEqual(config.fast_period, 21)
        self.assertEqual(config.slow_period, 49)
        self.assertTrue(config.enable_trailing)
        self.assertEqual(config.trailing_deviation_percent, 3.0)

    def test_sma_crosses_match_completed_bar_semantics(self) -> None:
        self.assertTrue(crossed_above(10.0, 10.0, 11.0, 10.0))
        self.assertFalse(crossed_above(10.0, 9.0, 11.0, 10.0))
        self.assertTrue(crossed_below(10.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossed_below(9.0, 10.0, 8.0, 10.0))

    def test_trailing_price_initializes_and_only_moves_up(self) -> None:
        initial = initial_trailing_price(100.0, 3.0)
        self.assertAlmostEqual(initial, 97.0)
        self.assertAlmostEqual(advance_trailing_price(initial, 110.0, 3.0), 106.7)
        self.assertAlmostEqual(advance_trailing_price(106.7, 105.0, 3.0), 106.7)

    def test_trailing_exit_requires_source_crossunder(self) -> None:
        self.assertTrue(crossed_below_trailing_price(100.0, 97.0, 96.0, 98.0))
        self.assertFalse(crossed_below_trailing_price(96.0, 97.0, 95.0, 98.0))
        self.assertFalse(crossed_below_trailing_price(100.0, 97.0, 99.0, 98.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = TrailingStopLossDualMovingAverageConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            enable_trailing=strategy["enable_trailing"],
            trailing_deviation_percent=strategy["trailing_deviation_percent"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period)
        self.assertGreater(config.trailing_deviation_percent, 0.0)
        self.assertLessEqual(config.trailing_deviation_percent, 100.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trailing_stop_loss_dual_moving_average_strategy import strategy as _module
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import TrailingStopLossDualMovingAverage as _Strategy
from strategies.trailing_stop_loss_dual_moving_average_strategy.strategy import TrailingStopLossDualMovingAverageConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTR = "X-PERP.BINANCE"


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
    stub = _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    return stub


_PRICE = 100.0


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, _PRICE)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=_PRICE)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (_PRICE * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "trailing-stop-loss-dual-moving-average-strategy"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage == 10.0 and strategy.config.max_equivalent_leverage == 10.0
    # 1 ETH x median ETHUSDT close 1860.57 (2026-05-22..2026-08-20) / (100000 x 10).
    assert strategy.config.order_fraction == pytest.approx(1860.57 / 1_000_000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short, id="P-1",
                              quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, **(cfg or {})})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      net_position=lambda i: 1.0 if live["long"] else (-1.0 if live["short"] else 0.0)),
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
        if hasattr(_Strategy, name) and name not in extra:
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]



def _s(cross=None, **kw):
    stub, calls, live = _stub(cfg={"bar_type": "BT"}, **kw)
    stub._submit_entry = lambda price: calls.append(("enter", _Side.BUY))
    stub._close_position = lambda: calls.append(("close", True))
    stub._update_averages = lambda close: None
    stub._reset_trailing_state = lambda: None
    stub.trailing_price = None
    # (previous_fast, previous_slow, fast) against slow 10: bullish, bearish or no cross.
    previous_fast, previous_slow, fast = {"up": (10.0, 10.0, 11.0), "down": (10.0, 10.0, 9.0)}.get(
        cross, (12.0, 10.0, 11.0),
    )
    stub.previous_fast, stub.previous_slow = previous_fast, previous_slow
    stub.fast_sma = _NS(value=fast)
    stub.slow_sma = _NS(value=10.0)
    return stub, calls, live


def test_bullish_cross_enters_when_flat():
    stub, calls, _ = _s(cross="up")
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert calls == [("enter", _Side.BUY)]


def test_bullish_cross_does_not_add():
    stub, calls, _ = _s(cross="up", long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(cross="up", pending=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert not _entries(calls)


def test_loss_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=90.01, close=95.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.1, low=90.0, close=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub2_calls = len(calls)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert stub._exit_pending and not _entries(calls[stub2_calls:])
    live["pending"] = False
    stub.previous_fast, stub.previous_slow, stub.fast_sma.value = 10.0, 10.0, 11.0
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=180.01, close=190.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.1, low=180.0, close=190.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
