import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.vwap_mtf_stock_strategy import (
    VwapMtfStockStrategy,
    VwapMtfStockStrategyConfig,
)
from strategies.vwap_mtf_stock_strategy.strategy import _SignalState


class SignalStateTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = VwapMtfStockStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=27,
            multiplier=0.0,
        )
        strategy = VwapMtfStockStrategy(config)
        self.assertEqual(config.length, 27)
        self.assertEqual(config.multiplier, 0.0)
        self.assertIsInstance(strategy, VwapMtfStockStrategy)

    def test_upper_cross_returns_stop_above_signal_high(self) -> None:
        state = _SignalState(length=2, multiplier=0.0)
        hour = 3_600_000_000_000
        self.assertIsNone(
            state.update(
                open_price=10.0,
                high=10.0,
                low=10.0,
                close=10.0,
                volume=1.0,
                timestamp_ns=0,
                tick_size=0.1,
            ),
        )
        ready = state.update(
            open_price=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=1.0,
            timestamp_ns=hour,
            tick_size=0.1,
        )
        self.assertIsNotNone(ready)
        crossed = state.update(
            open_price=20.0,
            high=20.0,
            low=20.0,
            close=20.0,
            volume=1.0,
            timestamp_ns=2 * hour,
            tick_size=0.1,
        )
        self.assertIsNotNone(crossed)
        assert crossed is not None
        self.assertAlmostEqual(crossed[0], 20.1)
        self.assertFalse(crossed[1])

    def test_lower_cross_below_weekly_vwap_exits(self) -> None:
        state = _SignalState(length=2, multiplier=0.0)
        hour = 3_600_000_000_000
        closes = [20.0, 20.0, 30.0, 5.0]
        result = None
        for index, close in enumerate(closes):
            result = state.update(
                open_price=close,
                high=close,
                low=close,
                close=close,
                volume=1.0,
                timestamp_ns=index * hour,
                tick_size=0.1,
            )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsNone(result[0])
        self.assertTrue(result[1])


class PresetTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = VwapMtfStockStrategyConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 7)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_mtf_stock_strategy import strategy as _module
from strategies.vwap_mtf_stock_strategy.strategy import VwapMtfStockStrategy as _Strategy
from strategies.vwap_mtf_stock_strategy.strategy import VwapMtfStockStrategyConfig as _Config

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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "vwap-mtf-stock-strategy"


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
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed 1 HYPE x HYPEUSDT 1d median 61.133 (2026-05-22..2026-08-20) = 61.133 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- V3 behaviour harness: real strategy logic, stubbed engine surfaces ------------

from nautilus_trader.model.data import Bar as _Bar
from nautilus_trader.model.objects import Price as _Price
from nautilus_trader.model.objects import Quantity as _Quantity

_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


class _Harness(_Strategy):
    portfolio = property(lambda self: self._t_pf)
    cache = property(lambda self: self._t_cache)
    order_factory = property(lambda self: self._t_factory)

    def cancel_all_orders(self, instrument_id, *args, **kwargs):
        self._t_calls.append(("cancel",))

    def close_all_positions(self, instrument_id, *args, reduce_only=True, **kwargs):
        self._t_calls.append(("close", reduce_only))

    def submit_order(self, order, *args, **kwargs):
        self._t_calls.append((order.kind, order.side))

    def unsubscribe_bars(self, *args, **kwargs):
        pass


def _harness(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, **overrides):
    h = _Harness(_v3_config(**overrides))
    live = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    h._t_calls = []
    h._t_pf = _NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"])
    h._t_cache = _NS(positions_open=lambda **kw: live["positions"],
                     orders_open=lambda **kw: [1] if live["pending"] else [],
                     orders_inflight=lambda **kw: [])
    h._t_factory = _NS(
        market=lambda **kw: _NS(kind="market", side=kw["order_side"]),
        stop_market=lambda **kw: _NS(kind="stop_market", side=kw["order_side"]),
    )
    h.instrument = _NS(make_price=lambda p: p, price_increment=_NS(as_double=lambda: 0.01), multiplier=1)
    setattr(h, "_quantity", lambda price: 1.0)
    if signal is not None:
        setattr(h, "_advance", lambda *args, **kwargs: signal)
    return h, h._t_calls, live


def _hbar(close=100.0, *, high=None, low=None, open_=None, ts=0):
    open_ = close if open_ is None else open_
    high = max(open_, close) + 1.0 if high is None else high
    low = min(open_, close) - 1.0 if low is None else low
    return _Bar(bar_type=_v3_config().bar_type, open=_Price.from_str(f"{open_:.4f}"),
                high=_Price.from_str(f"{high:.4f}"), low=_Price.from_str(f"{low:.4f}"),
                close=_Price.from_str(f"{close:.4f}"), volume=_Quantity.from_str("1"),
                ts_event=ts, ts_init=ts)


def _hflat(live):
    live.update(long=False, short=False, positions=[])


def _hopens(calls):
    return [c for c in calls if c[0] in ("market", "stop_market")]


def test_long_loss_exit_latches_reduce_only_until_flat():
    h, calls, live = _harness(long=True)
    assert h._guard(_hbar(100.0, low=100.0 * (1 - _PCT / 100) + 0.01)) is False and calls == []
    assert h._guard(_hbar(100.0, low=100.0 * (1 - _PCT / 100))) is True
    assert calls == [("cancel",), ("close", True)] and h._exit_pending
    _hflat(live)
    live["pending"] = True
    assert h._guard(_hbar()) is True and not _hopens(calls)
    live["pending"] = False
    assert h._guard(_hbar()) is False and not h._exit_pending and not _hopens(calls)


def test_restart_rebuilds_loss_exit_from_avg_px_open():
    h, calls, live = _harness(long=True, avg=200.0)
    a = 200.0
    assert h._guard(_hbar(a, low=a * (1 - _PCT / 100) + 0.01)) is False and calls == []
    assert h._guard(_hbar(a, low=a * (1 - _PCT / 100))) is True
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    h, calls, live = _harness(long=True, record=False)
    assert h._guard(_hbar()) is True
    assert calls == [("cancel",), ("close", True)] and h._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    h, calls, live = _harness(long=True)
    h._deferred_entry = (_Side.BUY, 100.0)
    h.on_stop()
    assert calls[:2] == [("cancel",), ("close", True)] and h._deferred_entry is None


def test_pending_order_blocks_entry():
    h, calls, live = _harness(pending=True, signal=(101.0, False, 99.0))
    h.on_bar(_hbar())
    assert not _hopens(calls)


def test_flat_entry_signal_opens_through_sizing_path():
    h, calls, live = _harness(signal=(101.0, False, 99.0))
    h.on_bar(_hbar())
    assert _hopens(calls) == [("stop_market", _Side.BUY)]


def test_buy_stop_entry_is_sized_at_trigger():
    h, calls, live = _harness(signal=(101.5, False, 99.0))
    seen = []
    h._quantity = lambda price: seen.append(price) or 1.0
    h.on_bar(_hbar(100.0))
    assert seen == [101.5] and _hopens(calls) == [("stop_market", _Side.BUY)]


def test_lower_cross_exit_closes_reduce_only_without_entry():
    h, calls, live = _harness(long=True, signal=(None, True, 99.0))
    h.on_bar(_hbar(100.0))
    assert calls == [("close", True)]


def test_stop_cancels_resting_entry_and_latches():
    h, calls, live = _harness(long=True, pending=True, signal=(101.0, False, 99.0))
    h.on_bar(_hbar(100.0, low=100.0 * (1 - _PCT / 100)))
    assert calls == [("cancel",), ("close", True)] and h._exit_pending and not _hopens(calls)


if __name__ == "__main__":
    unittest.main()
