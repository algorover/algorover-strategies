import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vwap_strategy import VwapStrategy, VwapStrategyConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(*, high: float, low: float, close: float, volume: float, index: int) -> Bar:
    ts = (index + 1) * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class VwapStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = VwapStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            period=14,
            take_profit_pct=3.0,
            stop_loss_pct=1.0,
        )
        strategy = VwapStrategy(config)
        self.assertEqual(strategy.config.period, 14)
        self.assertEqual(strategy.config.take_profit_pct, 3.0)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)

    def test_cumulative_vwap_crosses_in_source_directions(self):
        strategy = VwapStrategy(
            VwapStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        self.assertEqual(
            strategy._advance(_bar(high=101, low=99, close=100, volume=10, index=0)),
            (False, False),
        )
        self.assertEqual(
            strategy._advance(_bar(high=111, low=109, close=110, volume=10, index=1)),
            (True, False),
        )
        self.assertEqual(
            strategy._advance(_bar(high=91, low=89, close=90, volume=10, index=2)),
            (False, True),
        )

    def test_exit_thresholds_match_source_defaults(self):
        common = {
            "entry_price": 100.0,
            "take_profit_pct": 3.0,
            "stop_loss_pct": 1.0,
        }
        self.assertTrue(VwapStrategy.exit_triggered(close=103.0, is_long=True, **common))
        self.assertTrue(VwapStrategy.exit_triggered(close=99.0, is_long=True, **common))
        self.assertTrue(VwapStrategy.exit_triggered(close=97.0, is_long=False, **common))
        self.assertTrue(VwapStrategy.exit_triggered(close=101.0, is_long=False, **common))
        self.assertFalse(VwapStrategy.exit_triggered(close=100.0, is_long=True, **common))

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = VwapStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            period=values["period"],
            take_profit_pct=values["take_profit_pct"],
            stop_loss_pct=values["stop_loss_pct"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.take_profit_pct, 0.0)
        self.assertGreater(config.stop_loss_pct, 0.0)
        self.assertLessEqual(config.order_fraction, 1.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_strategy import strategy as _module
from strategies.vwap_strategy.strategy import VwapStrategy as _Strategy
from strategies.vwap_strategy.strategy import VwapStrategyConfig as _Config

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
    assert event["strategy_slug"] == "vwap-strategy"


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
    assert profile["shorting_required"] is True
    # Source sizing mapping: notional_fraction 0.3 -> leverage 1 x order_fraction 0.3.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.3)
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
             "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short)] if (long or short) and record else []}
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
    assert h._guard(_hbar(100.0 * (1 - _PCT / 100) + 0.01, open_=100.0)) is False and calls == []
    assert h._guard(_hbar(100.0 * (1 - _PCT / 100), open_=100.0)) is True
    assert calls == [("cancel",), ("close", True)] and h._exit_pending
    _hflat(live)
    live["pending"] = True
    assert h._guard(_hbar()) is True and not _hopens(calls)
    live["pending"] = False
    assert h._guard(_hbar()) is False and not h._exit_pending and not _hopens(calls)


def test_restart_rebuilds_loss_exit_from_avg_px_open():
    h, calls, live = _harness(long=True, avg=200.0)
    a = 200.0
    assert h._guard(_hbar(a * (1 - _PCT / 100) + 0.01, open_=a)) is False and calls == []
    assert h._guard(_hbar(a * (1 - _PCT / 100), open_=a)) is True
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
    h, calls, live = _harness(pending=True, signal=(True, False))
    h.on_bar(_hbar())
    assert not _hopens(calls)


def test_flat_entry_signal_opens_through_sizing_path():
    h, calls, live = _harness(signal=(True, False))
    h.on_bar(_hbar())
    assert _hopens(calls) == [("market", _Side.BUY)]


def test_short_loss_exit_at_boundary():
    h, calls, live = _harness(short=True)
    assert h._guard(_hbar(100.0 * (1 + _PCT / 100) - 0.01, open_=100.0)) is False and calls == []
    assert h._guard(_hbar(100.0 * (1 + _PCT / 100), open_=100.0)) is True
    assert calls == [("cancel",), ("close", True)]


def test_deferred_reversal_opens_only_when_flat_without_pending():
    h, calls, live = _harness(short=True)
    closed = _NS(instrument_id=h.config.instrument_id)
    h._deferred_entry = (_Side.BUY, 100.0)
    h.on_position_closed(closed)  # still open -> no entry
    assert not _hopens(calls)
    _hflat(live)
    live["pending"] = True
    h._deferred_entry = (_Side.BUY, 100.0)
    h.on_position_closed(closed)  # pending order -> no entry
    assert not _hopens(calls)
    live["pending"] = False
    h._deferred_entry = (_Side.BUY, 100.0)
    h._exit_pending = True
    h.on_position_closed(closed)  # exit latch active -> no entry
    assert not _hopens(calls)
    h._exit_pending = False
    h._deferred_entry = (_Side.BUY, 100.0)
    h.on_position_closed(closed)
    assert _hopens(calls) == [("market", _Side.BUY)]



def test_reversal_closes_first_and_defers_entry():
    h, calls, live = _harness(long=True, signal=(False, True))
    h.on_bar(_hbar(100.0))
    assert calls == [("close", True)] and h._deferred_entry == (_Side.SELL, 100.0)
    _hflat(live)
    h.on_position_closed(_NS(instrument_id=h.config.instrument_id))
    assert _hopens(calls) == [("market", _Side.SELL)]


def test_take_profit_closes_reduce_only():
    h, calls, live = _harness(long=True, signal=(False, False))
    tp = _v3_preset()["strategy"]["take_profit_pct"]
    h.on_bar(_hbar(100.0 * (1 + tp / 100)))
    assert calls == [("close", True)]


def test_stop_bar_does_not_reverse():
    h, calls, live = _harness(long=True, signal=(False, True))
    h.on_bar(_hbar(100.0 * (1 - _PCT / 100), open_=100.0))
    assert calls == [("cancel",), ("close", True)] and h._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
