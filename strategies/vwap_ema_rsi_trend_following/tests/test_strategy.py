import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_ema_rsi_trend_following import VwapEmaRsiTrendFollowing
from strategies.vwap_ema_rsi_trend_following import VwapEmaRsiTrendFollowingConfig
from strategies.vwap_ema_rsi_trend_following.strategy import entry_signal
from strategies.vwap_ema_rsi_trend_following.strategy import exit_levels


class VwapEmaRsiTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = VwapEmaRsiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_length=15,
            rsi_length=14,
            rsi_overbought=45.0,
            stop_loss_pct=0.5,
            take_profit_pct=3.5,
            trailing_stop_pct=1.0,
        )
        strategy = VwapEmaRsiTrendFollowing(config)
        self.assertEqual(strategy.config.ema_length, 15)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.rsi_overbought, 45.0)

    def test_signal_preserves_long_direction_and_strict_thresholds(self):
        self.assertTrue(entry_signal(101.0, 100.0, 99.0, 46.0, 45.0))
        self.assertFalse(entry_signal(99.0, 100.0, 98.0, 46.0, 45.0))
        self.assertFalse(entry_signal(101.0, 100.0, 99.0, 45.0, 45.0))

    def test_exit_levels_use_fixed_and_trailing_protection(self):
        stop, take_profit = exit_levels(100.0, 104.0, 0.5, 3.5, 1.0)
        self.assertAlmostEqual(stop, 102.96)
        self.assertAlmostEqual(take_profit, 103.5)
        initial_stop, _ = exit_levels(100.0, 100.0, 0.5, 3.5, 1.0)
        self.assertAlmostEqual(initial_stop, 99.5)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = VwapEmaRsiTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ema_length=strategy_data["ema_length"],
            rsi_length=strategy_data["rsi_length"],
            rsi_overbought=strategy_data["rsi_overbought"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            take_profit_pct=strategy_data["take_profit_pct"],
            trailing_stop_pct=strategy_data["trailing_stop_pct"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, max(config.ema_length, config.rsi_length + 1))

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("vwap_ema_rsi_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, VwapEmaRsiTrendFollowing)
        self.assertIs(resolved.config_cls, VwapEmaRsiTrendFollowingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_ema_rsi_trend_following import strategy as _module
from strategies.vwap_ema_rsi_trend_following.strategy import VwapEmaRsiTrendFollowing as _Strategy
from strategies.vwap_ema_rsi_trend_following.strategy import VwapEmaRsiTrendFollowingConfig as _Config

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
    assert event["strategy_slug"] == "vwap-ema-rsi-trend-following"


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
    {"stop_loss_pct": 0.001},
    {"trailing_stop_pct": 100.0},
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
    # Source sizing mapping: percent-of-equity notional_fraction 0.3 at venue leverage 1
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000.0 * 0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["trailing_stop_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "stop_orders": [],
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: ([1] if live["pending"] else []) + live["stop_orders"],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _e(*, signal=False, **kw):
    stub, calls, live = _stub(methods=("_avg_entry",), **kw)
    stub._update_indicators = lambda bar: 90.0 if signal else 110.0
    stub._ema_value = 95.0
    stub._rsi_value = 60.0
    stub._entry_price = None
    stub._highest_price = None
    stub._quantity = lambda price: 1.0
    stub.order_factory = _NS(market=lambda **k: k)
    stub.submit_order = lambda order: calls.append(("enter", order["order_side"]))
    return stub, calls, live


def test_flat_signal_enters_and_records_levels():
    stub, calls, _ = _e(signal=True)
    _Strategy.on_bar(stub, _mbar(close=100.0, high=101.0))
    assert calls == [("enter", _Side.BUY)]
    assert stub._entry_price == 100.0 and stub._highest_price == 101.0


def test_pending_order_blocks_entry():
    stub, calls, _ = _e(signal=True, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_fixed_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _e(long=True)
    stub._entry_price = stub._highest_price = 100.0
    _Strategy.on_bar(stub, _mbar(high=100.0, low=99.51, close=99.8))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0, low=99.5, close=99.8))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending


def test_take_profit_closes_without_latch():
    stub, calls, _ = _e(long=True)
    stub._entry_price = stub._highest_price = 100.0
    _Strategy.on_bar(stub, _mbar(high=103.5, low=103.0, close=103.2))
    assert calls == [("close", True)] and not stub._exit_pending


def test_restart_rebuilds_levels_from_avg_px_open():
    stub, calls, _ = _e(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.0, low=199.01, close=199.5))
    assert calls == [] and stub._entry_price == 200.0
    _Strategy.on_bar(stub, _mbar(high=200.0, low=199.0, close=199.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _e(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
