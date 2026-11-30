from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_ao_synergistic_trend_following as strategy_package
from strategies.rsi_ao_synergistic_trend_following.strategy import AwesomeOscillator
from strategies.rsi_ao_synergistic_trend_following.strategy import RsiAoSynergisticTrendFollowingConfig
from strategies.rsi_ao_synergistic_trend_following.strategy import source_buy_signal
from strategies.rsi_ao_synergistic_trend_following.strategy import protective_levels


class SourceBehaviorTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiAoSynergisticTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=14,
            ao_short_period=5,
            ao_long_period=34,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            warmup_days=2,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.ao_short_period, 5)
        self.assertEqual(config.ao_long_period, 34)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertEqual(config.stop_loss_pct, 1.0)

    def test_buy_signal_uses_negative_ao_and_prior_rsi(self) -> None:
        self.assertTrue(source_buy_signal(ao=-0.01, previous_rsi=50.01))
        self.assertFalse(source_buy_signal(ao=0.0, previous_rsi=50.01))
        self.assertFalse(source_buy_signal(ao=-0.01, previous_rsi=50.0))

    def test_awesome_oscillator_uses_midpoint_smas(self) -> None:
        indicator = AwesomeOscillator(short_period=2, long_period=3)
        indicator.update(2.0, 0.0)
        indicator.update(4.0, 0.0)
        self.assertFalse(indicator.initialized)
        indicator.update(6.0, 0.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 0.5)

    def test_protective_levels_preserve_source_percentages(self) -> None:
        take_profit, stop_loss = protective_levels(
            reference_price=100.0,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
        )
        self.assertEqual((take_profit, stop_loss), (102.0, 99.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = RsiAoSynergisticTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            rsi_period=values["rsi_period"],
            ao_short_period=values["ao_short_period"],
            ao_long_period=values["ao_long_period"],
            take_profit_pct=values["take_profit_pct"],
            stop_loss_pct=values["stop_loss_pct"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
            trade_start_ns=values["trade_start_ns"],
        )
        self.assertLess(config.ao_short_period, config.ao_long_period)
        self.assertGreater(config.take_profit_pct, 0.0)
        self.assertGreater(config.stop_loss_pct, 0.0)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_ao_synergistic_trend_following import strategy as _module
from strategies.rsi_ao_synergistic_trend_following.strategy import RsiAoSynergisticTrendFollowingStrategy as _Strategy
from strategies.rsi_ao_synergistic_trend_following.strategy import RsiAoSynergisticTrendFollowingConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rsi-ao-synergistic-trend-following"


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


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.0001},
    {'max_total_exposure_fraction': 1.5},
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
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061133)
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


# --- resting reduce-only protection, restart guard and latch ------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.enums import OrderType as _OrderType

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, orders=(), inflight=()):
    calls = []
    state = {"long": long, "short": short, "orders": list(orders), "inflight": list(inflight),
             "positions": [_NS(avg_px_open=avg, quantity=1.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, log=_NS(warning=lambda m: None),
        instrument=_NS(make_price=lambda p: p),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: list(state["orders"]),
                  orders_inflight=lambda **kw: list(state["inflight"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        cancel_order=lambda o: calls.append(("cancel_order",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        submit_order=lambda o: calls.append(("submit", o)),
        order_factory=_NS(
            stop_market=lambda **kw: ("stop_market", kw),
            limit=lambda **kw: ("limit", kw),
            market=lambda **kw: ("market", kw),
        ),
        _exit_pending=False,
    )
    stub._submit_protection = lambda quantity, entry: calls.append(("protect", entry))
    for name in ("_restart_guard", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_STOP = _NS(is_reduce_only=True, order_type=_OrderType.STOP_MARKET)
_TAKE = _NS(is_reduce_only=True, order_type=_OrderType.LIMIT)


def test_protective_orders_are_reduce_only_from_entry():
    stub, calls, _ = _gstub()
    stub._submit_protection = _MethodType(_Strategy._submit_protection, stub)
    stub._submit_protection(1.0, 100.0)
    submitted = [c[1] for c in calls if c[0] == "submit"]
    kinds = {kind: kw for kind, kw in submitted}
    assert set(kinds) == {"stop_market", "limit"}
    assert all(kw["reduce_only"] is True for kw in kinds.values())
    assert all(kw["order_side"] == _Side.SELL for kw in kinds.values())
    assert kinds["stop_market"]["trigger_price"] == pytest.approx(99.0)
    assert kinds["limit"]["price"] == pytest.approx(102.0)


def test_flat_account_has_nothing_to_guard():
    stub, calls, _ = _gstub()
    assert stub._restart_guard(100.0) is False and calls == []


def test_existing_or_inflight_stop_is_not_duplicated():
    stub, calls, _ = _gstub(long=True, orders=[_STOP, _TAKE])
    assert stub._restart_guard(100.0) is False and calls == []
    stub, calls, _ = _gstub(long=True, inflight=[object()])
    assert stub._restart_guard(100.0) is False and calls == []


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0, orders=[_TAKE])
    assert stub._restart_guard(199.0) is False
    assert calls == [("cancel_order",), ("protect", 200.0)]


def test_restart_with_crossed_stop_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=200.0)
    assert stub._restart_guard(198.0) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], orders=[_TAKE])
    assert stub._restart_guard(150.0) is True and stub._exit_pending
    state["orders"] = []
    assert stub._restart_guard(150.0) is False and not stub._exit_pending


def test_restart_without_record_or_short_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    assert stub._restart_guard(100.0) is True
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _gstub(short=True)
    assert stub._restart_guard(100.0) is True
    assert calls == [("cancel",), ("close", True)]


def test_on_bar_latch_skips_orders_but_keeps_indicators():
    seen = []
    stub = _NS(config=_NS(bar_type="BT", trade_start_ns=0), instrument=object(),
               _restart_guard=lambda close: True,
               _process_bar=lambda bar, allow_orders: seen.append(allow_orders))
    bar = _NS(bar_type="BT", ts_event=5, close=_NS(as_double=lambda: 100.0))
    _Strategy.on_bar(stub, bar)
    assert seen == [False]
    stub._restart_guard = lambda close: False
    _Strategy.on_bar(stub, bar)
    assert seen == [False, True]


def test_entry_uses_managed_sizing_and_skips_rejection():
    stub, calls, _ = _gstub()
    stub._reference_price = None
    stub._qty = lambda price: None
    _Strategy._submit_long_entry(stub, 100.0)
    assert calls == []
    stub._qty = lambda price: 2.5
    _Strategy._submit_long_entry(stub, 100.0)
    (kind, kw), = [c[1] for c in calls if c[0] == "submit"]
    assert kind == "market" and kw["quantity"] == 2.5 and kw["order_side"] == _Side.BUY



def test_position_open_uses_signal_close_and_close_cancels_pair():
    stub, calls, _ = _gstub()
    stub._reference_price = 100.0
    event = _NS(instrument_id=_INSTRUMENT, signed_qty=1.0, quantity=1.0, avg_px_open=101.0)
    _Strategy.on_position_opened(stub, event)
    assert calls == [("protect", 100.0)] and stub._reference_price is None
    _Strategy.on_position_opened(stub, event)
    assert calls[-1] == ("protect", 101.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("cancel",)
