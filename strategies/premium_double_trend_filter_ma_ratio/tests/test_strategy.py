import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from pathlib import Path as _StrategiesPath
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.premium_double_trend_filter_ma_ratio import (
    PremiumDoubleTrendFilterMaRatio,
    PremiumDoubleTrendFilterMaRatioConfig,
)
from strategies.premium_double_trend_filter_ma_ratio.strategy import (
    crossed_above,
    crossed_below,
    percentile_rank,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = PremiumDoubleTrendFilterMaRatioConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            fast_length=10,
            slow_length=50,
            oscillator_threshold_buy=10,
            oscillator_threshold_sell=90,
            bb_length=20,
            bb_source="close",
            bb_deviation=2.0,
            bb_width_threshold=30,
            use_bb_filter=True,
            use_trend_filter=True,
            trend_filter_period_1=50,
            trend_filter_period_2=200,
            use_second_trend_filter=True,
            use_exit_strategies=True,
            use_take_profit=True,
            take_profit_ticks=150,
            use_stop_loss=True,
            stop_loss_ticks=100,
            use_combined_exit=True,
            combined_exit_ticks=50,
            use_time_filter=False,
            start_hour=8,
            end_hour=16,
        )
        strategy = PremiumDoubleTrendFilterMaRatio(config)
        self.assertEqual(strategy._effective_exit_ticks(OrderSide.BUY), (50, 50))
        self.assertEqual(strategy._effective_exit_ticks(OrderSide.SELL), (150, 100))

    def test_percentile_rank_uses_strict_prior_comparisons(self) -> None:
        self.assertAlmostEqual(percentile_rank(3.0, (1.0, 3.0, 2.0), 3), 200.0 / 3.0)
        self.assertIsNone(percentile_rank(3.0, (1.0, 2.0), 3))

    def test_crossing_helpers_match_pine_boundaries(self) -> None:
        self.assertTrue(crossed_above(10.0, 12.0, 10.0))
        self.assertFalse(crossed_above(11.0, 12.0, 10.0))
        self.assertTrue(crossed_below(90.0, 89.0, 90.0))
        self.assertFalse(crossed_below(89.0, 88.0, 90.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = PremiumDoubleTrendFilterMaRatioConfig(**values)
        PremiumDoubleTrendFilterMaRatio(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("premium_double_trend_filter_ma_ratio", strategies_root=_StrategiesPath(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, PremiumDoubleTrendFilterMaRatio)
        self.assertIs(descriptor.config_cls, PremiumDoubleTrendFilterMaRatioConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402,F401
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402,F401
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.premium_double_trend_filter_ma_ratio import strategy as strategy_module  # noqa: E402
from strategies.premium_double_trend_filter_ma_ratio.strategy import PremiumDoubleTrendFilterMaRatio as _V3Strategy  # noqa: E402
from strategies.premium_double_trend_filter_ma_ratio.strategy import PremiumDoubleTrendFilterMaRatioConfig as _V3Config  # noqa: E402


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.premium_double_trend_filter_ma_ratio.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"use_stop_loss": False}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])
STOP = 5.0


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01)),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=STOP,
                               use_exit_strategies=True, use_take_profit=True, take_profit_ticks=150,
                               use_stop_loss=True, stop_loss_ticks=500, use_combined_exit=False,
                               combined_exit_ticks=50),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _signals=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _protected=lambda: False,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_effective_exit_ticks"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


LOW_BREACH = 100.0 * (1 - STOP / 100.0)
HIGH_BREACH = 100.0 * (1 + STOP / 100.0)
LONG = (True, False)
SHORT = (False, True)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT_ID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.5)
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    _V3Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=LONG)
    _V3Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _V3Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    # A fresh instance holding a restored position has no local stop state: the stop is
    # derived from the cached avg_px_open, so it holds inside the band and exits past it.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT_ID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_live_venue_stop_order_suppresses_rebuilt_bar_stop():
    stub, calls, _ = _bar_stub(long=True)
    stub._protected = lambda: True
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH - 1.0, 100.0))
    assert calls == []


def test_v3_long_combined_exit_tightens_rebuilt_stop():
    stub, calls, _ = _bar_stub(long=True)
    stub.config.use_combined_exit = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_entry_bracket_children_are_reduce_only_and_sized():
    captured = {}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, use_take_profit=True, take_profit_ticks=150,
                               use_stop_loss=True, stop_loss_ticks=100, use_combined_exit=True,
                               combined_exit_ticks=50),
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                   make_price=lambda value: round(value, 2)),
        _qty=lambda price: captured.setdefault("sized_at", price) and 2.0,
        order_factory=SimpleNamespace(bracket=lambda **kw: captured.update(kw) or "list"),
        submit_order_list=lambda order_list: captured.setdefault("submitted", order_list),
    )
    stub._effective_exit_ticks = MethodType(_V3Strategy._effective_exit_ticks, stub)
    _V3Strategy._enter(stub, _OrderSide.SELL, 100.0)
    assert captured["sized_at"] == 100.0 and captured["quantity"] == 2.0
    assert captured["sl_trigger_price"] == 101.0 and captured["tp_price"] == 98.5
    assert captured["submitted"] == "list"


if __name__ == "__main__":
    unittest.main()
