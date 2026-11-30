from __future__ import annotations

import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from pathlib import Path as _StrategiesPath
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.post_open_breakout_atr.strategy import PostOpenBreakoutAtr
from strategies.post_open_breakout_atr.strategy import PostOpenBreakoutAtrConfig
from strategies.post_open_breakout_atr.strategy import dynamic_exit_prices
from strategies.post_open_breakout_atr.strategy import source_open_window


class PostOpenBreakoutAtrTest(unittest.TestCase):
    def test_source_defaults_are_representable(self) -> None:
        config = PostOpenBreakoutAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.bb_period, 14)
        self.assertEqual(config.bb_std_multiplier, 1.5)
        self.assertEqual(config.ema_period, 10)
        self.assertEqual(config.ema_long_period, 200)
        self.assertEqual(config.rsi_period, 7)
        self.assertEqual(config.rsi_threshold, 30.0)
        self.assertEqual(config.adx_period, 7)
        self.assertEqual(config.adx_smoothing, 7)
        self.assertEqual(config.adx_threshold, 10.0)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.stop_loss_multiplier, 2.0)
        self.assertEqual(config.take_profit_multiplier, 4.0)
        self.assertEqual(config.resistance_lookback, 20)
        self.assertEqual(config.consolidation_tolerance, 0.01)

    def test_source_open_windows_use_utc_bar_time(self) -> None:
        self.assertTrue(source_open_window(datetime(2026, 1, 1, 8, 0, tzinfo=UTC)))
        self.assertTrue(source_open_window(datetime(2026, 1, 1, 15, 30, tzinfo=UTC)))
        self.assertTrue(source_open_window(datetime(2026, 1, 1, 18, 59, tzinfo=UTC)))
        self.assertFalse(source_open_window(datetime(2026, 1, 1, 15, 0, tzinfo=UTC)))
        self.assertFalse(source_open_window(datetime(2026, 1, 1, 19, 0, tzinfo=UTC)))

    def test_dynamic_exit_prices_preserve_source_direction(self) -> None:
        self.assertEqual(dynamic_exit_prices(100.0, 5.0, 2.0, 4.0), (90.0, 120.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = PostOpenBreakoutAtrConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_one_config_and_strategy(self) -> None:
        descriptor = resolve_strategy("post_open_breakout_atr", strategies_root=_StrategiesPath(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, PostOpenBreakoutAtrConfig)
        self.assertIs(descriptor.strategy_cls, PostOpenBreakoutAtr)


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

from strategies.post_open_breakout_atr import strategy as strategy_module  # noqa: E402
from strategies.post_open_breakout_atr.strategy import PostOpenBreakoutAtr as _V3Strategy  # noqa: E402
from strategies.post_open_breakout_atr.strategy import PostOpenBreakoutAtrConfig as _V3Config  # noqa: E402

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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01861)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_multiplier": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])
STOP = 5.0
LOW_BREACH = 100.0 * (1 - STOP / 100.0)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=1.0)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), current_atr=1.0, protective_orders=[],
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=STOP),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_indicators=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)),
        _replace_protective_orders=lambda close, atr: calls.append(("protect", close)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def test_v3_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=True)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_v3_long_refreshes_reduce_only_protection_inside_stop_band():
    stub, calls, _ = _bar_stub(long=True, signal=True)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == [("protect", 100.0)]


def test_v3_long_stop_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True


def test_v3_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    stub.current_atr = None
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT_ID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_protective_orders_are_reduce_only_and_sized_from_position():
    orders = []
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT_ID, stop_loss_multiplier=2.0,
                                         take_profit_multiplier=4.0),
        instrument=SimpleNamespace(make_price=lambda value: value),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=0.37)]),
        cancel_all_orders=lambda i: None,
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: orders.append(("stop", kw)) or kw,
            limit=lambda **kw: orders.append(("limit", kw)) or kw,
            create_list=lambda items: items,
        ),
        submit_order_list=lambda items: None,
        protective_orders=[],
    )
    _V3Strategy._replace_protective_orders(stub, 100.0, 1.0)
    assert [kind for kind, _ in orders] == ["stop", "limit"]
    for _, kw in orders:
        assert kw["reduce_only"] is True and kw["quantity"] == 0.37
        assert kw["order_side"] == _OrderSide.SELL


if __name__ == "__main__":
    unittest.main()
