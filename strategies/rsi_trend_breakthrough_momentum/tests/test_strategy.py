import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_trend_breakthrough_momentum import (
    RsiTrendBreakthroughMomentum,
    RsiTrendBreakthroughMomentumConfig,
)
from strategies.rsi_trend_breakthrough_momentum.strategy import (
    _simple_average,
    evaluate_signals,
)


class StrategyTests(unittest.TestCase):
    def test_simple_average_uses_only_requested_trailing_window(self):
        from collections import deque

        values = deque((1.0, 2.0, 3.0, 4.0), maxlen=10)
        self.assertEqual(_simple_average(values, 3), 3.0)

    def test_fmz_defaults_construct_explicitly(self):
        config = RsiTrendBreakthroughMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma21_length=21,
            ma55_length=55,
            ma144_length=144,
            rsi_length=13,
            rsi_avg_length=13,
            order_fraction=0.10,
            warmup_days=180,
        )
        strategy = RsiTrendBreakthroughMomentum(config)
        self.assertEqual(strategy.config.ma55_length, 55)
        self.assertEqual(strategy.config.rsi_length, 13)
        self.assertEqual(strategy.config.rsi_avg_length, 13)
        self.assertEqual(strategy.config.order_fraction, 0.10)

    def test_buy_signal_preserves_rising_rsi_and_higher_high_rules(self):
        buy, sell = evaluate_signals(
            highs=(100.0, 101.0, 102.0, 103.0),
            rsi_values=(51.0, 52.0, 53.0),
            rsi_average=50.0,
            close=110.0,
            ma55=105.0,
            previous_close=109.0,
            previous_ma55=104.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

    def test_buy_signal_rejects_non_rising_highs(self):
        buy, _ = evaluate_signals(
            highs=(100.0, 102.0, 101.0, 103.0),
            rsi_values=(51.0, 52.0, 53.0),
            rsi_average=50.0,
            close=110.0,
            ma55=105.0,
            previous_close=109.0,
            previous_ma55=104.0,
        )
        self.assertFalse(buy)

    def test_sell_signal_requires_downward_ma55_crossover(self):
        _, sell = evaluate_signals(
            highs=(),
            rsi_values=(),
            rsi_average=None,
            close=99.0,
            ma55=100.0,
            previous_close=101.0,
            previous_ma55=100.0,
        )
        self.assertTrue(sell)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RsiTrendBreakthroughMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertGreater(config.warmup_days, config.ma144_length)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "rsi_trend_breakthrough_momentum",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiTrendBreakthroughMomentum)
        self.assertIs(descriptor.config_cls, RsiTrendBreakthroughMomentumConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_trend_breakthrough_momentum import strategy as strategy_module
from strategies.rsi_trend_breakthrough_momentum.strategy import RsiTrendBreakthroughMomentum, RsiTrendBreakthroughMomentumConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-trend-breakthrough-momentum"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrendBreakthroughMomentum._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiTrendBreakthroughMomentumConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrendBreakthroughMomentum(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrendBreakthroughMomentum(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.1)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
                           ts_event=1_780_000_000_000_000_000)


def _bar_stub(*, long=False, short=False, pending=False, enter=False, exit_=False,
              avg_px_open=100.0, open_positions=None, **extra):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0, **{}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: (enter, exit_),
        _has_pending_orders=lambda: pending,
        _quantity=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"])),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name, value in extra.items():
        setattr(stub, name, value)
    for name in ("_avg_entry", "_loss_exit_hit", "_latch_exit", "_is_flat", "_enter_long"):
        setattr(stub, name, MethodType(getattr(RsiTrendBreakthroughMomentum, name), stub))
    return stub, calls, state


LOW_HIT = 100.0 * (100.0 - 10.0) / 100.0


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, LOW_HIT + 0.01, LOW_HIT + 0.5))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    stub, calls, _ = _bar_stub(long=True, enter=True)
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, LOW_HIT, LOW_HIT + 0.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_without_state_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(201.0, 2 * LOW_HIT, 2 * LOW_HIT + 1.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, enter=True)
    stub._exit_pending = True
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and ("submit", OrderSide.BUY) not in calls
    stub._has_pending_orders = lambda: False
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


def test_entry_sized_only_when_flat_without_pending():
    stub, calls, _ = _bar_stub(enter=True)
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY)]
    stub2, calls2, _ = _bar_stub(long=True, enter=True)
    RsiTrendBreakthroughMomentum.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    stub3, calls3, _ = _bar_stub(pending=True, enter=True)
    RsiTrendBreakthroughMomentum.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [] and calls3 == []


def test_sma_cross_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, exit_=True)
    RsiTrendBreakthroughMomentum.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
