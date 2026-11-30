from __future__ import annotations

import ast
from collections import deque
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_sma_momentum_strategy.strategy import DualSmaMomentumStrategy
from strategies.dual_sma_momentum_strategy.strategy import DualSmaMomentumStrategyConfig
from strategies.dual_sma_momentum_strategy import strategy as strategy_module


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_ROOT
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DualSmaMomentumStrategy
CONFIG_CLS = DualSmaMomentumStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "dual-sma-momentum-strategy"
# Legacy fixed 1 ETH at the benchmark-window median close 1860.175 on 100000 USDT.
LEGACY_NOTIONAL = 0.0186018
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.03},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]


class DualSmaMomentumStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "dual_sma_momentum_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualSmaMomentumStrategy)
        self.assertIs(descriptor.config_cls, DualSmaMomentumStrategyConfig)

    def test_default_config_preserves_source_numbers_and_daily_bar(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualSmaMomentumStrategyConfig, payload["strategy"])

        self.assertEqual(config.fast_sma_length, payload["strategy"]["fast_sma_length"])
        self.assertLess(config.fast_sma_length, config.slow_sma_length)
        self.assertEqual(config.slow_sma_length, 45)
        self.assertEqual(config.order_fraction, 0.0186018)
        self.assertEqual(config.warmup_days, 46)
        self.assertTrue(str(config.bar_type).endswith("1-DAY-LAST-EXTERNAL"))

    def test_signal_requires_simultaneous_cross_above_both_smas(self) -> None:
        signal = DualSmaMomentumStrategy._signal_direction(
            close=106.0,
            fast_sma=104.0,
            slow_sma=105.0,
            previous_close=100.0,
            previous_fast_sma=101.0,
            previous_slow_sma=102.0,
        )
        self.assertEqual(signal, OrderSide.BUY)

        signal = DualSmaMomentumStrategy._signal_direction(
            close=103.0,
            fast_sma=102.0,
            slow_sma=105.0,
            previous_close=100.0,
            previous_fast_sma=101.0,
            previous_slow_sma=102.0,
        )
        self.assertIsNone(signal)

    def test_signal_requires_simultaneous_cross_below_both_smas(self) -> None:
        signal = DualSmaMomentumStrategy._signal_direction(
            close=94.0,
            fast_sma=96.0,
            slow_sma=95.0,
            previous_close=100.0,
            previous_fast_sma=99.0,
            previous_slow_sma=98.0,
        )
        self.assertEqual(signal, OrderSide.SELL)

        signal = DualSmaMomentumStrategy._signal_direction(
            close=97.0,
            fast_sma=98.0,
            slow_sma=95.0,
            previous_close=100.0,
            previous_fast_sma=99.0,
            previous_slow_sma=98.0,
        )
        self.assertIsNone(signal)

    def test_signal_uses_pine_touch_semantics(self) -> None:
        self.assertEqual(
            DualSmaMomentumStrategy._signal_direction(
                close=103.0,
                fast_sma=101.0,
                slow_sma=102.0,
                previous_close=100.0,
                previous_fast_sma=100.0,
                previous_slow_sma=100.0,
            ),
            OrderSide.BUY,
        )

    def test_previous_day_stop_reference_matches_source_direction(self) -> None:
        self.assertEqual(
            DualSmaMomentumStrategy._source_stop_price(OrderSide.SELL, 90.0, 110.0),
            90.0,
        )
        self.assertEqual(
            DualSmaMomentumStrategy._source_stop_price(OrderSide.BUY, 90.0, 110.0),
            110.0,
        )

    def test_sma_uses_trailing_arithmetic_mean(self) -> None:
        values = deque([1.0, 2.0, 3.0, 4.0], maxlen=4)

        self.assertEqual(DualSmaMomentumStrategy._sma(values, 3), 3.0)
        self.assertIsNone(DualSmaMomentumStrategy._sma(values, 5))

    def test_marketplace_keeps_assigned_identity(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(marketplace["slug"], "dual-sma-momentum-strategy")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    Strategy._trade(stub, OrderSide.BUY, _bar(102.0, 98.0, 101.0), 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"], state["pending"] = [], True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_entry_quantity_is_one_managed_order_not_double():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        _qty=lambda price: 0.25,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=submitted.append,
    )
    Strategy._enter(stub, OrderSide.SELL, 100.0)
    assert submitted == [{"instrument_id": INSTRUMENT, "order_side": OrderSide.SELL,
                          "quantity": 0.25}]


def test_stop_loss_boundary_cancels_closes_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    Strategy._trade(stub, OrderSide.SELL, _bar(101.0, 90.01, 95.0), 95.0)
    assert calls == [("close", INSTRUMENT, True)]  # reversal close, not the stop
    stub2, calls2, _ = _stub(long=True, avg_px_open=100.0)
    Strategy._trade(stub2, OrderSide.SELL, _bar(101.0, 90.0, 95.0), 95.0)
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True and stub2._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    Strategy._trade(stub, None, _bar(110.0, 99.0, 105.0), 105.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy._trade(stub, None, _bar(101.0, 99.0, 100.0), 100.0)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    Strategy._trade(stub, OrderSide.BUY, _bar(101.0, 99.0, 100.0), 100.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy._trade(stub, OrderSide.BUY, _bar(101.0, 99.0, 100.0), 100.0)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True)
    Strategy._trade(stub, OrderSide.BUY, _bar(101.0, 99.0, 100.0), 100.0)
    assert calls == []


if __name__ == "__main__":
    unittest.main()
