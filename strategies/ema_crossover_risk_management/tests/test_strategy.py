import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_crossover_risk_management import (
    EmaCrossoverRiskManagement,
    EmaCrossoverRiskManagementConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EmaCrossoverRiskManagementConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_period=21,
            slow_period=50,
            stop_loss_ticks=40,
            take_profit_ticks=80,
            warmup_days=3,
        )
        EmaCrossoverRiskManagement(config)

    def test_cross_signal_preserves_direction(self):
        signal = EmaCrossoverRiskManagement._cross_signal
        self.assertEqual(signal(99.0, 100.0, 101.0, 100.0), (True, False))
        self.assertEqual(signal(101.0, 100.0, 99.0, 100.0), (False, True))
        self.assertEqual(signal(99.0, 100.0, 99.5, 100.0), (False, False))

    def test_exit_prices_preserve_tick_direction(self):
        prices = EmaCrossoverRiskManagement._exit_prices
        self.assertEqual(prices(100.0, 0.1, OrderSide.BUY, 40, 80), (96.0, 108.0))
        self.assertEqual(prices(100.0, 0.1, OrderSide.SELL, 40, 80), (104.0, 92.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = EmaCrossoverRiskManagementConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            stop_loss_ticks=strategy["stop_loss_ticks"],
            take_profit_ticks=strategy["take_profit_ticks"],
            warmup_days=strategy["warmup_days"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )
        EmaCrossoverRiskManagement(config)
        self.assertEqual(str(bar_type.instrument_id), str(instrument_id))
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)

    def test_marketplace_keeps_assigned_version(self):
        payload = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertTrue(payload["version"])
        self.assertEqual(payload["manifest_version"], 2)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_risk_management import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverRiskManagement
V3_CONFIG = strategy_module.EmaCrossoverRiskManagementConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-risk-management"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = SimpleNamespace(name="signal-bar")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, stop=None, target=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_ticks=40, take_profit_ticks=80),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry_side=None, _pending_signal_close=None,
        _stop_price=stop, _target_price=target,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_ensure_levels", "_latch_exit", "_is_flat", "_risk_exit_triggered",
                 "_clear_pending_entry"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    stub._exit_prices = V3_CLASS._exit_prices
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), stop=110.0, target=90.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False), stop=110.0, target=90.0)
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    V3_CLASS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls2[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), stop=110.0, target=90.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    state["positions"] = []
    stub._has_pending = lambda: True
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_hit_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), stop=96.0, target=108.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_entry_side is None


def test_restart_position_without_levels_rebuilds_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _market_bar(201.0, 197.0, 199.0))
    assert (stub._stop_price, stub._target_price) == pytest.approx((196.0, 208.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(201.0, 196.0, 197.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_short_without_levels_rebuilds_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _market_bar(204.0, 199.0, 203.0))
    assert (stub._stop_price, stub._target_price) == pytest.approx((204.0, 192.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"fast_period": 50},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
