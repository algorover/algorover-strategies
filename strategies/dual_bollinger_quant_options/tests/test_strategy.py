from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.dual_bollinger_quant_options.strategy import DualBollingerQuantOptions
from strategies.dual_bollinger_quant_options.strategy import DualBollingerQuantOptionsConfig
from strategies.dual_bollinger_quant_options.strategy import _PineRsi


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DualBollingerQuantOptionsTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "dual_bollinger_quant_options", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualBollingerQuantOptions)
        self.assertIs(descriptor.config_cls, DualBollingerQuantOptionsConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualBollingerQuantOptionsConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            bb1_length=20,
            bb1_stddev=2.0,
            bb2_length=20,
            bb2_stddev=3.0,
            rsi_length=14,
            buy_rsi_threshold=20.0,
            sell_rsi_threshold=80.0,
        )

        self.assertEqual(config.bb1_length, 20)
        self.assertEqual(config.bb1_stddev, 2.0)
        self.assertEqual(config.bb2_length, 20)
        self.assertEqual(config.bb2_stddev, 3.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.buy_rsi_threshold, 20.0)
        self.assertEqual(config.sell_rsi_threshold, 80.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualBollingerQuantOptionsConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.warmup_days, 0)

    def test_signal_direction_and_strict_band_breaks(self) -> None:
        buy = DualBollingerQuantOptions._signal_side(
            close=89.0,
            lower=90.0,
            upper=110.0,
            rsi=20.0,
            buy_rsi_threshold=20.0,
            sell_rsi_threshold=80.0,
        )
        sell = DualBollingerQuantOptions._signal_side(
            close=111.0,
            lower=90.0,
            upper=110.0,
            rsi=80.0,
            buy_rsi_threshold=20.0,
            sell_rsi_threshold=80.0,
        )
        boundary = DualBollingerQuantOptions._signal_side(
            close=90.0,
            lower=90.0,
            upper=110.0,
            rsi=10.0,
            buy_rsi_threshold=20.0,
            sell_rsi_threshold=80.0,
        )

        self.assertEqual(buy, OrderSide.BUY)
        self.assertEqual(sell, OrderSide.SELL)
        self.assertIsNone(boundary)

    def test_rsi_uses_wilder_seed_and_extreme_values(self) -> None:
        rising = _PineRsi(14)
        falling = _PineRsi(14)
        for value in range(15):
            rising.update(float(value))
            falling.update(float(15 - value))

        self.assertEqual(rising.value, 100.0)
        self.assertEqual(falling.value, 0.0)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (1, 1, 0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_bollinger_quant_options import strategy as strategy_module
from strategies.dual_bollinger_quant_options.strategy import DualBollingerQuantOptions, DualBollingerQuantOptionsConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualBollingerQuantOptions._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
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
    return DualBollingerQuantOptionsConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualBollingerQuantOptions(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.6392)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_reversal=None,
        _update_indicators=lambda close: side,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DualBollingerQuantOptions, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_strategy_trades_one_perpetual_instrument_only():
    source = (PACKAGE / "strategy.py").read_text()
    assert "SubmitOrderList" not in source and "order_list" not in source
    preset = _preset()
    assert preset["strategy"]["instrument_id"].endswith("-PERP.BINANCE")
    assert len(preset["backtest"]["markets"]) == 1


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, side=OrderSide.BUY)
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualBollingerQuantOptions.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualBollingerQuantOptions.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, side=OrderSide.SELL)
    DualBollingerQuantOptions.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualBollingerQuantOptions.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL, avg_px_open=100.0)
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 97.0, 97.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_reversal is None


def test_short_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualBollingerQuantOptions.on_bar(stub, _market_bar(102.99, 99.0, 101.0))
    assert calls == []
    DualBollingerQuantOptions.on_bar(stub, _market_bar(103.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY)
    DualBollingerQuantOptions.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualBollingerQuantOptions(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
