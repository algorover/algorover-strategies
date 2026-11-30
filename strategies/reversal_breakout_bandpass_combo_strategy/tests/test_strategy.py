import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.reversal_breakout_bandpass_combo_strategy import ReversalBreakoutBandpassCombo
from strategies.reversal_breakout_bandpass_combo_strategy import ReversalBreakoutBandpassComboConfig
from strategies.reversal_breakout_bandpass_combo_strategy.strategy import bandpass_coefficients
from strategies.reversal_breakout_bandpass_combo_strategy.strategy import bandpass_value
from strategies.reversal_breakout_bandpass_combo_strategy.strategy import combined_signal
from strategies.reversal_breakout_bandpass_combo_strategy.strategy import reversal123_state


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ReversalBreakoutBandpassComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            reversal_stoch_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            bandpass_length=20,
            bandpass_delta=0.5,
            bandpass_trigger=0.0,
            trade_reverse=False,
        )
        strategy = ReversalBreakoutBandpassCombo(config)
        self.assertEqual(strategy.config.bandpass_length, 20)

    def test_reversal_state_preserves_source_direction_and_memory(self):
        self.assertEqual(
            reversal123_state((9.0, 10.0, 11.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((10.0, 9.0, 8.0), fast=40.0, slow=30.0, level=50.0, previous=1),
            -1,
        )
        self.assertEqual(
            reversal123_state((9.0, 9.0, 9.0), fast=50.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_bandpass_recurrence_and_combo_rules(self):
        beta, alpha = bandpass_coefficients(20, 0.5)
        value = bandpass_value(12.0, 10.0, 0.0, 0.0, beta=beta, alpha=alpha)
        self.assertAlmostEqual(value, 1.0 - alpha)
        self.assertEqual(combined_signal(1, 1, trade_reverse=False), 1)
        self.assertEqual(combined_signal(-1, -1, trade_reverse=True), 1)
        self.assertEqual(combined_signal(1, -1, trade_reverse=False), 0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = ReversalBreakoutBandpassComboConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        ReversalBreakoutBandpassCombo(config)

    def test_completed_bars_advance_without_trading(self):
        config = ReversalBreakoutBandpassComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            reversal_stoch_period=3,
            stochastic_d_period=2,
        )
        strategy = ReversalBreakoutBandpassCombo(config)
        for index, close in enumerate((10.0, 9.0, 11.0, 10.0, 12.0, 9.0)):
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            signal = strategy._advance(bar, trade=False)
            self.assertIn(signal, (-1, 0, 1))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.reversal_breakout_bandpass_combo_strategy import strategy as strategy_module  # noqa: E402
from strategies.reversal_breakout_bandpass_combo_strategy.strategy import ReversalBreakoutBandpassCombo, ReversalBreakoutBandpassComboConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = ReversalBreakoutBandpassCombo._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return ReversalBreakoutBandpassComboConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        ReversalBreakoutBandpassCombo(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = ReversalBreakoutBandpassCombo(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("reversal_breakout_bandpass_combo_strategy", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is ReversalBreakoutBandpassCombo
    assert descriptor.config_cls is ReversalBreakoutBandpassComboConfig


def _bar_stub(*, long=False, short=False, pending=False, signal=0,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0, _stopping=False,
        _unused_signal=lambda *a, **kw: signal,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _advance=lambda bar, trade: stub._trade(signal, bar),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_trade', '_rebalance', '_reverse'):
        setattr(stub, name, MethodType(getattr(ReversalBreakoutBandpassCombo, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, ts_event=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), ts_event=ts_event)


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=1)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signal=-1)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_entry_side == OrderSide.SELL
    state.update(positions=[], long=False)
    ReversalBreakoutBandpassCombo.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._pending_entry_side is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    ReversalBreakoutBandpassCombo.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    ReversalBreakoutBandpassCombo.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], long=False, pending=True)
    ReversalBreakoutBandpassCombo.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, signal=1)
    low_ok = 100.0 * (100.0 - 10.0) / 100.0 + 0.01
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, low_ok, 99.0))
    assert calls == []
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, low_ok - 0.01, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_blocks_same_bar_flip():
    high_hit = 100.0 * (100.0 + 10.0) / 100.0
    stub, calls, _ = _bar_stub(short=True, signal=1, avg_px_open=100.0)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(high_hit, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry_side is None
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0, signal=-1)
    ReversalBreakoutBandpassCombo.on_bar(stub2, _market_bar(high_hit - 0.01, 99.0, 100.0))
    assert calls2 == []


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_with_record_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - 10.0) / 100.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=1)
    stub._exit_pending = True
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_factor_disagreement_closes_position_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signal=0)
    ReversalBreakoutBandpassCombo.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
