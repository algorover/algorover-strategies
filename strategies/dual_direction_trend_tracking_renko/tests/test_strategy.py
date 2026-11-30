import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_direction_trend_tracking_renko import (
    DualDirectionTrendTrackingRenko,
)
from strategies.dual_direction_trend_tracking_renko import (
    DualDirectionTrendTrackingRenkoConfig,
)
from strategies.dual_direction_trend_tracking_renko.strategy import (
    _SupertrendReversalSignal,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_are_available_through_explicit_config(self):
        config = DualDirectionTrendTrackingRenkoConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.000611,
        )

        self.assertEqual(config.factor, 1.0)
        self.assertEqual(config.period, 1)

    def test_signal_helper_matches_source_reversal_direction(self):
        signal = _SupertrendReversalSignal(factor=1.0, period=1)

        self.assertEqual(signal.update(11.0, 9.0, 10.0), (False, False))
        self.assertEqual(signal.update(12.0, 10.0, 11.0), (False, False))
        self.assertEqual(signal.update(8.0, 6.0, 7.0), (False, False))
        self.assertEqual(signal.update(14.0, 12.0, 13.0), (True, False))
        self.assertEqual(signal.update(6.0, 4.0, 5.0), (False, True))

    def test_signal_helper_waits_for_atr_warmup_and_resets(self):
        signal = _SupertrendReversalSignal(factor=1.0, period=3)

        self.assertEqual(signal.update(11.0, 9.0, 10.0), (False, False))
        self.assertEqual(signal.update(12.0, 10.0, 11.0), (False, False))
        self.assertEqual(signal.update(13.0, 11.0, 12.0), (False, False))
        signal.reset()
        self.assertEqual(signal.update(11.0, 9.0, 10.0), (False, False))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DualDirectionTrendTrackingRenkoConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id.value, market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.period + 1)

    def test_package_exports_and_discovery_are_unambiguous(self):
        descriptor = resolve_strategy(
            "dual_direction_trend_tracking_renko",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DualDirectionTrendTrackingRenko)
        self.assertIs(descriptor.config_cls, DualDirectionTrendTrackingRenkoConfig)

    def test_config_rejects_values_above_fmz_limits(self):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            "initial_capital": 100000.0,
            "order_fraction": 0.000611,
        }
        with self.assertRaisesRegex(ValueError, "factor must be <= 1000"):
            DualDirectionTrendTrackingRenko(
                DualDirectionTrendTrackingRenkoConfig(**values, factor=1001.0)
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_direction_trend_tracking_renko import strategy as strategy_module  # noqa: E402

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
        result = DualDirectionTrendTrackingRenko._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-direction-trend-tracking-renko"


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


def _bar_stub(*, long=False, short=False, pending=False, signal=(False, False),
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
        _update_signal=lambda bar: signal,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_set_position"):
        setattr(stub, name, MethodType(getattr(DualDirectionTrendTrackingRenko, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_reversal_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=(True, False))
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=(True, False))
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_entry_side == OrderSide.BUY
    state.update(positions=[], short=False)
    DualDirectionTrendTrackingRenko.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._pending_entry_side is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=(True, False))
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DualDirectionTrendTrackingRenko.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=(True, False))
    DualDirectionTrendTrackingRenko.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2.update(positions=[], pending=True)
    DualDirectionTrendTrackingRenko.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_blocks_same_bar_reversal():
    stub, calls, _ = _bar_stub(short=True, signal=(True, False), avg_px_open=100.0)
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry_side is None
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualDirectionTrendTrackingRenko.on_bar(stub2, _market_bar(109.99, 99.0, 105.0))
    assert calls2 == []


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    DualDirectionTrendTrackingRenko.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualDirectionTrendTrackingRenkoConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001, "max_total_exposure_fraction": 0.0005},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"factor": 1001.0},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualDirectionTrendTrackingRenko(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualDirectionTrendTrackingRenko(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 1.0 HYPE at the median benchmark-window close 61.133 (Binance 1d, 2026-05-22..2026-08-20).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(
        1.0 * 61.133 / strategy.config.initial_capital, rel=0.001)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
