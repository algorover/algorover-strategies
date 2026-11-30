from __future__ import annotations

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import pytest
from nautilus_trader.model.enums import OrderSide
from strategies.ema_cloud_intraday_strategy import strategy as strategy_module

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_cloud_intraday_strategy import EmaCloudIntradayStrategy
from strategies.ema_cloud_intraday_strategy import EmaCloudIntradayStrategyConfig
from strategies.ema_cloud_intraday_strategy.strategy import ema_cloud_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> EmaCloudIntradayStrategyConfig:
    """Build a valid strategy configuration with optional field overrides."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return EmaCloudIntradayStrategyConfig(**values)


class EmaCloudActionTests(unittest.TestCase):
    def test_flat_entries_preserve_cloud_direction(self) -> None:
        self.assertEqual(
            ema_cloud_action(
                position=0,
                close=105.0,
                previous_close=99.0,
                fast_ema=102.0,
                slow_ema=100.0,
            ),
            "LONG",
        )
        self.assertEqual(
            ema_cloud_action(
                position=0,
                close=95.0,
                previous_close=101.0,
                fast_ema=98.0,
                slow_ema=100.0,
            ),
            "SHORT",
        )

    def test_exit_uses_previous_close_and_current_fast_ema(self) -> None:
        self.assertEqual(
            ema_cloud_action(
                position=1,
                close=101.0,
                previous_close=99.0,
                fast_ema=100.0,
                slow_ema=98.0,
            ),
            "EXIT",
        )
        self.assertEqual(
            ema_cloud_action(
                position=-1,
                close=99.0,
                previous_close=101.0,
                fast_ema=100.0,
                slow_ema=102.0,
            ),
            "EXIT",
        )

    def test_opposite_cloud_signal_reverses_position(self) -> None:
        self.assertEqual(
            ema_cloud_action(
                position=1,
                close=95.0,
                previous_close=101.0,
                fast_ema=98.0,
                slow_ema=100.0,
            ),
            "SHORT",
        )
        self.assertEqual(
            ema_cloud_action(
                position=-1,
                close=105.0,
                previous_close=99.0,
                fast_ema=102.0,
                slow_ema=100.0,
            ),
            "LONG",
        )


class EmaCloudConfigTests(unittest.TestCase):
    def test_source_defaults_and_manifest_version(self) -> None:
        package = Path(__file__).resolve().parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text(encoding="utf-8"))
        manifest = json.loads((package / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(preset["strategy"]["stop_loss_pct"], 5.0)
        self.assertEqual(preset["strategy"]["fast_ema_period"], 7)
        self.assertEqual(preset["strategy"]["slow_ema_period"], 20)
        self.assertFalse(preset["backtest"]["download"])
        self.assertEqual(manifest["slug"], "ema-cloud-intraday-strategy")

    def test_invalid_periods_bar_type_and_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            EmaCloudIntradayStrategy(make_config(fast_ema_period=20))
        hourly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        with self.assertRaisesRegex(ValueError, "one-day"):
            EmaCloudIntradayStrategy(make_config(bar_type=hourly))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            EmaCloudIntradayStrategy(make_config(warmup_days=19))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.ema_cloud_intraday_strategy as package

        self.assertEqual(
            package.__all__,
            ["EmaCloudIntradayStrategy", "EmaCloudIntradayStrategyConfig"],
        )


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
        result = EmaCloudIntradayStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    return EmaCloudIntradayStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaCloudIntradayStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0643191)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT_ID = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, fast=102.0, slow=100.0,
              previous_close=101.0, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        fast_ema=SimpleNamespace(initialized=True, value=fast),
        slow_ema=SimpleNamespace(initialized=True, value=slow),
        _previous_close=previous_close,
        _update_state=lambda close: None,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(EmaCloudIntradayStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_cloud_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert calls == [("enter", OrderSide.BUY, 105.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, avg_px_open=104.0)
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert calls == [("close", INSTRUMENT_ID, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 105.0)
    state["positions"] = []
    EmaCloudIntradayStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert calls[-1] == ("enter", OrderSide.BUY, 105.0)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=104.0)
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    EmaCloudIntradayStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, avg_px_open=104.0)
    EmaCloudIntradayStrategy.on_bar(stub2, _market_bar(106.0, 104.0, 105.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    EmaCloudIntradayStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT_ID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_from_actual_average_entry_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=110.0, previous_close=103.0)
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.51, 105.0))
    assert calls == []
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.5, 105.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_restart_with_record_uses_average_entry_stop():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, fast=98.0, slow=100.0)
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(105.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]


def test_exit_signal_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, previous_close=99.0, fast=100.0,
                               slow=98.0)
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(102.0, 100.0, 101.0))
    assert calls == [("close", INSTRUMENT_ID, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    EmaCloudIntradayStrategy.on_bar(stub, _market_bar(106.0, 104.0, 105.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 105.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.1},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCloudIntradayStrategy(_config(**overrides))

if __name__ == "__main__":
    unittest.main()
