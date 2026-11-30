import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ichimoku_ma_volume_confirmation import (
    IchimokuMaVolumeConfirmation,
    IchimokuMaVolumeConfirmationConfig,
)


class IchimokuMaVolumeConfirmationTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "conversion_period": 2,
            "base_period": 2,
            "span_b_period": 2,
            "displacement": 2,
            "fast_ma_length": 2,
            "slow_ma_length": 3,
            "volume_threshold_percent": 20.0,
            "warmup_days": 5,
        }
        values.update(overrides)
        return IchimokuMaVolumeConfirmationConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        config = IchimokuMaVolumeConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            conversion_period=9,
            base_period=26,
            span_b_period=52,
            displacement=26,
            fast_ma_length=20,
            slow_ma_length=50,
            volume_threshold_percent=20.0,
        )
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.span_b_period, 52)
        self.assertEqual(config.displacement, 26)
        self.assertEqual(config.fast_ma_length, 20)
        self.assertEqual(config.slow_ma_length, 50)
        self.assertEqual(config.volume_threshold_percent, 20.0)

    def test_signal_direction_and_strict_volume_threshold(self):
        strategy = IchimokuMaVolumeConfirmation(self.make_config())
        for close, volume in ((10.0, 10.0), (10.0, 10.0), (10.0, 10.0)):
            self.assertEqual(
                strategy._advance_values(
                    high=close,
                    low=close,
                    close=close,
                    volume=volume,
                    trade=True,
                ),
                (False, False),
            )

        long_signal = strategy._advance_values(
            high=20.0,
            low=20.0,
            close=20.0,
            volume=12.0,
            trade=True,
        )
        self.assertEqual(long_signal, (False, False))
        long_signal = strategy._advance_values(
            high=18.0,
            low=18.0,
            close=22.0,
            volume=14.5,
            trade=True,
        )
        self.assertEqual(long_signal, (True, False))
        short_signal = strategy._advance_values(
            high=5.0,
            low=5.0,
            close=5.0,
            volume=18.0,
            trade=True,
        )
        self.assertEqual(short_signal, (False, True))

    def test_default_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = IchimokuMaVolumeConfirmationConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, config.span_b_period)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "ichimoku_ma_volume_confirmation", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, IchimokuMaVolumeConfirmation)
        self.assertIs(descriptor.config_cls, IchimokuMaVolumeConfirmationConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ichimoku_ma_volume_confirmation import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")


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
        result = IchimokuMaVolumeConfirmation._quantity(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ichimoku-ma-volume-confirmation"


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


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(IchimokuMaVolumeConfirmation, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    IchimokuMaVolumeConfirmation.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    IchimokuMaVolumeConfirmation.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    IchimokuMaVolumeConfirmation.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    IchimokuMaVolumeConfirmation.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_same_side_is_ignored():
    stub, calls, _ = _bar_stub(signals=(False, True))
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, signals=(True, False))
    IchimokuMaVolumeConfirmation.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), avg_px_open=100.0)
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_boundary():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    IchimokuMaVolumeConfirmation.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IchimokuMaVolumeConfirmationConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuMaVolumeConfirmation(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = IchimokuMaVolumeConfirmation(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()
