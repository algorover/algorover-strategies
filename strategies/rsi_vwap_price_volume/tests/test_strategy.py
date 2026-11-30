from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_vwap_price_volume.strategy import RsiVwapPriceVolumeConfig
from strategies.rsi_vwap_price_volume.strategy import RsiVwapPriceVolumeStrategy
from strategies.rsi_vwap_price_volume.strategy import SessionVwap
from strategies.rsi_vwap_price_volume.strategy import decide_signal
from strategies.rsi_vwap_price_volume.strategy import exit_reason


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config() -> RsiVwapPriceVolumeConfig:
    """Construct every representable behavioral FMZ default explicitly."""
    return RsiVwapPriceVolumeConfig(
        instrument_id=INSTRUMENT,
        bar_type=BAR_TYPE,
        rsi_period=17,
        oversold=19.0,
        overbought=80.0,
        max_entries=5,
        stop_loss_active=True,
        stop_loss_pct=7.5,
        take_profit_active=False,
        take_profit_pct=10.0,
        long_only=True,
        order_fraction=0.01,
        order_fraction_increment=0.005,
        start_time_ns=1_546_300_800_000_000_000,
        warmup_days=2,
    )


class RsiVwapPriceVolumeTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = RsiVwapPriceVolumeStrategy(source_default_config())
        self.assertEqual(strategy.config.rsi_period, 17)
        self.assertEqual(strategy.config.oversold, 19.0)
        self.assertEqual(strategy.config.overbought, 80.0)
        self.assertEqual(strategy.config.max_entries, 5)
        self.assertEqual(strategy.config.stop_loss_pct, 7.5)
        self.assertEqual(strategy.config.take_profit_pct, 10.0)
        self.assertEqual(strategy.config.order_fraction, 0.01)
        self.assertEqual(strategy.config.order_fraction_increment, 0.005)
        self.assertTrue(strategy.config.long_only)
        self.assertTrue(strategy.config.stop_loss_active)
        self.assertFalse(strategy.config.take_profit_active)

    def test_session_vwap_uses_volume_and_resets(self) -> None:
        vwap = SessionVwap()
        self.assertEqual(vwap.update(100.0, 2.0, 0), 100.0)
        self.assertEqual(vwap.update(110.0, 1.0, 1), 310.0 / 3.0)
        self.assertEqual(vwap.update(90.0, 5.0, 86_400_000_000_000), 90.0)

    def test_long_only_signals_match_source_direction(self) -> None:
        self.assertEqual(decide_signal(18.0, 20.0, 19.0, 80.0, True), "enter_long")
        self.assertEqual(decide_signal(81.0, 79.0, 19.0, 80.0, True), "exit_long")
        self.assertIsNone(decide_signal(20.0, 21.0, 19.0, 80.0, True))

    def test_optional_short_mode_preserves_source_crossunder(self) -> None:
        self.assertEqual(decide_signal(81.0, 79.0, 19.0, 80.0, False), "enter_short")

    def test_stop_uses_latest_entry_and_take_profit_uses_average(self) -> None:
        common = {
            "is_long": True,
            "is_short": False,
            "latest_entry_price": 110.0,
            "average_entry_price": 100.0,
            "stop_loss_pct": 7.5,
            "take_profit_pct": 10.0,
            "stop_loss_active": True,
            "take_profit_active": True,
        }
        self.assertEqual(exit_reason(**common, low=101.0, high=105.0), "stop_loss")
        self.assertEqual(exit_reason(**common, low=103.0, high=110.1), "take_profit")

    def test_inactive_take_profit_does_not_exit(self) -> None:
        reason = exit_reason(
            is_long=True,
            is_short=False,
            low=99.0,
            high=120.0,
            latest_entry_price=100.0,
            average_entry_price=100.0,
            stop_loss_pct=7.5,
            take_profit_pct=10.0,
            stop_loss_active=True,
            take_profit_active=False,
        )
        self.assertIsNone(reason)

    def test_invalid_threshold_order_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RsiVwapPriceVolumeStrategy(
                RsiVwapPriceVolumeConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    oversold=80.0,
                    overbought=19.0,
                ),
            )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = RsiVwapPriceVolumeConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        strategy = RsiVwapPriceVolumeStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.oversold, config.overbought)
        self.assertGreater(config.rsi_period, 0)
        self.assertGreater(config.max_entries, 0)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertIsInstance(strategy, RsiVwapPriceVolumeStrategy)

    def test_discovery_resolves_exact_exported_classes(self) -> None:
        descriptor = resolve_strategy(
            "rsi_vwap_price_volume", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.config_cls, RsiVwapPriceVolumeConfig)
        self.assertIs(descriptor.strategy_cls, RsiVwapPriceVolumeStrategy)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_vwap_price_volume import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.RsiVwapPriceVolumeStrategy
CfgCls = strategy_module.RsiVwapPriceVolumeConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rsi-vwap-price-volume"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_entries": 6},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_active": False},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"order_fraction_increment": -0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_ladder_maps_source_cash_steps_and_fits_envelope():
    cfg = _preset()["strategy"]
    budget = cfg["initial_capital"] * cfg["leverage"]
    legs = [strategy_module.leg_fraction(cfg["order_fraction"], cfg["order_fraction_increment"], n) * budget
            for n in range(cfg["max_entries"])]
    assert legs == pytest.approx([1000.0, 1500.0, 2000.0, 2500.0, 3000.0])
    assert sum(legs) / budget <= cfg["max_total_exposure_fraction"]


def test_later_leg_is_sized_from_its_ladder_fraction(capsys):
    stub = _sizing_stub(initial_capital=10000.0)
    quantity = _size(stub, 4)
    _event(capsys)
    expected = 10000.0 * (0.01 + 4 * 0.005) / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)


def _leg_stub(entry_count, *, side=1, pending=False):
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, max_entries=5),
        _entry_count=entry_count, _deferred_entry=None,
        _has_pending=lambda: pending,
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _reset_position_state=lambda: calls.append(("reset",)),
        _open_leg=lambda s, p: calls.append(("leg", s, p)),
    )
    return stub, calls


def test_last_allowed_leg_submits_and_next_leg_is_blocked():
    stub, calls = _leg_stub(4)
    Cls._enter(stub, OrderSide.BUY, 10.0, is_long=True, is_short=False)
    assert calls == [("leg", OrderSide.BUY, 10.0)]
    stub, calls = _leg_stub(5)
    Cls._enter(stub, OrderSide.BUY, 10.0, is_long=True, is_short=False)
    assert calls == []


def test_reversal_closes_first_and_defers_entry():
    stub, calls = _leg_stub(2)
    Cls._enter(stub, OrderSide.SELL, 10.0, is_long=True, is_short=False)
    assert calls == [("close", True), ("reset",)]
    assert stub._deferred_entry == (OrderSide.SELL, 10.0)


def _stop_stub(latest, positions):
    return SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=7.5),
        _latest_entry_price=latest,
        cache=SimpleNamespace(positions_open=lambda **kw: positions),
    )


def _hl_bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_stop_uses_latest_entry_scaled_boundary():
    stub = _stop_stub(100.0, [])
    assert Cls._stop_required(stub, 1, _hl_bar(101.0, 92.5))
    assert not Cls._stop_required(stub, 1, _hl_bar(101.0, 92.51))
    assert Cls._stop_required(stub, -1, _hl_bar(107.5, 99.0))


def test_restart_rebuilds_stop_from_average_or_exits():
    stub = _stop_stub(None, [SimpleNamespace(avg_px_open=200.0)])
    assert not Cls._stop_required(stub, 1, _hl_bar(201.0, 185.01))
    assert Cls._stop_required(stub, 1, _hl_bar(201.0, 185.0))
    assert Cls._stop_required(_stop_stub(None, []), 1, _hl_bar(201.0, 199.0))


def test_stop_latch_closes_reduce_only_and_holds_until_flat():
    calls = []
    st = {"pending": False}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), _exit_pending=False, _deferred_entry=(OrderSide.BUY, 1.0),
        _has_pending=lambda: st["pending"],
        _reset_position_state=lambda: calls.append(("reset",)),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    assert Cls._latch_exit(stub, True) is True
    assert calls == [("reset",), ("cancel",), ("close", True)] and stub._deferred_entry is None
    st["pending"] = True
    assert Cls._latch_exit(stub, False) is True and stub._exit_pending
    st["pending"] = False
    assert Cls._latch_exit(stub, False) is False and not stub._exit_pending


def test_stop_takes_priority_over_same_bar_entry_signal():
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, oversold=19.0, overbought=80.0, long_only=True,
                               start_time_ns=0),
        _vwap=SimpleNamespace(update=lambda *a: 1.0), _rsi=SimpleNamespace(update=lambda v: 25.0),
        _previous_rsi=10.0, _exit_pending=False, _deferred_entry=None,
        _current_side=lambda: 1, _stop_required=lambda side, bar: True,
        _latch_exit=lambda in_position: True,
        _enter=lambda *a, **k: pytest.fail("entry on the stop path"),
    )
    bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 1.0), volume=SimpleNamespace(as_double=lambda: 1.0),
                          ts_init=1, ts_event=1)
    Cls._process_bar(stub, bar, submit_orders=True)
