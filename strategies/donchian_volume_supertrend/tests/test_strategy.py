import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.donchian_volume_supertrend import DonchianVolumeSupertrend
from strategies.donchian_volume_supertrend import DonchianVolumeSupertrendConfig
from strategies.donchian_volume_supertrend.strategy import _DonchianVolumeSignal


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_are_available_through_explicit_config(self):
        config = DonchianVolumeSupertrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.average_volume_length, 20)
        self.assertTrue(config.use_volume_filter)
        self.assertEqual(config.supertrend_multiplier, 2.0)
        self.assertEqual(config.supertrend_length, 10)
        self.assertEqual(config.donchian_length, 21)
        self.assertEqual(config.exit_option, 3)
        self.assertEqual(config.trailing_loss_pct, 3.0)
        self.assertEqual(config.order_fraction, 0.02)

    def test_breakout_uses_previous_channel_and_current_volume_average(self):
        signal = _DonchianVolumeSignal(
            donchian_length=3,
            average_volume_length=3,
            use_volume_filter=True,
            supertrend_multiplier=2.0,
            supertrend_length=2,
            exit_option=1,
        )

        self.assertEqual(signal.update(10.0, 8.0, 9.0, 10.0), (False, False))
        self.assertEqual(signal.update(11.0, 9.0, 10.0, 10.0), (False, False))
        self.assertEqual(signal.update(12.0, 10.0, 11.0, 10.0), (False, False))
        self.assertEqual(signal.update(13.0, 11.0, 12.0, 10.0), (False, False))
        self.assertEqual(signal.update(14.0, 12.0, 13.5, 30.0), (True, False))

    def test_volume_filter_rejects_breakout_without_expansion(self):
        signal = _DonchianVolumeSignal(
            donchian_length=2,
            average_volume_length=2,
            use_volume_filter=True,
            supertrend_multiplier=2.0,
            supertrend_length=2,
            exit_option=2,
        )

        signal.update(10.0, 8.0, 9.0, 10.0)
        signal.update(11.0, 9.0, 10.0, 10.0)
        self.assertEqual(signal.update(12.0, 10.0, 11.5, 10.0), (False, False))

    def test_lower_channel_exit_uses_the_previous_channel(self):
        signal = _DonchianVolumeSignal(
            donchian_length=2,
            average_volume_length=2,
            use_volume_filter=False,
            supertrend_multiplier=2.0,
            supertrend_length=2,
            exit_option=1,
        )

        signal.update(10.0, 8.0, 9.0, 10.0)
        signal.update(11.0, 9.0, 10.0, 10.0)
        signal.update(12.0, 10.0, 10.5, 10.0)
        self.assertEqual(signal.update(11.0, 8.0, 8.5, 10.0), (False, True))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DonchianVolumeSupertrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id.value, market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.donchian_length)
        self.assertGreaterEqual(config.warmup_days, config.average_volume_length)
        self.assertGreaterEqual(config.warmup_days, config.supertrend_length)

    def test_package_exports_and_discovery_are_unambiguous(self):
        descriptor = resolve_strategy("donchian_volume_supertrend", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DonchianVolumeSupertrend)
        self.assertIs(descriptor.config_cls, DonchianVolumeSupertrendConfig)

    def test_config_rejects_unknown_exit_option(self):
        config = DonchianVolumeSupertrendConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            exit_option=5,
        )

        with self.assertRaisesRegex(ValueError, "exit_option must be between 1 and 4"):
            DonchianVolumeSupertrend(config)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_volume_supertrend import strategy as strategy_module
from strategies.donchian_volume_supertrend.strategy import DonchianVolumeSupertrend as CLS
from strategies.donchian_volume_supertrend.strategy import DonchianVolumeSupertrendConfig as CFG

PACKAGE = _V3Path(__file__).resolve().parents[1]
BAR = _V3BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
INSTRUMENT = str(BAR.instrument_id)


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.02)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if 'stop_loss_pct':
        assert definitions['stop_loss_pct']["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, volume=1000.0):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, open=_num(open_), high=_num(high), low=_num(low),
                           close=_num(close), volume=_num(volume), ts_event=0)

def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, exit_option=3):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, is_long=True)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "signals": signals, "long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               exit_option=exit_option, trailing_loss_pct=3.0),
        portfolio=SimpleNamespace(is_flat=lambda i: not state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _trailing_stop=None,
        _update_signals=lambda bar: state["signals"],
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_required", "_latch_exit", "_close_long"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_v3_stop_uses_actual_average_entry_and_latches():
    stub, calls, state = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["signals"] = (True, False)
    stub._has_pending_orders = lambda: True
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_v3_source_exit_and_trailing_exit_are_latched_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub._exit_pending
    stub2, calls2, _ = _bar_stub(long=True, exit_option=4)
    stub2._trailing_stop = 99.5
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub2._exit_pending


def test_v3_unknown_position_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_v3_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
