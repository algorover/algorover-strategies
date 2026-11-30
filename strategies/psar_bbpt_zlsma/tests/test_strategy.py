import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.psar_bbpt_zlsma import PsarBbptZlsmaStrategy
from strategies.psar_bbpt_zlsma import PsarBbptZlsmaStrategyConfig
from strategies.psar_bbpt_zlsma.strategy import _ZeroLagLeastSquares
from strategies.psar_bbpt_zlsma.strategy import _bbpt_histograms
from strategies.psar_bbpt_zlsma.strategy import _entry_signal


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = PsarBbptZlsmaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            sar_start=0.05,
            sar_increment=0.05,
            sar_maximum=0.13,
            zlsma_length=50,
            zlsma_offset=0,
            switch_bbpt=False,
            enable_sessions=False,
            zlsma_angle_filter=True,
            ema_filter=False,
            ema_length=50,
            max_stop_percent=0.2,
            stop_offset_percent=0.02,
            take_profit_1_multiplier=1.0,
            take_profit_2_multiplier=2.0,
            take_profit_1_close_percent=0.001,
        )
        self.assertIsInstance(PsarBbptZlsmaStrategy(config), PsarBbptZlsmaStrategy)

    def test_long_signal_preserves_source_direction_and_stop(self):
        signal = _entry_signal(
            previous_direction=-1,
            direction=1,
            open_price=100.20,
            high=100.30,
            low=100.10,
            close=100.20,
            zlsma=100.05,
            previous_zlsma=98.90,
            bull_histogram=-0.5,
            bear_histogram=0.5,
            switch_bbpt=False,
            angle_filter=True,
            ema_filter=False,
            ema=None,
            in_session=True,
            max_stop_percent=0.2,
            stop_offset_percent=0.02,
        )
        self.assertEqual(signal, (OrderSide.BUY, abs(100.20 - 100.05) / 100.20 * 100.0 + 0.02))

    def test_short_signal_requires_psar_reversal(self):
        common = dict(
            direction=-1,
            open_price=99.80,
            high=99.90,
            low=99.70,
            close=99.80,
            zlsma=99.95,
            previous_zlsma=101.10,
            bull_histogram=-0.5,
            bear_histogram=0.5,
            switch_bbpt=False,
            angle_filter=True,
            ema_filter=False,
            ema=None,
            in_session=True,
            max_stop_percent=0.2,
            stop_offset_percent=0.02,
        )
        self.assertEqual(_entry_signal(previous_direction=1, **common)[0], OrderSide.SELL)
        self.assertIsNone(_entry_signal(previous_direction=-1, **common))

    def test_bbpt_default_maps_bear_histogram_to_long(self):
        bull, bear = _bbpt_histograms(close=99.0, lowest=98.0, highest=100.0, atr=1.0)
        self.assertEqual(bull, -1.0)
        self.assertEqual(bear, 1.0)

    def test_zlsma_warms_after_two_regression_windows(self):
        indicator = _ZeroLagLeastSquares(3, 0)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(values, [None, None, None, None])
        self.assertAlmostEqual(indicator.update(5.0), 5.0)


class PackageTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = PsarBbptZlsmaStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.take_profit_2_multiplier, config.take_profit_1_multiplier)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("psar_bbpt_zlsma")
        self.assertIs(descriptor.strategy_cls, PsarBbptZlsmaStrategy)
        self.assertIs(descriptor.config_cls, PsarBbptZlsmaStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.psar_bbpt_zlsma import strategy as _v3_module
from strategies.psar_bbpt_zlsma.strategy import PsarBbptZlsmaStrategy as _V3Strategy
from strategies.psar_bbpt_zlsma.strategy import PsarBbptZlsmaStrategyConfig as _V3Config

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    assert float(one) == _v3_pytest.approx(
        cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "psar-bbpt-zlsma"


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3Strategy(_v3_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.0186057)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for field, definition in definitions.items():
        if "stop" in field and field.endswith("pct"):
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _v3_market_bar(high, low, close, open_=None, bar_type=None):
    return _V3NS(bar_type=bar_type, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close),
                 open=_V3NS(as_double=lambda: close if open_ is None else open_))

def _v3_stub(*, flat=True, pending=False, exit_orders=None, orders=None):
    calls = []
    state = {"flat": flat, "pending": pending, "orders": orders or {}}
    cfg = _v3_preset()["strategy"]
    stub = _V3NS(
        id="S-1", instrument=object(),
        config=_V3NS(**{**cfg, "instrument_id": _V3_INSTRUMENT}),
        portfolio=_V3NS(is_flat=lambda i: state["flat"]),
        cache=_V3NS(order=lambda cid: state["orders"].get(cid)),
        _exit_pending=False, _pending_risk=None, _exit_orders=dict(exit_orders or {}),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=_V3NS(market=lambda **kw: _V3NS(**kw)),
    )
    for name in ("_protect", "_has_live_stop", "_latch_exit"):
        setattr(stub, name, _V3MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def test_v3_position_with_live_reduce_only_stop_is_left_to_resting_orders():
    stub, calls, _ = _v3_stub(flat=False, exit_orders={"S1": "stop_two", "T1": "target_two"},
                              orders={"S1": _V3NS(is_closed=False), "T1": _V3NS(is_closed=False)})
    assert _V3Strategy._protect(stub) is True
    assert calls == [] and stub._exit_pending is False


def test_v3_restart_position_without_live_stop_is_latch_closed():
    stub, calls, state = _v3_stub(flat=False)
    assert _V3Strategy._protect(stub) is False
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub2, calls2, _ = _v3_stub(flat=False, exit_orders={"S1": "stop_two"},
                                orders={"S1": _V3NS(is_closed=True)})
    assert _V3Strategy._protect(stub2) is False
    assert ("close", _V3_INSTRUMENT, True) in calls2


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _v3_stub(flat=True, pending=True)
    stub._exit_pending = True
    assert _V3Strategy._protect(stub) is False
    assert stub._exit_pending is True
    state["pending"] = False
    assert _V3Strategy._protect(stub) is True
    assert stub._exit_pending is False


def test_v3_entry_goes_through_managed_sizing():
    stub, calls, _ = _v3_stub()
    stub._qty = lambda price: 1.5
    _V3Strategy._submit_entry(stub, _V3Side.BUY, 0.1, 2000.0)
    assert calls[-1][0] == "submit" and calls[-1][1].quantity == 1.5
    assert stub._pending_risk == (_V3Side.BUY, 0.1, 2000.0)
    stub2, calls2, _ = _v3_stub()
    stub2._qty = lambda price: None
    _V3Strategy._submit_entry(stub2, _V3Side.SELL, 0.1, 2000.0)
    assert calls2 == [] and stub2._pending_risk is None


def test_v3_resting_exit_orders_are_reduce_only():
    captured = []
    stub = _V3NS(
        instrument=_V3NS(make_price=lambda value: value), config=_V3NS(instrument_id=_V3_INSTRUMENT),
        order_factory=_V3NS(
            stop_market=lambda **kw: _V3NS(client_order_id="S-" + str(len(captured)), **kw),
            limit=lambda **kw: _V3NS(client_order_id="L-" + str(len(captured)), **kw)),
        _exit_orders={}, submit_order=lambda order: captured.append(order),
    )
    _V3Strategy._submit_exit_pair(stub, _V3Side.SELL, 1.0, 95.0, 110.0, "two")
    assert len(captured) == 2 and all(order.reduce_only for order in captured)


def test_v3_legacy_fixed_eth_order_maps_to_median_price_fraction():
    cfg = _v3_preset()["strategy"]
    # Legacy 1 ETH at the 2026-05-22..2026-08-20 median daily close 1860.57 USDT.
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == _v3_pytest.approx(1860.57)
    assert "trade_size" not in cfg


def test_v3_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = _V3NS(config=_V3NS(instrument_id=_V3_INSTRUMENT), signal_bar_type="BAR", _pending_risk=("x",),
                 cancel_all_orders=lambda i: calls.append(("cancel", i)),
                 close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
                 unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)))
    _V3Strategy.on_stop(stub)
    assert calls[:2] == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


@_v3_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.2},
    {"max_stop_percent": 0.0005},
])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


if __name__ == "__main__":
    unittest.main()
