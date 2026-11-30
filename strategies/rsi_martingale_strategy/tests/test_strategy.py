from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_martingale_strategy.strategy import RsiMartingaleStrategyConfig
from strategies.rsi_martingale_strategy.strategy import WilderRsi
from strategies.rsi_martingale_strategy.strategy import source_entry_signal
from strategies.rsi_martingale_strategy.strategy import source_martingale_quantity


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = RsiMartingaleStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            overbought_level=70.0,
            oversold_level=30.0,
            martingale_multiplier=2.0,
            take_profit_percent=0.0,
            stop_loss_percent=0.0,
            warmup_days=1,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.overbought_level, 70.0)
        self.assertEqual(config.oversold_level, 30.0)
        self.assertEqual(config.martingale_multiplier, 2.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = RsiMartingaleStrategyConfig(**values)
        markets = preset["backtest"]["markets"]
        self.assertEqual(len(markets), 1)
        self.assertEqual(str(config.instrument_id), markets[0]["instrument_id"])
        self.assertEqual(str(config.bar_type), markets[0]["bar_type"])
        self.assertTrue(markets[0]["bar_type"].endswith("-1-HOUR-LAST-EXTERNAL"))

    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "rsi_martingale_strategy", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.config_cls, RsiMartingaleStrategyConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "RsiMartingaleStrategy")


class IndicatorTest(unittest.TestCase):
    def test_wilder_rsi_reaches_source_extremes(self) -> None:
        rising = WilderRsi(14)
        falling = WilderRsi(14)
        for value in range(15):
            rising.update(float(value))
            falling.update(float(15 - value))
        self.assertEqual(rising.value, 100.0)
        self.assertEqual(falling.value, 0.0)


class SourceSignalTest(unittest.TestCase):
    def test_crossing_up_from_oversold_enters_long(self) -> None:
        self.assertEqual(
            source_entry_signal(
                previous_rsi=30.0,
                rsi=30.1,
                oversold_level=30.0,
                overbought_level=70.0,
            ),
            1,
        )

    def test_crossing_down_from_overbought_enters_short(self) -> None:
        self.assertEqual(
            source_entry_signal(
                previous_rsi=70.0,
                rsi=69.9,
                oversold_level=30.0,
                overbought_level=70.0,
            ),
            -1,
        )

    def test_remaining_inside_a_threshold_does_not_repeat_entry(self) -> None:
        self.assertEqual(
            source_entry_signal(
                previous_rsi=29.0,
                rsi=29.5,
                oversold_level=30.0,
                overbought_level=70.0,
            ),
            0,
        )

    def test_default_pine_pyramiding_rejects_martingale_add(self) -> None:
        self.assertIsNone(
            source_martingale_quantity(
                position_side=1,
                last_quantity=1.0,
                martingale_multiplier=2.0,
            )
        )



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

from strategies.rsi_martingale_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.RsiMartingaleStrategy
CfgCls = strategy_module.RsiMartingaleStrategyConfig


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
    assert event["strategy_slug"] == "rsi-martingale-strategy"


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
    {"order_fraction": 0.1},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"stop_loss_percent": 2.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_maps_fixed_unit_by_median_close():
    cfg = _preset()["strategy"]
    # 1 BTC x 63924.6 USDT median daily close / (100000 x 10).
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63924.6 / (100000.0 * 10.0), rel=1e-6)
    assert "initial_quantity" not in cfg


def _flow_stub(*, side=0, pending=False, avg=100.0, positions=None, rsi=(29.0, 31.0)):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="BT", stop_loss_pct=10.0,
                               trade_start_ns=1, oversold_level=30.0, overbought_level=70.0,
                               martingale_multiplier=2.0),
        rsi=SimpleNamespace(update=lambda close: None, previous_value=rsi[0], value=rsi[1]),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None, _last_quantity=None,
        _has_inflight_orders=lambda: False,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_current_side", "_submit_reversing_entry", "_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT", ts_event=10, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, st = _flow_stub(side=-1)
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    st.update(side=0, positions=[])
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", 1, 101.0)


def test_same_side_signal_never_adds_a_martingale_leg():
    stub, calls, _ = _flow_stub(side=1)
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == []


def test_stop_loss_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flow_stub(side=1, avg=100.0, rsi=(50.0, 50.0))
    Cls.on_bar(stub, _bar(101.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]


def test_short_stop_and_restart_without_average_entry():
    stub, calls, _ = _flow_stub(side=-1, avg=100.0, rsi=(50.0, 50.0))
    Cls.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _flow_stub(side=1, positions=[], rsi=(50.0, 50.0))
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
