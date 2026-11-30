import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dual_vwma_rsi_reversal import DualVwmaRsiReversal
from strategies.dual_vwma_rsi_reversal import DualVwmaRsiReversalConfig
from strategies.dual_vwma_rsi_reversal.strategy import _signal_from_values
from strategies.dual_vwma_rsi_reversal.strategy import _VolumeWeightedMovingAverage


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


def _bar(close: float, volume: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{close + 1.0:.1f}"),
        low=Price.from_str(f"{close - 1.0:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str(f"{volume:.1f}"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualVwmaRsiReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_vwma_length=30,
            slow_vwma_length=200,
            rsi_length=30,
            oversold=53.0,
            overbought=60.0,
        )
        self.assertEqual(config.fast_vwma_length, 30)
        self.assertEqual(config.slow_vwma_length, 200)
        self.assertEqual(config.rsi_length, 30)
        self.assertEqual(config.oversold, 53.0)
        self.assertEqual(config.overbought, 60.0)

    def test_source_signal_directions_and_boundaries(self) -> None:
        self.assertEqual(
            _signal_from_values(
                fast_vwma=101.0,
                slow_vwma=100.0,
                rsi=53.0,
                oversold=53.0,
                overbought=60.0,
            ),
            (True, False),
        )
        self.assertEqual(
            _signal_from_values(
                fast_vwma=99.0,
                slow_vwma=100.0,
                rsi=60.0,
                oversold=53.0,
                overbought=60.0,
            ),
            (False, True),
        )
        self.assertEqual(
            _signal_from_values(
                fast_vwma=100.0,
                slow_vwma=100.0,
                rsi=50.0,
                oversold=53.0,
                overbought=60.0,
            ),
            (False, False),
        )

    def test_vwma_uses_bar_volume(self) -> None:
        vwma = _VolumeWeightedMovingAverage(2)
        vwma.update(10.0, 1.0)
        vwma.update(20.0, 3.0)
        self.assertTrue(vwma.initialized)
        self.assertAlmostEqual(vwma.value, 17.5)
        vwma.update(30.0, 1.0)
        self.assertAlmostEqual(vwma.value, 22.5)

    def test_indicator_path_warms_at_slow_vwma_length(self) -> None:
        config = DualVwmaRsiReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_vwma_length=2,
            slow_vwma_length=4,
            rsi_length=2,
        )
        strategy = DualVwmaRsiReversal(config)
        self.assertIsNone(strategy._advance(_bar(100.0, 1.0, 1)))
        self.assertIsNone(strategy._advance(_bar(101.0, 2.0, 2)))
        self.assertIsNone(strategy._advance(_bar(99.0, 1.0, 3)))
        self.assertIsNotNone(strategy._advance(_bar(102.0, 2.0, 4)))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DualVwmaRsiReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        self.assertLess(config.fast_vwma_length, config.slow_vwma_length)
        self.assertLess(config.oversold, config.overbought)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_vwma_length)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_vwma_rsi_reversal")
        self.assertIs(descriptor.strategy_cls, DualVwmaRsiReversal)
        self.assertIs(descriptor.config_cls, DualVwmaRsiReversalConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_vwma_rsi_reversal import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = DualVwmaRsiReversal._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "dual-vwma-rsi-reversal"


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


def _bar_stub(*, long=False, short=False, pending=False, state=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    store = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DualVwmaRsiReversal, name), stub))
    return stub, calls, store


def _signal(long=False, short=False):
    return (long, short)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, store = _bar_stub(short=True, state=_signal(long=True))
    DualVwmaRsiReversal.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    store["positions"] = []
    DualVwmaRsiReversal.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, state=_signal(long=True))
    DualVwmaRsiReversal.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DualVwmaRsiReversal.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, store2 = _bar_stub(short=True, state=_signal(long=True))
    DualVwmaRsiReversal.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    store2["positions"] = []
    stub2._has_pending = lambda: True
    DualVwmaRsiReversal.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, state=_signal(short=True), avg_px_open=100.0)
    DualVwmaRsiReversal.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True, state=_signal(), avg_px_open=100.0)
    DualVwmaRsiReversal.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == []
    DualVwmaRsiReversal.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, state=_signal(), open_positions=[])
    DualVwmaRsiReversal.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state=_signal(long=True))
    stub._exit_pending = True
    DualVwmaRsiReversal.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualVwmaRsiReversal.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_conflicting_or_same_side_signals_do_not_trade():
    stub, calls, _ = _bar_stub(state=_signal(long=True, short=True))
    DualVwmaRsiReversal.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(long=True, state=_signal(long=True))
    DualVwmaRsiReversal.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualVwmaRsiReversalConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.002},
    {"oversold": 60.0},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualVwmaRsiReversal(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualVwmaRsiReversal(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00061)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
