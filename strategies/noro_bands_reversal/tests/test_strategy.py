import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.noro_bands_reversal import NoroBandsReversal, NoroBandsReversalConfig
from strategies.noro_bands_reversal.strategy import _SignalEngine, _WilderRsi


class NoroBandsReversalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = NoroBandsReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            period=20,
            enable_long=True,
            enable_short=True,
            use_color_bar=True,
            use_crypto_bottom=True,
            use_rsi=True,
        )
        self.assertEqual(config.period, 20)
        self.assertTrue(config.enable_long)
        self.assertTrue(config.enable_short)

    def test_wilder_rsi_matches_source_edge_cases(self) -> None:
        falling = _WilderRsi(2)
        for close in (100.0, 99.0, 98.0):
            falling.update(close)
        self.assertTrue(falling.initialized)
        self.assertEqual(falling.value, 0.0)

        flat = _WilderRsi(2)
        for close in (100.0, 100.0, 100.0):
            flat.update(close)
        self.assertEqual(flat.value, 100.0)

    def test_fast_rsi_long_signal_and_toggle(self) -> None:
        enabled = _SignalEngine(20)
        disabled = _SignalEngine(20)
        enabled_result = (False, False)
        disabled_result = (False, False)
        for close in (100.0, 99.0, 98.0):
            enabled_result = enabled.update(
                close + 0.5,
                close + 1.0,
                close - 1.0,
                close,
                use_color_bar=True,
                use_crypto_bottom=False,
                use_rsi=True,
            )
            disabled_result = disabled.update(
                close + 0.5,
                close + 1.0,
                close - 1.0,
                close,
                use_color_bar=True,
                use_crypto_bottom=False,
                use_rsi=False,
            )
        self.assertEqual(enabled_result, (True, False))
        self.assertEqual(disabled_result, (False, False))

    def test_channel_preserves_long_and_short_direction(self) -> None:
        long_engine = _SignalEngine(2)
        short_engine = _SignalEngine(2)
        for close in (10.0, 10.0):
            long_engine.update(
                close,
                close + 0.25,
                close - 0.25,
                close,
                use_color_bar=True,
                use_crypto_bottom=False,
                use_rsi=False,
            )
        long_result = long_engine.update(
            13.0,
            13.0,
            11.0,
            12.0,
            use_color_bar=True,
            use_crypto_bottom=False,
            use_rsi=False,
        )

        for close in (12.0, 12.0):
            short_engine.update(
                close,
                close + 0.25,
                close - 0.25,
                close,
                use_color_bar=True,
                use_crypto_bottom=False,
                use_rsi=False,
            )
        short_result = short_engine.update(
            9.0,
            11.0,
            9.0,
            10.0,
            use_color_bar=True,
            use_crypto_bottom=False,
            use_rsi=False,
        )
        self.assertEqual(long_result, (True, False))
        self.assertEqual(short_result, (False, True))

    def test_recommended_preset_is_consistent_and_loadable(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        self.assertEqual(bar_type.instrument_id, instrument_id)
        config = NoroBandsReversalConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertGreaterEqual(config.warmup_days, 109)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "noro_bands_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, NoroBandsReversal)
        self.assertIs(descriptor.config_cls, NoroBandsReversalConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.noro_bands_reversal import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.NoroBandsReversal
CfgCls = strategy_module.NoroBandsReversalConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2.0 * one, abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "noro-bands-reversal"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"period": 1}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy full-balance notional_fraction 1.0 kept at the original venue leverage 1 (entries rejected below initial equity).
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(95000.0)  # Current recommended preset budget.
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 92.0, 8.0)
    assert not hit(1, 100.0, 101.0, 92.01, 8.0)
    assert hit(-1, 100.0, 108.0, 99.0, 8.0)
    assert not hit(-1, 100.0, 107.99, 99.0, 8.0)
    assert hit(1, None, 101.0, 99.0, 8.0)  # no average entry fails closed
    assert not hit(0, None, 101.0, 99.0, 8.0)


def _flip_stub(*, flat=True, pending=False, positions=None, **extra):
    calls = []
    st = {"flat": flat, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, **extra}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    stub._has_pending_orders = stub._has_pending
    for name in ("_latch_exit", "_stop_required", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low, close=None):
    close = low if close is None else close
    return SimpleNamespace(
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def test_latch_exit_closes_reduce_only_until_flat_without_entry():
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._latch_exit()
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._latch_exit()
    assert stub._exit_pending is True
    st["pending"] = False
    stub._latch_exit()
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None  # old side still open: no opening
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st.update(flat=True, pending=True)
    stub.on_position_closed(event)
    assert calls == []
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["pending"] = False
    stub._exit_pending = True
    stub.on_position_closed(event)
    assert calls == []  # a latched risk exit never re-opens
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub._exit_pending = False
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, _, st = _flip_stub(flat=False)
    pct = stub.config.stop_loss_pct
    assert stub._stop_required(_bar(101.0, 99.0), 1)  # no position record: fail closed
    st["positions"] = [SimpleNamespace(avg_px_open=200.0)]
    assert not stub._stop_required(_bar(201.0, 200.0 * (100.0 - pct) / 100.0 + 0.01), 1)
    assert stub._stop_required(_bar(201.0, 200.0 * (100.0 - pct) / 100.0), 1)
    assert stub._stop_required(_bar(200.0 * (100.0 + pct) / 100.0, 199.0), -1)


def _bar_stub(*, long=False, short=False, pending=False, avg=100.0, signal=(False, False)):
    stub, calls, st = _flip_stub(flat=not (long or short), pending=pending,
                                 positions=[SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
    stub.portfolio.is_net_long = lambda i: long
    stub.portfolio.is_net_short = lambda i: short
    stub.signal_bar_type = "BT"
    stub._advance = lambda bar, trade: (signal[0], signal[1])
    for name in ("_reverse",) + ():
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls


def _sbar(high, low, close):
    bar = _bar(high, low, close)
    bar.bar_type = "BT"
    bar.open = SimpleNamespace(as_double=lambda: close)
    return bar


def test_flat_signal_enters_once():
    stub, calls = _bar_stub(signal=(True, False))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls = _bar_stub(signal=(True, False), pending=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == []


def test_reversal_closes_first_and_defers_the_new_side():
    stub, calls = _bar_stub(long=True, signal=(False, True))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    stub, calls = _bar_stub(short=True, signal=(True, False))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)


def test_stop_touch_latches_reduce_only_exit_and_skips_signal():
    stub, calls = _bar_stub(long=True, signal=(False, True))
    Cls.on_bar(stub, _sbar(101.0, 92.0, 93.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub, calls = _bar_stub(short=True, signal=(True, False))
    Cls.on_bar(stub, _sbar(108.0, 99.0, 107.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
