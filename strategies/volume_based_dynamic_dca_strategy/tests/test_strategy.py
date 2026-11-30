import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.volume_based_dynamic_dca_strategy import (
    VolumeBasedDynamicDcaStrategy,
    VolumeBasedDynamicDcaStrategyConfig,
)
from strategies.volume_based_dynamic_dca_strategy.strategy import _SignalState, _entry_signal


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = VolumeBasedDynamicDcaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            swing_points=3,
            median_drop_multiplier=1.1,
            floating_loss_pct=-5,
            num_orders=5,
            relative_volume_length=20,
            volume_multiplier=2,
            take_profit_multiplier=1,
        )
        strategy = VolumeBasedDynamicDcaStrategy(config)
        self.assertEqual(strategy.config.num_orders, 5)
        self.assertEqual(strategy.config.floating_loss_pct, -5)

    def test_signal_state_confirms_pivots_and_preserves_direction(self):
        state = _SignalState(swing_points=1, volume_length=2)
        for low, close, volume in [
            (11, 11, 10),
            (10, 10, 10),
            (12, 12, 10),
            (9, 9, 10),
            (11, 8.0, 30),
        ]:
            result = state.advance(low, close, volume)
        self.assertAlmostEqual(result["average_drop_pct"], 10.0)
        self.assertTrue(
            _entry_signal(
                result,
                median_drop_multiplier=1.1,
                volume_multiplier=1.4,
                base_is_active=state.base_is_active,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload["strategy"]
        config = VolumeBasedDynamicDcaStrategyConfig(
            **{
                **raw,
                "instrument_id": InstrumentId.from_str(raw["instrument_id"]),
                "bar_type": BarType.from_str(raw["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], raw["bar_type"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("volume_based_dynamic_dca_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, VolumeBasedDynamicDcaStrategyConfig)
        self.assertIs(descriptor.strategy_cls, VolumeBasedDynamicDcaStrategy)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.volume_based_dynamic_dca_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Cls = strategy_module.VolumeBasedDynamicDcaStrategy
CfgCls = strategy_module.VolumeBasedDynamicDcaStrategyConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.0625 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.0625 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "volume-based-dynamic-dca-strategy"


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


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    unit = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, 4.0, gross=unit * (1 + 1 + 2 + 3))
    assert last == pytest.approx(unit * 4 / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, 4.0, gross=unit * (1 + 1 + 2 + 3 + 4)) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_maximum_leg_multiplier_stays_inside_envelope():
    cfg = _preset()["strategy"]
    assert strategy_module.dca_leg_units(cfg["num_orders"]) == 11
    assert cfg["order_fraction"] * (cfg["num_orders"] - 1) <= cfg["max_total_exposure_fraction"]
    assert cfg["order_fraction"] * 11 <= cfg["max_total_exposure_fraction"] <= 1.0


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


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.6}, {"max_total_exposure_fraction": 1.2},
    {"num_orders": 6}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"leverage": 0.5},
    {"floating_loss_pct": 1.0},
])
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
    assert profile["shorting_required"] is False
    # Legacy leg unit balance / 2 ** (num_orders - 1) at venue leverage 1.
    assert strategy.config.order_fraction == pytest.approx(0.0625)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


class _Harness:
    """on_bar harness with a fake portfolio/cache; sizing returns 1 unit."""

    def __init__(self, *, qty=0.0, avg=100.0, pending=False, record=True, signal=False):
        self.calls = []
        self.state = {"qty": qty, "pending": pending, "avg": avg}
        cfg = _config()
        state = self.state

        class _Portfolio:
            def is_net_long(self, _):
                return state["qty"] > 0

            def is_flat(self, _):
                return state["qty"] == 0

        class _Cache:
            def positions_open(self, **_):
                return [SimpleNamespace(avg_px_open=state["avg"])] if state["qty"] and record else []

            def orders_open(self, **_):
                return [1] if state["pending"] else []

            def orders_inflight(self, **_):
                return []

        stub = SimpleNamespace(
            id="S-1", config=cfg, instrument=object(), signal_bar_type=cfg.bar_type,
            portfolio=_Portfolio(), cache=_Cache(), _legs=0, _exit_pending=False,
            _signals=SimpleNamespace(base_is_active=True),
            _advance=lambda bar, trade: {"average_drop_pct": None, "close": 0.0},
            cancel_all_orders=lambda i: self.calls.append(("cancel",)),
            close_all_positions=lambda i, reduce_only: self.calls.append(("close", reduce_only)),
            _qty=lambda price, multiplier=1.0: self.calls.append(("size", multiplier)) or 1.0,
            order_factory=SimpleNamespace(market=lambda **kw: kw),
            submit_order=lambda order: self.calls.append(("submit",)),
        )
        for name in ("_latch_exit", "_has_pending", "_stop_hit", "_submit_leg",
                     "_average_open_price"):
            setattr(stub, name, MethodType(getattr(Cls, name), stub))
        self.stub = stub
        self.signal = signal

    def bar(self, *, low=99.0, close=100.0):
        bar = SimpleNamespace(bar_type=self.stub.config.bar_type,
                              low=SimpleNamespace(as_double=lambda: low),
                              close=SimpleNamespace(as_double=lambda: close))
        with patch.object(strategy_module, "_entry_signal", return_value=self.signal):
            Cls.on_bar(self.stub, bar)


def test_dca_legs_use_source_multipliers_and_stop_at_num_orders():
    h = _Harness(signal=True)
    h.bar()
    assert h.calls == [("size", 1.0), ("submit",)] and h.stub._legs == 1
    h.state["qty"] = 1.0
    multipliers = []
    for _ in range(5):
        h.calls.clear()
        h.bar(low=94.0, close=94.0)  # floating loss -6% <= -5%
        multipliers += [c[1] for c in h.calls if c[0] == "size"]
    assert multipliers == [1.0, 2.0, 3.0, 4.0] and h.stub._legs == 5


def test_percent_stop_closes_reduce_only_and_latches_until_flat():
    h = _Harness(qty=1.0, avg=100.0, signal=True)
    h.stub._legs = 3
    h.bar(low=80.0, close=81.0)  # 80 * 100 <= 100 * (100 - 20)
    assert h.calls == [("cancel",), ("close", True)] and h.stub._exit_pending
    h.calls.clear()
    h.bar(low=85.0, close=85.0)
    assert h.calls == [("cancel",), ("close", True)]
    h.state["qty"] = 0.0
    h.state["pending"] = True
    h.calls.clear()
    h.bar()
    assert h.calls == [("cancel",)] and h.stub._exit_pending


def test_restart_position_rebuilds_stop_from_avg_px_open():
    h = _Harness(qty=1.0, avg=200.0)
    h.bar(low=161.0, close=170.0)
    assert h.calls == [] and h.stub._legs == 1
    h.bar(low=160.0, close=170.0)
    assert h.calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    h = _Harness(qty=1.0, record=False)
    h.bar()
    assert h.calls == [("cancel",), ("close", True)]
