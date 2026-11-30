"""Independent causal episodes sharing one current-NAV exposure budget."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from datetime import timedelta
from math import isfinite, log, sqrt
from statistics import median

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mb-trend-pullback-basket"


class TrendPullbackBasketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    fast_ema_period: PositiveInt = 4
    slow_ema_period: PositiveInt = 16
    signal_mode: str = "reclaim"
    public_trend_family: str = ""
    family_atr_period: PositiveInt = 10
    family_multiplier: PositiveFloat = 2
    family_lookback: PositiveInt = 10
    family_setup_bars: PositiveInt = 6
    family_efficiency_min: float = .2
    maker_exit_ttl_minutes: PositiveInt = 1
    maker_exit_max_attempts: PositiveInt = 3
    ar_lookback: PositiveInt = 120
    ar_entry_sigma: PositiveFloat = 1.5
    ar_recovery_sigma: PositiveFloat = .25
    ar_stop_buffer_sigma: PositiveFloat = .5
    ar_admission_extreme_buffer_sigma: float = 0.0
    ar_target_extension_sigma: float = 0.0
    ar_profit_lock_progress: float = 0.0
    ar_min_confidence: PositiveFloat = 1.5
    ar_min_half_life: PositiveFloat = 2
    ar_max_half_life: PositiveFloat = 30
    ar_setup_ttl_minutes: PositiveInt = 10
    ar_require_up_context: bool = False
    ar_directional_context: bool = False
    ar_context_bars: PositiveInt = 240
    absorption_lookback: PositiveInt = 10
    absorption_min_pressure: PositiveFloat = .25
    absorption_max_displacement_atr: PositiveFloat = .5
    absorption_release_atr: PositiveFloat = .5
    absorption_ttl_minutes: PositiveInt = 5
    absorption_stop_atr: PositiveFloat = 1.25
    absorption_target_atr: PositiveFloat = 2
    absorption_min_target_fee_multiple: float = 0.0
    absorption_require_prior_trend: bool = False
    absorption_allow_price_reset: bool = False
    shock_lookback: PositiveInt = 60
    shock_variance_horizon: PositiveInt = 4
    shock_max_variance_ratio: PositiveFloat = .7
    shock_sigma: PositiveFloat = 2
    shock_recovery_fraction: PositiveFloat = .25
    shock_stop_buffer_atr: PositiveFloat = .25
    shock_setup_bars: PositiveInt = 3
    shock_min_target_fee_multiple: PositiveFloat = 8
    shock_minute_confirmation: bool = False
    shock_setup_minutes: PositiveInt = 9
    shock_require_double_turn: bool = False
    shock_continuation_projection: PositiveFloat = 1
    quality_lookback: PositiveInt = 6
    quality_volume_ratio: PositiveFloat = 1
    quality_continuous_score: bool = False
    quality_min_score: PositiveFloat = .45
    quality_momentum_bars: PositiveInt = 48
    quality_initial_stop_atr: PositiveFloat = 1.25
    quality_trail_activation_atr: PositiveFloat = 1.5
    quality_trail_distance_atr: PositiveFloat = 1
    quality_target_atr: PositiveFloat = 3
    quality_passive_profit_exit: bool = False
    quality_level_exit: bool = False
    quality_level_exit_bars: PositiveInt = 2
    quality_level_buffer_atr: PositiveFloat = .1
    quality_short_boundary_retest: bool = False
    quality_retest_distance_atr: PositiveFloat = .5
    quality_setup_ttl_bars: PositiveInt = 4
    quality_volatility_bar_spec: str = ""
    quality_atr_period: PositiveInt = 14
    quality_direct_boundary_retest: bool = False
    quality_minute_acceptance: bool = False
    quality_acceptance_ttl_minutes: PositiveInt = 20
    quality_total_episode_minutes: PositiveInt = 25
    quality_boundary_acceptance: bool = False
    freshness_mode: str = "wick"
    trend_atr_lookback: PositiveInt = 30
    adaptive_trend_atr: PositiveFloat = 3
    minimum_stop_atr: float = 0.0
    use_volume_balance: bool = False
    minimum_volume_balance: float = 0.0
    require_macro_body: bool = False
    short_require_macro_body: bool = False
    short_macro_body_direction: int = -1
    macro_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    trade_failed_reclaim: bool = False
    reclaim_entry_mode: str = "retest"
    use_atr_trailing: bool = False
    trailing_stop_atr: PositiveFloat = 2
    prior_momentum_bars: int = 0
    efficiency_lookback: PositiveInt = 30
    minimum_price_efficiency: float = 0.0
    efficiency_range_ceiling: float = 0.0
    reclaim_failure_atr: PositiveFloat = .25
    reclaim_target_atr: float = 0.0
    reclaim_break_buffer_atr: PositiveFloat = .1
    reclaim_sweep_fade: bool = False
    reclaim_confirm_recovery: bool = False
    reclaim_stop_buffer_atr: PositiveFloat = .5
    reclaim_setup_ttl_bars: PositiveInt = 3
    reclaim_minimum_reward_risk: PositiveFloat = .5
    estimated_exit_fee_bps: PositiveFloat = 2
    min_trend_spread_bps: PositiveFloat = 10.0
    pullback_tolerance_bps: PositiveFloat = 2.0
    min_reclaim_bps: PositiveFloat = 2.0
    min_body_fraction: PositiveFloat = 0.2
    entry_offset_bps: PositiveFloat = 1.0
    entry_ttl_minutes: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 1.0
    max_hold_minutes: PositiveInt = 120
    passive_time_exit: bool = True
    passive_exit_ttl_minutes: PositiveInt = 5
    cooldown_signal_bars: PositiveInt = 1
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    peer_confirmation: bool = False
    peer_volume_lookback: PositiveInt = 20
    min_peer_pressure: PositiveFloat = 0.2
    select_directional_leader: bool = False
    relative_strength_lookback: PositiveInt = 3


@dataclass
class AssetState:
    instrument_id: InstrumentId
    source_type: BarType
    signal_type: BarType
    subscription_type: BarType
    fast: ExponentialMovingAverage
    slow: ExponentialMovingAverage
    instrument: object = None
    last_signal_ts: int = 0
    last_source_ts: int = 0
    bar: object = None
    previous_bar: object = None
    prior_fast: float = 0.0
    prior_slow: float = 0.0
    ready: bool = False
    exit_pending: bool = False
    soft_pending: bool = False
    soft_deadline: int = 0
    soft_floor: float = 0.0
    cooldown: int = 0
    volumes: deque = field(default_factory=lambda: deque(maxlen=512))
    pressure: float = 0.0
    closes: deque = field(default_factory=lambda: deque(maxlen=2048))
    prior_relative_momentum: float = 0.0
    prior_relative_ts: int = 0
    family_direction: int = 0
    family_flip: int = 0
    family_upper: float = 0.0
    family_lower: float = 0.0
    family_atr: float = 0.0
    family_kama: float = 0.0
    family_er: float = 0.0
    family_previous_er: float = 0.0
    family_chop: float = 100.0
    family_momentum: float = 0.0
    family_transition: float = 0.0
    family_side: object = None
    family_level: float = 0.0
    family_entry_atr: float = 0.0
    family_turn_close: float = 0.0
    family_started: int = 0
    family_age: int = 0
    family_arm_er: float = 0.0
    family_arm_chop: float = 0.0
    exit_maker_id: object = None
    exit_maker_attempts: int = 0
    exit_cancel_attempts: int = 0
    exit_quote_ts: int = 0
    exit_quote_mark: float = 0.0
    exit_next_quote_ts: int = 0
    exit_cancel_wait: bool = False
    exit_unresolved: bool = False
    mark: float = 0.0
    cancel_retry: bool = False
    exit_dispatching: bool = False
    active_opening_id: str | None = None
    opening_deadline: int = 0
    ranges: deque = field(default_factory=lambda: deque(maxlen=512))
    prior_atr: float = 0.0
    noise_rejections: int = 0
    signed_volumes: deque = field(default_factory=lambda: deque(maxlen=512))
    prior_volume_balance: float = 0.0
    context_type: object = None
    context_subscription: object = None
    context_direction: int = 0
    context_ts: int = 0
    context_max_age_ns: int = 0
    context_ranges: deque = field(default_factory=lambda: deque(maxlen=512))
    context_close: float = 0.0
    context_atr: float = 0.0
    reclaim_side: object = None
    reclaim_started: int = 0
    reclaim_deadline: int = 0
    reclaim_close: float = 0.0
    reclaim_target: float = 0.0
    reclaim_stop: float = 0.0
    reclaim_atr: float = 0.0
    reclaim_boundary: float = 0.0
    sweep_seen: bool = False
    sweep_extreme: float = 0.0
    sweep_timestamp: int = 0
    signal_quote: float = 0.0
    signal_target: float = 0.0
    signal_stop: float = 0.0
    entry_target: float = 0.0
    entry_stop: float = 0.0
    entry_side: object = None
    ar_side: object = None
    ar_mu: float = 0.0
    ar_sigma: float = 0.0
    ar_phi: float = 0.0
    ar_intercept: float = 0.0
    ar_half_life: float = 0.0
    ar_confidence: float = 0.0
    ar_started: int = 0
    ar_model_ts: int = 0
    ar_context_return: float = 0.0
    ar_arm_close: float = 0.0
    ar_extreme: float = 0.0
    quality_history: deque = field(default_factory=lambda: deque(maxlen=512))
    quality_side: object = None
    quality_level: float = 0.0
    quality_midpoint: float = 0.0
    quality_inside_count: int = 0
    quality_failure_counts: dict = field(default_factory=dict)
    absorption_side: object = None
    absorption_episode: int = 0
    absorption_started: int = 0
    absorption_asof: int = 0
    absorption_price: float = 0.0
    absorption_atr: float = 0.0
    absorption_pressure: float = 0.0
    absorption_prior_fast: float = 0.0
    absorption_prior_slow: float = 0.0
    absorption_reset_episode: bool = False
    absorption_reset_base: float = 0.0
    absorption_reset_atr: float = 0.0
    absorption_reset_prior_close: float = 0.0
    shock_side: object = None
    shock_started: int = 0
    shock_age: int = 0
    shock_target: float = 0.0
    shock_price: float = 0.0
    shock_extreme: float = 0.0
    shock_atr: float = 0.0
    shock_size: float = 0.0
    shock_ratio: float = 0.0
    shock_scale: float = 0.0
    shock_asof: int = 0
    shock_counts: dict = field(default_factory=dict)
    shock_invalidation: float = 0.0
    shock_first_recovery_ts: int = 0
    shock_retest_ts: int = 0
    shock_preclose: float = 0.0
    shock_pullback_ts: int = 0
    shock_pullback_price: float = 0.0
    shock_pullback_extreme: float = 0.0
    quality_peak: float = 0.0
    quality_age: int = 0
    quality_started: int = 0
    quality_atr: float = 0.0
    quality_episode: int = 0
    signal_atr: float = 0.0
    entry_level: float = 0.0
    level_invalid_closes: int = 0
    entry_atr: float = 0.0
    trailing_extreme: float = 0.0


def ratchet_stop(long, previous_stop, extreme, close, atr_distance):
    """Completed-close extrema only; a protective stop can never loosen."""
    extreme=max(extreme,close) if long else min(extreme,close)
    candidate=extreme-atr_distance if long else extreme+atr_distance
    return extreme,max(previous_stop,candidate) if long else min(previous_stop,candidate)


def prior_variance_ratio(prices,horizon):
    """Descriptive overlapping-return variance ratio, not a significance test."""
    if len(prices)<21 or horizon<2 or horizon>=len(prices)//2 or not all(isfinite(p) and p>0 for p in prices):return None
    returns=[log(b)-log(a) for a,b in zip(prices,prices[1:])]
    center=sum(returns)/len(returns)
    variance=sum((v-center)**2 for v in returns)/(len(returns)-1)
    blocks=[sum(returns[i:i+horizon]) for i in range(len(returns)-horizon+1)]
    block_center=sum(blocks)/len(blocks)
    block_variance=sum((v-block_center)**2 for v in blocks)/(len(blocks)-1)
    middle=median(returns)
    scale=1.4826*median(abs(v-middle) for v in returns)
    if not all(isfinite(v) for v in (variance,block_variance,scale)) or variance<=0 or scale<=0:return None
    ratio=block_variance/(horizon*variance)
    if not all(isfinite(v) for v in (ratio,scale)) or ratio<0:return None
    return ratio,scale


def fit_ar1_level(prices):
    """OLS on supplied completed lag/outcome pairs; caller excludes current bar."""
    if len(prices)<20 or any(not isfinite(p) or p<=0 for p in prices):return None
    xs,ys=prices[:-1],prices[1:]
    n=len(xs)
    mx,my=sum(xs)/n,sum(ys)/n
    sxx=sum((x-mx)**2 for x in xs)
    if not isfinite(sxx) or sxx<=0:return None
    phi=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sxx
    if not isfinite(phi) or not 0<phi<1:return None
    intercept=my-phi*mx
    variance=sum((y-intercept-phi*x)**2 for x,y in zip(xs,ys))/(n-2)
    if not isfinite(variance) or variance<=0:return None
    mu=intercept/(1-phi)
    sigma=sqrt(variance/(1-phi*phi))
    se=sqrt(variance/sxx)
    confidence=(1-phi)/se if se>0 else 0.0
    half_life=-log(2)/log(phi)
    if not all(isfinite(v) and v>0 for v in (mu,sigma,confidence,half_life)):return None
    return dict(phi=phi,intercept=intercept,variance=variance,mu=mu,sigma=sigma,confidence=confidence,half_life=half_life)


def breakout_quality_score(shape,location,relative_volume):
    """Bounded price/volume evidence; outlier volume cannot rescue a doji."""
    return max(0,shape)*max(0,min(1,location))*min(4,max(0,relative_volume))**.5


def prior_price_efficiency(closes,lookback):
    history=list(closes)[:-1]  # _observe has already appended this signal bar.
    if len(history)<lookback+1:return None
    prices=history[-lookback-1:]
    path=sum(abs(b-a) for a,b in zip(prices,prices[1:]))
    return abs(prices[-1]-prices[0])/path if path>0 else 0.0


def pullback_side(state: AssetState, config) -> OrderSide | None:
    """Use a completed bar and EMAs observed before that bar, never future prices."""
    if not state.ready or state.previous_bar is None:
        return None
    bar = state.bar
    if getattr(config,"require_macro_body",False):
        if state.context_ts<=0 or state.context_ts>bar.ts_event or bar.ts_event-state.context_ts>state.context_max_age_ns:
            return None
    fast, slow = state.prior_fast, state.prior_slow
    if min(fast, slow) <= 0:
        return None
    if abs(fast-slow)/slow*10000 < config.min_trend_spread_bps:
        return None
    momentum_bars=getattr(config,"prior_momentum_bars",0)
    if momentum_bars:
        if len(state.closes)<momentum_bars+2:
            return None
        # Only prices available before the reclaim bar define the context.
        prior_move=state.closes[-2]-state.closes[-2-momentum_bars]
        if (fast-slow)*prior_move<=0:
            return None
    if getattr(config,"minimum_price_efficiency",0)>0:
        efficiency=prior_price_efficiency(state.closes,config.efficiency_lookback)
        range_ceiling=getattr(config,"efficiency_range_ceiling",0)
        range_regime=range_ceiling>0 and efficiency is not None and efficiency<=range_ceiling
        if efficiency is None or (efficiency<config.minimum_price_efficiency and not range_regime):
            return None
    close, opened = float(bar.close), float(bar.open)
    width = float(bar.high)-float(bar.low)
    if width <= 0 or abs(close-opened)/width < config.min_body_fraction:
        return None
    displacement = config.min_reclaim_bps/10000
    tolerance = config.pullback_tolerance_bps/10000
    if config.signal_mode == "cross":
        long_episode = float(state.previous_bar.close) <= fast and close > fast*(1+displacement)
        short_episode = float(state.previous_bar.close) >= fast and close < fast*(1-displacement)
    else:
        mode=getattr(config,"freshness_mode","wick")
        close_reset=mode=="close" or (mode=="adaptive" and state.prior_atr>0 and abs(fast-slow)>=config.adaptive_trend_atr*state.prior_atr) or (mode=="adaptive_gentle" and state.prior_atr>0 and abs(fast-slow)<=config.adaptive_trend_atr*state.prior_atr)
        prior_long = float("inf") if mode=="touch" else float(state.previous_bar.close) if close_reset else float(state.previous_bar.low)
        prior_short = -float("inf") if mode=="touch" else float(state.previous_bar.close) if close_reset else float(state.previous_bar.high)
        long_episode = prior_long > fast*(1+tolerance) and float(bar.low) <= fast*(1+tolerance) and close > fast*(1+displacement)
        short_episode = prior_short < fast*(1-tolerance) and float(bar.high) >= fast*(1-tolerance) and close < fast*(1-displacement)
    if config.allow_long and fast > slow and close > opened and long_episode:
        if getattr(config,"require_macro_body",False) and state.context_direction!=1:
            return None
        if not getattr(config,"use_volume_balance",False) or state.prior_volume_balance>=config.minimum_volume_balance:
            return OrderSide.BUY
    if config.allow_short and fast < slow and close < opened and short_episode:
        if getattr(config,"short_require_macro_body",False):
            if state.context_ts<=0 or state.context_ts>bar.ts_event or bar.ts_event-state.context_ts>state.context_max_age_ns or state.context_direction!=getattr(config,"short_macro_body_direction",-1):
                return None
        if getattr(config,"require_macro_body",False) and state.context_direction!=-1:
            return None
        if not getattr(config,"use_volume_balance",False) or state.prior_volume_balance<=-config.minimum_volume_balance:
            return OrderSide.SELL
    return None


def passive_quote(instrument,mark,side,offset_bps,desired=None):
    tick=float(instrument.price_increment)
    for steps in (1,2,4):
        distance=max(mark*offset_bps/10000,steps*tick)
        price=mark-distance if side==OrderSide.BUY else mark+distance
        if desired is not None:
            price=min(price,desired) if side==OrderSide.BUY else max(price,desired)
        rounded=instrument.make_price(price)
        separation=mark-float(rounded) if side==OrderSide.BUY else float(rounded)-mark
        if separation>=tick*(1-1e-8):
            return rounded
    return None


def recovery_profit_stop(long,entry,target,stop,close,progress,fee_bps):
    """Ratchet only after actual close recovery; target/forecast never changes."""
    if progress<=0 or not all(isfinite(v) for v in (entry,target,stop,close,progress,fee_bps)) or entry<=0:
        return stop
    sign=1 if long else -1
    distance=sign*(target-entry)
    locked=entry*(1+sign*fee_bps/10000)
    if distance<=0 or sign*(close-entry)<progress*distance or sign*(close-locked)<=0:
        return stop
    return max(stop,locked) if long else min(stop,locked)


class TrendPullbackBasket(Strategy):
    """Independent assets, one NAV and one global managed exposure ceiling.

    Signals synchronize completed higher-timeframe bars. Actual one-minute bars
    manage pending-order expiry and actual-position risk independently per asset.
    Every opening is a later-event post-only limit, not a market order relabeled
    maker. Stops and expired exits request actual-owned-quantity reduce-only
    POST_ONLY limits; they do not guarantee a fill, stop price or flattening.
    """

    def __init__(self, config: TrendPullbackBasketConfig):
        super().__init__(config)
        c = config
        count = len(c.instrument_ids)
        if count not in (1,2) or len(set(c.instrument_ids)) != count or len(c.bar_types) != count:
            raise ValueError("One or two unique matching fixed markets are required")
        if len({str(i.venue) for i in c.instrument_ids}) != 1:
            raise ValueError("All markets must share one venue and account")
        if getattr(c.oms_type, "name", c.oms_type) not in (None, "NETTING"):
            raise ValueError("NETTING is required")
        if c.fast_ema_period >= c.slow_ema_period or c.signal_mode not in {"cross", "reclaim", "quality_pullback", "quality_failure", "ar1_recovery", "absorption_release", "shock_recovery", "shock_transition"}:
            raise ValueError("Invalid EMA periods or signal_mode")
        if c.public_trend_family not in {"","supertrend_retest","chandelier_momentum","kama_turn","kama_pullback"} or not 2<=c.family_atr_period<=100 or not 2<=c.family_lookback<=100 or not 0<=c.family_efficiency_min<=1 or not isfinite(c.family_multiplier):
            raise ValueError("Invalid completed-bar trend family")
        if c.maker_exit_max_attempts>10 or c.maker_exit_ttl_minutes>30:
            raise ValueError("Maker exit budgets must be bounded")
        if not 20<=c.shock_lookback<=500 or not 2<=c.shock_variance_horizon<c.shock_lookback//2 or not 0<c.shock_recovery_fraction<1 or not 0<c.shock_max_variance_ratio<=1 or not all(isfinite(float(v)) and v>0 for v in (c.shock_max_variance_ratio,c.shock_sigma,c.shock_recovery_fraction,c.shock_stop_buffer_atr,c.shock_min_target_fee_multiple,c.shock_continuation_projection)):
            raise ValueError("Invalid prior-only shock-recovery settings")
        absorption_values=(c.absorption_min_pressure,c.absorption_max_displacement_atr,c.absorption_release_atr,c.absorption_stop_atr,c.absorption_target_atr)
        if not 2<=c.absorption_lookback<=500 or c.absorption_min_pressure>1 or not all(isfinite(float(v)) and v>0 for v in absorption_values):
            raise ValueError("Invalid completed-bar absorption settings")
        if not isfinite(c.absorption_min_target_fee_multiple) or c.absorption_min_target_fee_multiple<0:
            raise ValueError("Invalid prospective target/exit-fee budget")
        ar_values=(c.ar_entry_sigma,c.ar_recovery_sigma,c.ar_stop_buffer_sigma,c.ar_min_confidence,c.ar_min_half_life,c.ar_max_half_life)
        if not 20<=c.ar_lookback<=510 or not all(isfinite(float(v)) for v in ar_values) or c.ar_min_half_life>=c.ar_max_half_life or c.ar_recovery_sigma>=c.ar_entry_sigma:
            raise ValueError("Invalid finite causal AR model settings")
        if not 1<=c.ar_context_bars<=2046:
            raise ValueError("AR context must fit retained prior completed history")
        if not isfinite(c.ar_target_extension_sigma) or c.ar_target_extension_sigma<0:
            raise ValueError("Invalid fixed AR target extension")
        if not isfinite(c.ar_profit_lock_progress) or not 0<=c.ar_profit_lock_progress<1:
            raise ValueError("Invalid actual-recovery profit-lock progress")
        if not isfinite(c.ar_admission_extreme_buffer_sigma) or c.ar_admission_extreme_buffer_sigma<0:
            raise ValueError("Invalid conservative AR payoff uncertainty buffer")
        if c.freshness_mode not in {"wick","close","touch","adaptive","adaptive_gentle"} or c.trend_atr_lookback>512:
            raise ValueError("Invalid freshness mode or retained ATR horizon")
        if c.minimum_stop_atr<0:
            raise ValueError("minimum_stop_atr cannot be negative")
        if not 0<=c.prior_momentum_bars<=510:
            raise ValueError("prior_momentum_bars must fit retained completed history")
        if c.efficiency_lookback>510 or not 0<=c.minimum_price_efficiency<=1:
            raise ValueError("Invalid bounded prior-price efficiency context")
        if not 0<=c.efficiency_range_ceiling<=1 or (c.efficiency_range_ceiling>0 and c.efficiency_range_ceiling>=c.minimum_price_efficiency):
            raise ValueError("Range and coherent-trend efficiency regimes must be separated")
        if max(c.quality_lookback,c.quality_momentum_bars)>510:
            raise ValueError("Quality history must fit retained completed bars")
        if c.quality_min_score>2:
            raise ValueError("Quality score exceeds its bounded attainable range")
        if c.quality_atr_period>512 or (c.quality_volatility_bar_spec and (c.require_macro_body or c.short_require_macro_body)):
            raise ValueError("Invalid or conflicting completed quality volatility context")
        if c.quality_direct_boundary_retest and c.quality_minute_acceptance:
            raise ValueError("Direct and minute-confirmed entry architectures are mutually exclusive")
        if c.short_macro_body_direction not in (-1,1):
            raise ValueError("short_macro_body_direction must be a market candle sign")
        if not 0<=c.minimum_volume_balance<=1:
            raise ValueError("Invalid normalized prior volume-balance threshold")
        if max(c.peer_volume_lookback, c.relative_strength_lookback) > 512:
            raise ValueError("peer lookbacks must not exceed retained history")
        if c.order_fraction > 1 or c.leverage < 1 or c.min_body_fraction > 1:
            raise ValueError("Invalid managed sizing or candle body fraction")
        if not 0.01 <= c.stop_loss_pct < 100 or not 0.01 <= c.take_profit_pct < 100:
            raise ValueError("Stop and target percentages must be in [0.01, 100)")
        if not c.allow_long and not c.allow_short:
            raise ValueError("At least one direction is required")
        self.assets = {}
        self.last_decision_ts = 0
        self._faulted=self._stopping=False
        for ident, source in zip(c.instrument_ids, c.bar_types):
            if source.instrument_id != ident:
                raise ValueError("Each source bar must belong to its matching instrument")
            requested = BarType.from_str(f"{ident}-{c.signal_bar_spec}")
            if requested.spec.timedelta == source.spec.timedelta:
                signal, subscription = source, source
            else:
                signal = requested
                raw = str(source).removeprefix(f"{ident}-")
                prefix, _, origin = raw.rsplit("-", 2)
                subscription = BarType.from_str(f"{signal}@{prefix}-{origin}")
            if timedelta(days=c.warmup_days) < signal.spec.timedelta*c.slow_ema_period:
                raise ValueError("warmup_days must cover the slow EMA")
            self.assets[ident] = AssetState(ident, source, signal, subscription, ExponentialMovingAverage(c.fast_ema_period), ExponentialMovingAverage(c.slow_ema_period))
            if c.require_macro_body or c.short_require_macro_body or c.quality_volatility_bar_spec:
                context=BarType.from_str(f"{ident}-{c.quality_volatility_bar_spec or c.macro_bar_spec}")
                if context==signal:
                    raise ValueError("Quality volatility context must be distinct from signal bars")
                raw=str(source).removeprefix(f"{ident}-")
                prefix,_,origin=raw.rsplit("-",2)
                self.assets[ident].context_type=context
                self.assets[ident].context_max_age_ns=int(context.spec.timedelta.total_seconds()*2_000_000_000)
                self.assets[ident].context_subscription=BarType.from_str(f"{context}@{prefix}-{origin}")
                if timedelta(days=c.warmup_days)<context.spec.timedelta:
                    raise ValueError("Warmup must cover a completed macro bar")
                if c.quality_volatility_bar_spec and timedelta(days=c.warmup_days)<context.spec.timedelta*c.quality_atr_period:
                    raise ValueError("Warmup must cover completed context ATR")

    def on_start(self):
        for state in self.assets.values():
            state.instrument = self.cache.instrument(state.instrument_id)
            if state.instrument is None:
                self.log.error(f"Instrument unavailable: {state.instrument_id}")
                self.stop()
                return
        start = self.clock.utc_now()-timedelta(days=self.config.warmup_days)
        if any(self._position(s) is not None or self._orders(s) for s in self.assets.values()):
            self._faulted=True
            for state in self.assets.values():
                self._hard_exit(state)
        for state in self.assets.values():
            self.subscribe_bars(state.source_type)
            if state.subscription_type == state.source_type:
                self.request_bars(state.signal_type, start=start)
            else:
                self.request_aggregated_bars([state.subscription_type], start=start)
                self.subscribe_bars(state.subscription_type)
            if state.context_subscription is not None:
                self.request_aggregated_bars([state.context_subscription],start=start)
                self.subscribe_bars(state.context_subscription)

    def on_historical_data(self, data):
        if isinstance(data, Bar):
            state = self.assets.get(data.bar_type.instrument_id)
            if state is not None and data.bar_type == state.signal_type:
                self._observe(state, data)
            elif state is not None and data.bar_type==state.context_type:
                self._observe_context(state,data)

    def _observe_context(self,state,bar):
        if bar.ts_event<=state.context_ts:return
        previous=state.context_close if state.context_close>0 else float(bar.open)
        state.context_ranges.append(max(float(bar.high)-float(bar.low),abs(float(bar.high)-previous),abs(float(bar.low)-previous)))
        state.context_close=float(bar.close)
        period=self.config.quality_atr_period
        state.context_atr=sum(list(state.context_ranges)[-period:])/period if len(state.context_ranges)>=period else 0.0
        change=float(bar.close)-float(bar.open)
        state.context_direction=1 if change>0 else -1 if change<0 else 0
        state.context_ts=bar.ts_event

    def _observe(self, state, bar):
        if bar.ts_event <= state.last_signal_ts:
            return
        state.ready = state.fast.initialized and state.slow.initialized
        state.prior_fast, state.prior_slow = state.fast.value, state.slow.value
        state.previous_bar, state.bar = state.bar, bar
        if not hasattr(state,"ranges"):
            state.ranges=deque(maxlen=512)
        length=getattr(self.config,"trend_atr_lookback",30)
        reference=list(state.ranges)[-length:]
        state.prior_atr=sum(reference)/len(reference) if reference else 0.0
        previous_close=float(state.previous_bar.close) if state.previous_bar is not None and hasattr(state.previous_bar,"close") else float(bar.open)
        state.ranges.append(max(float(bar.high)-float(bar.low),abs(float(bar.high)-previous_close),abs(float(bar.low)-previous_close)))
        n = self.config.peer_volume_lookback
        baseline = sum(list(state.volumes)[-n:])/n if len(state.volumes) >= n else 0.0
        width = float(bar.high)-float(bar.low)
        state.pressure = (float(bar.close)-float(bar.open))/width*float(bar.volume)/baseline if width > 0 and baseline > 0 else 0.0
        if not hasattr(state,"signed_volumes"):
            state.signed_volumes=deque(maxlen=512)
        denominator=sum(list(state.volumes)[-length:])
        numerator=sum(list(state.signed_volumes)[-length:])
        state.prior_volume_balance=numerator/denominator if denominator>0 else 0.0
        state.signed_volumes.append((float(bar.close)-float(bar.open))/width*float(bar.volume) if width>0 else 0.0)
        state.volumes.append(float(bar.volume))
        lookback = getattr(self.config, "relative_strength_lookback", 3)
        state.prior_relative_momentum=state.closes[-1]/state.closes[-1-lookback]-1 if len(state.closes)>=lookback+1 and state.closes[-1-lookback]>0 else 0.0
        state.prior_relative_ts=getattr(state.previous_bar,"ts_event",0) if len(state.closes)>=lookback+1 else 0
        state.closes.append(float(bar.close))
        if not hasattr(state,"quality_history"):state.quality_history=deque(maxlen=512)
        state.quality_history.append((float(bar.open),float(bar.high),float(bar.low),float(bar.close),float(bar.volume)))
        state.fast.update_raw(float(bar.close))
        state.slow.update_raw(float(bar.close))
        state.last_signal_ts = bar.ts_event
        if getattr(self.config,"public_trend_family",""):
            self._update_public_trend_family(state)

    def on_bar(self, bar):
        state = self.assets.get(bar.bar_type.instrument_id)
        if state is None or state.instrument is None:
            return
        if bar.bar_type==state.source_type and bar.ts_event>=state.last_source_ts:
            observed=float(bar.close)
            if isfinite(observed) and observed>0:state.mark=observed
        if self._faulted or self._stopping:
            if bar.bar_type==state.source_type:state.last_source_ts=max(state.last_source_ts,bar.ts_event)
            for item in self.assets.values():
                self._hard_exit(item)
            return
        if bar.bar_type==state.context_type:
            self._observe_context(state,bar)
            return
        if bar.bar_type == state.source_type and bar.ts_event > state.last_source_ts:
            if state.last_source_ts and bar.ts_event-state.last_source_ts>120_000_000_000:
                self._faulted=True
                for item in self.assets.values():
                    self._hard_exit(item)
                return
            state.last_source_ts = bar.ts_event
            state.mark=float(bar.close)
            self._manage_asset(state, bar)
            if getattr(self.config,"signal_mode",None)=="quality_pullback" and getattr(self.config,"quality_minute_acceptance",False):
                self._confirm_quality_minute(state,bar)
            if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"} and self.config.shock_minute_confirmation:
                self._confirm_shock_minute(state,bar)
        if bar.bar_type == state.signal_type:
            self._observe(state, bar)
            self._evaluate_batch(bar.ts_event)

    def _orders(self, state):
        return list(self.cache.orders_open(instrument_id=state.instrument_id, strategy_id=self.id))+list(self.cache.orders_inflight(instrument_id=state.instrument_id, strategy_id=self.id))

    def _position(self, state):
        positions = self.cache.positions_open(instrument_id=state.instrument_id, strategy_id=self.id)
        return positions[0] if positions else None

    def _evaluate_batch(self, timestamp):
        if getattr(self,"_faulted",False) or getattr(self,"_stopping",False):
            return
        if any(s.exit_pending or s.soft_pending for s in self.assets.values()):return
        if timestamp <= self.last_decision_ts or any(s.last_signal_ts != timestamp for s in self.assets.values()):
            return
        self.last_decision_ts = timestamp
        for state in self.assets.values():
            if state.cooldown:
                state.cooldown -= 1
                continue
            if state.exit_pending or state.soft_pending or self._position(state) is not None or self._orders(state):
                continue
            if getattr(self.config,"public_trend_family",""):direction=self._public_trend_family_side(state)
            elif getattr(self.config,"signal_mode",None)=="ar1_recovery":direction=self._ar1_recovery_side(state)
            elif getattr(self.config,"signal_mode",None)=="quality_pullback":direction=self._quality_pullback_side(state)
            elif getattr(self.config,"signal_mode",None)=="quality_failure":direction=self._quality_failure_side(state)
            elif getattr(self.config,"signal_mode",None)=="absorption_release":direction=self._absorption_release_side(state)
            elif getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"}:direction=self._shock_recovery_side(state)
            elif getattr(self.config,"trade_failed_reclaim",False):direction=self._failed_reclaim_side(state,timestamp)
            else:direction=pullback_side(state,self.config)
            if direction is not None and getattr(self.config, "peer_confirmation", False) and not self._peer_confirms(state, direction):
                continue
            if direction is not None and getattr(self.config, "select_directional_leader", False) and not self._leader_confirms(state, direction):
                continue
            if direction is not None:
                self._open(state, direction, float(state.bar.close))

    def _update_public_trend_family(self,state):
        c=self.config
        h=list(state.quality_history)
        state.family_flip=0
        n=max(c.family_atr_period,c.family_lookback)
        if len(h)<n+1:return
        if not all(all(isfinite(v) for v in row[:4]) and row[1]>=row[2]>0 for row in h[-n-1:]):return
        tr=[max(b[1]-b[2],abs(b[1]-a[3]),abs(b[2]-a[3])) for a,b in zip(h[-c.family_atr_period-1:],h[-c.family_atr_period:])]
        atr=(state.family_atr*(c.family_atr_period-1)+tr[-1])/c.family_atr_period if state.family_atr>0 else sum(tr)/len(tr)
        if atr<=0 or not isfinite(atr):return
        window=h[-c.family_lookback-1:]
        closes=[x[3] for x in window]
        path=sum(abs(b-a) for a,b in zip(closes,closes[1:]))
        er=abs(closes[-1]-closes[0])/path if path>0 else 0.0
        ranges=[max(b[1]-b[2],abs(b[1]-a[3]),abs(b[2]-a[3])) for a,b in zip(window,window[1:])]
        span=max(x[1] for x in window[1:])-min(x[2] for x in window[1:])
        state.family_chop=100*log(max(1,sum(ranges)/span))/log(c.family_lookback) if span>0 else 100
        old_direction=state.family_direction
        opened,high,low,close,_=h[-1]
        previous=h[-2][3]
        mult=c.family_multiplier
        if c.public_trend_family in {"kama_turn","kama_pullback"}:
            old=state.family_kama if state.family_kama>0 else sum(closes[:-1])/len(closes[:-1])
            smoothing=(er*(2/3-2/31)+2/31)**2
            value=old+smoothing*(close-old)
            delta=value-old
            direction=1 if delta>0 else -1 if delta<0 else old_direction
            if c.public_trend_family=="kama_pullback":
                # Preserve an existing adaptive regime across a small real
                # counter-pullback, rather than arming on a fresh slope flip.
                direction=1 if close>old+.5*atr else -1 if close<old-.5*atr else old_direction
                if not direction:direction=1 if delta>0 else -1 if delta<0 else 0
                if old_direction and direction==old_direction and old_direction*(previous-old)>0 and old_direction*(close-old)<=0:
                    state.family_flip=old_direction
            state.family_transition=old
            state.family_kama=value
        else:
            if c.public_trend_family=="supertrend_retest":
                raw_upper=(high+low)/2+mult*atr
                raw_lower=(high+low)/2-mult*atr
            else:
                raw_upper=min(x[2] for x in window[1:])+mult*atr
                raw_lower=max(x[1] for x in window[1:])-mult*atr
            upper=raw_upper if state.family_upper<=0 or raw_upper<state.family_upper or previous>state.family_upper else state.family_upper
            lower=raw_lower if state.family_lower<=0 or raw_lower>state.family_lower or previous<state.family_lower else state.family_lower
            direction=old_direction
            crossed_upper=close>state.family_upper and (c.public_trend_family!="chandelier_momentum" or previous<=state.family_upper)
            crossed_lower=close<state.family_lower and (c.public_trend_family!="chandelier_momentum" or previous>=state.family_lower)
            if old_direction<0 and crossed_upper:direction=1
            elif old_direction>0 and crossed_lower:direction=-1
            elif not old_direction:direction=1 if close>=sum(closes)/len(closes) else -1
            state.family_transition=state.family_upper if direction>0 else state.family_lower
            state.family_upper,state.family_lower=upper,lower
        if c.public_trend_family!="kama_pullback" and old_direction and direction!=old_direction:state.family_flip=direction
        state.family_direction=direction
        state.family_atr=atr
        state.family_previous_er,state.family_er=state.family_er,er
        state.family_momentum=close-h[-min(4,len(h))][3]

    def _public_trend_family_side(self,state):
        c=self.config
        bar=state.bar
        close,opened,high,low=map(float,(bar.close,bar.open,bar.high,bar.low))
        if state.family_side is not None:
            if bar.ts_event<=state.family_started:return None
            state.family_age+=1
            sign=1 if state.family_side==OrderSide.BUY else -1
            if state.family_age>c.family_setup_bars or state.family_direction!=sign:
                state.family_side=None
                return None
            atr,level=state.family_entry_atr,state.family_level
            if c.public_trend_family=="chandelier_momentum":
                accepted=sign*(close-state.family_turn_close)>=.1*atr and sign*(close-opened)>0
                desired=close-sign*.1*atr
            else:
                touched=low<=level+.25*atr if sign>0 else high>=level-.25*atr
                accepted=touched and sign*(close-level)>=.1*atr and sign*(close-opened)>0
                desired=level+sign*.1*atr
            if not accepted:return None
            side=state.family_side
            state.family_side=None
            state.signal_quote=desired
            state.signal_atr=atr
            state.quality_level=level
            state.quality_started=state.family_started
            return side
        sign=state.family_flip
        if not sign or state.family_atr<=0:return None
        if (sign>0 and not c.allow_long) or (sign<0 and not c.allow_short):return None
        if c.public_trend_family=="supertrend_retest" and state.family_chop>61.8:return None
        if c.public_trend_family=="chandelier_momentum" and sign*state.family_momentum<.25*state.family_atr:return None
        if c.public_trend_family=="kama_turn" and (state.family_er<c.family_efficiency_min or state.family_er<=state.family_previous_er):return None
        if c.public_trend_family=="kama_pullback" and state.family_previous_er<c.family_efficiency_min:return None
        state.family_side=OrderSide.BUY if sign>0 else OrderSide.SELL
        if state.family_transition<=0:
            state.family_side=None
            return None
        state.family_level=state.family_transition
        state.family_entry_atr=state.family_atr
        state.family_turn_close=close
        state.family_started=bar.ts_event
        state.family_age=0
        state.family_arm_er=state.family_er
        state.family_arm_chop=state.family_chop
        return None

    def _confirm_shock_minute(self,state,bar):
        if self._faulted or self._stopping or state.exit_pending or state.soft_pending or state.shock_side is None:return
        if self._position(state) is not None or self._orders(state):return
        side=self._confirm_shock_recovery_side(state,bar)
        if side is not None:self._open(state,side,float(bar.close))

    def _confirm_shock_recovery_side(self,state,bar):
        c=self.config
        if state.shock_side is None or bar.ts_event<=state.shock_started:return None
        opened,high,low,close=map(float,(bar.open,bar.high,bar.low,bar.close))
        if not all(isfinite(v) and v>0 for v in (opened,high,low,close)) or not low<=min(opened,close)<=max(opened,close)<=high:return None
        if getattr(c,"shock_minute_confirmation",False):
            expired=bar.ts_event-state.shock_started>c.shock_setup_minutes*60_000_000_000
        else:
            state.shock_age+=1
            expired=state.shock_age>c.shock_setup_bars
        sign=1 if state.shock_side==OrderSide.BUY else -1
        state.shock_extreme=min(state.shock_extreme,low) if sign>0 else max(state.shock_extreme,high)
        target_spent=high>=state.shock_target if sign>0 else low<=state.shock_target
        if expired or target_spent:
            key="expired" if expired else "target_recovered_before_confirm"
            state.shock_counts[key]=state.shock_counts.get(key,0)+1
            state.shock_side=None
            return None
        transition=getattr(c,"signal_mode",None)=="shock_transition"
        if transition or getattr(c,"shock_require_double_turn",False):
            invalidated=low<=state.shock_invalidation if sign>0 else high>=state.shock_invalidation
            if invalidated:
                state.shock_counts["initial_invalidation"]=state.shock_counts.get("initial_invalidation",0)+1
                state.shock_side=None
                return None
        if transition:
            if not state.shock_pullback_ts:
                if sign*(state.shock_price-close)>=c.shock_recovery_fraction*state.shock_size:
                    state.shock_pullback_ts=bar.ts_event
                    state.shock_pullback_price=close
                    state.shock_pullback_extreme=low if sign>0 else high
                    state.shock_counts["pullback_observed"]=state.shock_counts.get("pullback_observed",0)+1
                return None
            if bar.ts_event<=state.shock_pullback_ts:return None
            state.shock_pullback_extreme=min(state.shock_pullback_extreme,low) if sign>0 else max(state.shock_pullback_extreme,high)
            if sign*(close-state.shock_pullback_price)<c.shock_recovery_fraction*state.shock_size or sign*(close-opened)<=0:return None
        elif getattr(c,"shock_require_double_turn",False):
            if not state.shock_first_recovery_ts:
                if sign*(close-state.shock_price)>=c.shock_recovery_fraction*state.shock_size and sign*(close-opened)>0:
                    state.shock_first_recovery_ts=bar.ts_event
                    state.shock_counts["first_giveback"]=state.shock_counts.get("first_giveback",0)+1
                return None
            if bar.ts_event<=state.shock_first_recovery_ts:return None
            if not state.shock_retest_ts:
                if sign*(close-state.shock_price)<=0:
                    state.shock_retest_ts=bar.ts_event
                    state.shock_counts["retested"]=state.shock_counts.get("retested",0)+1
                return None
            if bar.ts_event<=state.shock_retest_ts or sign*(close-state.shock_price)<=0 or sign*(close-opened)<=0:return None
        elif sign*(close-state.shock_price)<c.shock_recovery_fraction*state.shock_size or sign*(close-opened)<=0:return None
        side=state.shock_side
        state.shock_counts["confirmed"]=state.shock_counts.get("confirmed",0)+1
        state.shock_side=None
        state.signal_quote=close
        state.signal_target=state.shock_target
        if transition:
            tightened=state.shock_pullback_extreme-sign*c.shock_stop_buffer_atr*state.shock_atr
            state.signal_stop=max(state.shock_invalidation,tightened) if sign>0 else min(state.shock_invalidation,tightened)
        else:
            state.signal_stop=state.shock_invalidation if getattr(c,"shock_require_double_turn",False) else state.shock_extreme-sign*c.shock_stop_buffer_atr*state.shock_atr
        return side

    def _shock_recovery_side(self,state):
        c=self.config
        counts=getattr(state,"shock_counts",None)
        if counts is None:
            counts={}
            state.shock_counts=counts
        bar=state.bar
        opened,high,low,close=map(float,(bar.open,bar.high,bar.low,bar.close))
        if not all(isfinite(v) and v>0 for v in (opened,high,low,close)) or not low<=min(opened,close)<=max(opened,close)<=high:return None
        if state.shock_side is not None:
            if getattr(c,"shock_minute_confirmation",False):return None
            return self._confirm_shock_recovery_side(state,bar)
        history=list(state.quality_history)[:-1]
        if len(history)<max(c.shock_lookback+1,15) or state.previous_bar is None or state.previous_bar.ts_event>=bar.ts_event:return None
        prices=[row[3] for row in history[-c.shock_lookback-1:]]
        model=prior_variance_ratio(prices,c.shock_variance_horizon)
        if model is None:
            counts["invalid_model"]=counts.get("invalid_model",0)+1
            return None
        if model[0]>=c.shock_max_variance_ratio:
            counts["variance_rejected"]=counts.get("variance_rejected",0)+1
            return None
        delta=log(close)-log(prices[-1])
        if abs(delta)<c.shock_sigma*model[1]:
            counts["no_return_shock"]=counts.get("no_return_shock",0)+1
            return None
        transition=getattr(c,"signal_mode",None)=="shock_transition"
        side=OrderSide.BUY if (delta>0 if transition else delta<0) else OrderSide.SELL
        if (side==OrderSide.BUY and not c.allow_long) or (side==OrderSide.SELL and not c.allow_short):return None
        ranges=history[-15:]
        if not all(all(isfinite(v) for v in row[:4]) and row[1]>=row[2]>0 and row[2]<=row[0]<=row[1] and row[2]<=row[3]<=row[1] for row in ranges):return None
        atr=sum(max(x[1]-x[2],abs(x[1]-p[3]),abs(x[2]-p[3])) for p,x in zip(ranges,ranges[1:]))/14
        if not isfinite(atr) or atr<=0:return None
        state.shock_side=side
        counts["armed"]=counts.get("armed",0)+1
        state.shock_started=bar.ts_event
        state.shock_age=0
        state.shock_target=prices[-1]
        state.shock_preclose=prices[-1]
        state.shock_price=close
        state.shock_extreme=low if side==OrderSide.BUY else high
        state.shock_atr=atr
        state.shock_size=abs(close-prices[-1])
        if transition:state.shock_target=close+(1 if side==OrderSide.BUY else -1)*c.shock_continuation_projection*state.shock_size
        state.shock_ratio,state.shock_scale=model
        state.shock_asof=state.previous_bar.ts_event
        sign=1 if side==OrderSide.BUY else -1
        state.shock_invalidation=(state.shock_preclose if transition else state.shock_extreme)-sign*c.shock_stop_buffer_atr*atr
        state.shock_first_recovery_ts=state.shock_retest_ts=0
        state.shock_pullback_ts=0
        state.shock_pullback_price=state.shock_pullback_extreme=0.0
        return None

    def _absorption_release_side(self,state):
        c=self.config
        bar=state.bar
        close,opened=float(bar.close),float(bar.open)
        if not all(isfinite(v) and v>0 for v in (close,opened)):return None
        if state.absorption_side is not None:
            if bar.ts_event<=state.absorption_started:return None
            if bar.ts_event-state.absorption_started>c.absorption_ttl_minutes*60_000_000_000:
                state.absorption_side=None
                return None
            sign=1 if state.absorption_side==OrderSide.BUY else -1
            if sign*(close-state.absorption_price)<c.absorption_release_atr*state.absorption_atr or sign*(close-opened)<=0:return None
            side=state.absorption_side
            state.absorption_side=None
            state.signal_quote=close
            state.signal_target=close+sign*c.absorption_target_atr*state.absorption_atr
            state.signal_stop=close-sign*c.absorption_stop_atr*state.absorption_atr
            return side
        prior=list(state.quality_history)[:-1]
        if len(prior)<max(c.absorption_lookback,15) or state.previous_bar is None or state.previous_bar.ts_event>=bar.ts_event:return None
        window=prior[-c.absorption_lookback:]
        if not all(all(isfinite(v) for v in x) and x[1]>=x[2]>0 and x[2]<=x[0]<=x[1] and x[2]<=x[3]<=x[1] and x[4]>=0 for x in prior[-max(c.absorption_lookback,15):]):return None
        ranges=prior[-15:]
        atr=sum(max(x[1]-x[2],abs(x[1]-p[3]),abs(x[2]-p[3])) for p,x in zip(ranges,ranges[1:]))/14
        volume=sum(x[4] for x in window)
        pressure=sum((2*x[3]-x[1]-x[2])/(x[1]-x[2])*x[4] for x in window if x[1]>x[2])/volume if volume>0 else 0
        displacement=abs(window[-1][3]-window[0][3])
        direction=1 if pressure>=c.absorption_min_pressure else -1 if pressure<=-c.absorption_min_pressure else 0
        if atr<=0 or displacement>c.absorption_max_displacement_atr*atr:direction=0
        if not direction:
            state.absorption_episode=0
            return None
        fresh_reset=False
        reset_base=reset_atr=reset_prior_close=0.0
        if direction==state.absorption_episode:
            if not getattr(c,"absorption_allow_price_reset",False):return None
            reset_base,reset_atr=state.absorption_price,state.absorption_atr
            reset_prior_close=float(state.previous_bar.close)
            if not all(isfinite(v) and v>0 for v in (reset_base,reset_atr,reset_prior_close)):return None
            # A real completed favorable excursion then counter-crossing of the
            # old frozen base defines a NEW price episode, never a timed rearm.
            if state.previous_bar.ts_event<=state.absorption_started or direction*(reset_prior_close-reset_base)<.5*reset_atr or direction*(close-reset_base)>0:return None
            fresh_reset=True
        state.absorption_episode=direction
        side=OrderSide.BUY if direction>0 else OrderSide.SELL
        if (side==OrderSide.BUY and not c.allow_long) or (side==OrderSide.SELL and not c.allow_short):return None
        if getattr(c,"absorption_require_prior_trend",False):
            if not all(isfinite(v) and v>0 for v in (state.prior_fast,state.prior_slow)) or direction*(state.prior_fast-state.prior_slow)<=0:return None
        if not fresh_reset and abs(close-window[-1][3])>.25*atr:return None
        state.absorption_side=side
        state.absorption_started=bar.ts_event
        state.absorption_asof=state.previous_bar.ts_event
        state.absorption_price=close
        state.absorption_atr=atr
        state.absorption_pressure=pressure
        state.absorption_prior_fast=state.prior_fast if getattr(c,"absorption_require_prior_trend",False) else 0.0
        state.absorption_prior_slow=state.prior_slow if getattr(c,"absorption_require_prior_trend",False) else 0.0
        state.absorption_reset_episode=fresh_reset
        state.absorption_reset_base=reset_base
        state.absorption_reset_atr=reset_atr
        state.absorption_reset_prior_close=reset_prior_close
        return None

    def _ar1_recovery_side(self,state):
        c=self.config
        bar=state.bar
        close,opened=float(bar.close),float(bar.open)
        if not all(isfinite(v) and v>0 for v in (close,opened,float(bar.high),float(bar.low))):return None
        if state.ar_side is not None:
            if bar.ts_event<=state.ar_started:return None
            deviation_sign=1 if state.ar_side==OrderSide.SELL else -1
            if bar.ts_event-state.ar_started>c.ar_setup_ttl_minutes*60_000_000_000 or deviation_sign*(close-state.ar_mu)<=0:
                state.ar_side=None
                return None
            state.ar_extreme=max(state.ar_extreme,float(bar.high)) if deviation_sign>0 else min(state.ar_extreme,float(bar.low))
            recovery=deviation_sign*(state.ar_extreme-close)>=c.ar_recovery_sigma*state.ar_sigma
            progressed=deviation_sign*(state.ar_arm_close-close)>=.1*state.ar_sigma
            if recovery and progressed and deviation_sign*(close-opened)<0:
                side=state.ar_side
                state.ar_side=None
                state.signal_quote=close
                state.signal_target=state.ar_mu-deviation_sign*getattr(c,"ar_target_extension_sigma",0)*state.ar_sigma
                state.signal_stop=state.ar_extreme+deviation_sign*c.ar_stop_buffer_sigma*state.ar_sigma
                return side
            return None
        # _observe appended this completed bar. Do not fit it or any future row.
        history=list(state.closes)[:-1]
        if len(history)<c.ar_lookback+1 or state.previous_bar is None or state.previous_bar.ts_event>=bar.ts_event:return None
        context_return=0.0
        if getattr(c,"ar_require_up_context",False) or getattr(c,"ar_directional_context",False):
            context_bars=c.ar_context_bars
            if context_bars>2046 or len(history)<context_bars+1:return None
            current,prior=history[-1],history[-1-context_bars]
            if not all(isfinite(v) and v>0 for v in (current,prior)):return None
            context_return=current/prior-1
            if context_return==0 or (getattr(c,"ar_require_up_context",False) and context_return<0):return None
        prices=history[-c.ar_lookback-1:]
        model=fit_ar1_level(prices)
        if model is None:return None
        if model['confidence']<c.ar_min_confidence or not c.ar_min_half_life<=model['half_life']<=c.ar_max_half_life or not min(prices)<=model['mu']<=max(prices):return None
        mu,sigma=model['mu'],model['sigma']
        threshold=c.ar_entry_sigma*sigma
        # Both prices are compared with ONE already-fitted level: model drift
        # alone cannot manufacture a new excursion in an unchanged price stance.
        if abs(prices[-1]-mu)>=threshold or abs(close-mu)<threshold:return None
        side=OrderSide.SELL if close>mu else OrderSide.BUY
        if getattr(c,"ar_directional_context",False):
            if (side==OrderSide.BUY and context_return<=0) or (side==OrderSide.SELL and context_return>=0):return None
        if (side==OrderSide.BUY and not c.allow_long) or (side==OrderSide.SELL and not c.allow_short):return None
        state.ar_side=side
        state.ar_mu,state.ar_sigma,state.ar_phi=mu,sigma,model['phi']
        state.ar_intercept,state.ar_half_life=model['intercept'],model['half_life']
        state.ar_confidence=model['confidence']
        state.ar_started=bar.ts_event
        state.ar_model_ts=state.previous_bar.ts_event
        state.ar_context_return=context_return
        state.ar_arm_close=close
        state.ar_extreme=float(bar.high) if side==OrderSide.SELL else float(bar.low)
        return None

    def _confirm_quality_minute(self,state,bar):
        if self._faulted or self._stopping or state.exit_pending or state.soft_pending or state.quality_side is None:return
        if self._position(state) is not None or self._orders(state) or bar.ts_event<=state.quality_started:return
        side=state.quality_side
        sign=1 if side==OrderSide.BUY else -1
        atr,level=state.quality_atr,state.quality_level
        opened,high,low,close=map(float,(bar.open,bar.high,bar.low,bar.close))
        quote=level+sign*self.config.quality_retest_distance_atr*atr
        target=quote+sign*self.config.quality_target_atr*atr
        adverse=low<level-.5*atr if sign>0 else high>level+.5*atr
        if adverse or bar.ts_event-state.quality_started>self.config.quality_acceptance_ttl_minutes*60_000_000_000 or sign*(close-target)>=0:
            state.quality_side=None
            return
        touched=low<=quote if sign>0 else high>=quote
        rejected=sign*(close-quote)>=.1*atr and sign*(close-opened)>0
        if touched and rejected:
            state.quality_side=None
            state.signal_quote=quote
            state.signal_atr=atr
            self._open(state,side,close)

    def _quality_failure_side(self,state):
        counts=getattr(state,"quality_failure_counts",None)
        if counts is None:
            counts={}
            state.quality_failure_counts=counts
        if state.quality_side is None:
            self._quality_pullback_side(state)
            if state.quality_side is not None:counts["armed"]=counts.get("armed",0)+1
            return None
        bar=state.bar
        if bar.ts_event<=state.quality_started:return None
        state.quality_age+=1
        sign=1 if state.quality_side==OrderSide.BUY else -1
        opened,high,low,close=map(float,(bar.open,bar.high,bar.low,bar.close))
        if not all(isfinite(v) and v>0 for v in (opened,high,low,close,state.quality_midpoint,state.quality_atr)):
            state.quality_side=None
            state.quality_inside_count=0
            return None
        state.quality_peak=max(state.quality_peak,high) if sign>0 else min(state.quality_peak,low)
        if state.quality_age>self.config.quality_setup_ttl_bars or sign*(close-state.quality_midpoint)<=0:
            key="expired" if state.quality_age>self.config.quality_setup_ttl_bars else "midpoint_already_recovered"
            counts[key]=counts.get(key,0)+1
            state.quality_side=None
            state.quality_inside_count=0
            return None
        inside=sign*(close-state.quality_level)<-.1*state.quality_atr
        state.quality_inside_count=state.quality_inside_count+1 if inside else 0
        if state.quality_inside_count<2 or sign*(close-opened)>=0:return None
        side=OrderSide.SELL if sign>0 else OrderSide.BUY
        counts["confirmed"]=counts.get("confirmed",0)+1
        state.quality_side=None
        # Confirmation is not a fill. Wait for a genuine passive boundary retest
        # rather than chasing the second interior close after reward disappeared.
        state.signal_quote=state.quality_level-sign*.1*state.quality_atr
        state.signal_target=state.quality_midpoint
        state.signal_stop=state.quality_peak+sign*.25*state.quality_atr
        return side

    def _quality_pullback_side(self,state):
        prior=list(state.quality_history)[:-1]
        c=self.config
        if not state.ready or len(prior)<max(c.quality_lookback,15,c.quality_momentum_bars):return None
        opened,high,low,close,volume=state.quality_history[-1]
        fast,slow=state.prior_fast,state.prior_slow
        if state.quality_side is not None:
            if getattr(c,"quality_minute_acceptance",False):return None
            if state.bar.ts_event<=state.quality_started:return None
            state.quality_age+=1
            sign=1 if state.quality_side==OrderSide.BUY else -1
            level,atr,peak=state.quality_level,state.quality_atr,state.quality_peak
            adverse=low<level-.5*atr if sign>0 else high>level+.5*atr
            if adverse or state.quality_age>getattr(c,"quality_setup_ttl_bars",4):
                state.quality_side=None
                return None
            touched=sign*(peak-(low if sign>0 else high))>=.5*atr
            recovered=sign*(close-peak)>=-.25*atr and sign*(close-level)>=.1*atr and sign*(close-opened)>0
            if getattr(c,"quality_boundary_acceptance",False):
                region=level+sign*c.quality_retest_distance_atr*atr
                touched=low<=region if sign>0 else high>=region
                recovered=sign*(close-region)>=.1*atr and sign*(close-opened)>0
            if touched and recovered and (fast>slow if sign>0 else fast<slow):
                side=state.quality_side
                state.quality_side=None
                state.signal_quote=close-sign*.1*atr
                if sign<0 and getattr(c,"quality_short_boundary_retest",False):
                    state.signal_quote=level-c.quality_retest_distance_atr*atr
                state.signal_atr=atr
                return side
            state.quality_peak=max(peak,high) if sign>0 else min(peak,low)
            return None
        n=c.quality_lookback
        window=prior[-n:]
        hi,lo=max(x[1] for x in window),min(x[2] for x in window)
        if state.quality_episode:
            if state.quality_episode*(close-(hi+lo)/2)>0:return None
            state.quality_episode=0
        ranges=prior[-15:]
        atr=sum(max(x[1]-x[2],abs(x[1]-p[3]),abs(x[2]-p[3])) for p,x in zip(ranges,ranges[1:]))/14
        if getattr(c,"quality_volatility_bar_spec",""):
            if state.context_ts<=0 or state.context_ts>state.bar.ts_event or state.bar.ts_event-state.context_ts>state.context_max_age_ns:
                return None
            atr=state.context_atr
        baseline=sum(x[4] for x in window)/n
        if atr<=0 or baseline<=0 or high<=low:return None
        sign=1 if close>hi+.25*atr else -1 if close<lo-.25*atr else 0
        if not sign or (sign>0 and not c.allow_long) or (sign<0 and not c.allow_short):return None
        shape=sign*(close-opened)/(high-low)
        location=(close-low)/(high-low) if sign>0 else (high-close)/(high-low)
        if getattr(c,"quality_continuous_score",False):
            score=breakout_quality_score(shape,location,volume/(baseline*c.quality_volume_ratio))
            if score<c.quality_min_score:return None
        elif shape<.5 or location<.75 or volume<baseline*c.quality_volume_ratio:return None
        if (fast<=slow if sign>0 else fast>=slow) or sign*(close-prior[-c.quality_momentum_bars][3])<=0:return None
        state.quality_side=OrderSide.BUY if sign>0 else OrderSide.SELL
        state.quality_level=hi if sign>0 else lo
        state.quality_midpoint=(hi+lo)/2
        state.quality_inside_count=0
        state.quality_peak=high if sign>0 else low
        state.quality_age=0
        state.quality_started=state.bar.ts_event
        state.quality_atr=atr
        state.quality_episode=sign
        if getattr(c,"quality_direct_boundary_retest",False):
            side=state.quality_side
            state.quality_side=None
            state.signal_quote=state.quality_level+sign*c.quality_retest_distance_atr*atr
            state.signal_atr=atr
            return side
        return None

    def _failed_reclaim_side(self,state,timestamp):
        bar=state.bar
        close,opened=float(bar.close),float(bar.open)
        if state.reclaim_side is not None:
            if timestamp<=state.reclaim_started:return None
            sign=1 if state.reclaim_side==OrderSide.BUY else -1
            extension=getattr(self.config,"reclaim_target_atr",0)>0
            if timestamp>=state.reclaim_deadline or (not extension and sign*(close-state.reclaim_target)<=0):
                state.reclaim_side=None
                return None
            confirmation=extension and getattr(self.config,"reclaim_sweep_fade",False) and getattr(self.config,"reclaim_confirm_recovery",False)
            if confirmation and state.sweep_seen:
                state.sweep_extreme=min(state.sweep_extreme,float(bar.low)) if sign>0 else max(state.sweep_extreme,float(bar.high))
                regained=sign*(close-state.reclaim_boundary)>=self.config.reclaim_break_buffer_atr*state.reclaim_atr
                if timestamp>state.sweep_timestamp and regained and sign*(close-opened)>0:
                    state.signal_quote=close
                    state.signal_target=close+sign*self.config.reclaim_target_atr*state.reclaim_atr
                    state.signal_stop=state.sweep_extreme-sign*self.config.reclaim_stop_buffer_atr*state.reclaim_atr
                    state.reclaim_side=None
                    state.sweep_seen=False
                    return OrderSide.BUY if sign>0 else OrderSide.SELL
                return None
            failed=sign*(state.reclaim_close-close)>=self.config.reclaim_failure_atr*state.reclaim_atr
            if extension:
                failed=failed and sign*(close-state.reclaim_boundary)<-self.config.reclaim_break_buffer_atr*state.reclaim_atr
            if failed and sign*(close-opened)<0:
                if confirmation:
                    state.sweep_seen=True
                    state.sweep_timestamp=timestamp
                    state.sweep_extreme=float(bar.low) if sign>0 else float(bar.high)
                    return None
                state.signal_quote=close if getattr(self.config,"reclaim_entry_mode","retest")=="near" else state.reclaim_close
                state.signal_target=state.reclaim_target
                state.signal_stop=state.reclaim_stop
                if extension:
                    # A genuine break of the reclaim wick seeks continuation,
                    # not a fictitious recovery to an already-crossed EMA.
                    state.signal_target=close-sign*self.config.reclaim_target_atr*state.reclaim_atr
                    state.signal_stop=(float(bar.high) if sign>0 else float(bar.low))+sign*self.config.reclaim_stop_buffer_atr*state.reclaim_atr
                    if getattr(self.config,"reclaim_sweep_fade",False):
                        state.signal_target=close+sign*self.config.reclaim_target_atr*state.reclaim_atr
                        state.signal_stop=(float(bar.low) if sign>0 else float(bar.high))-sign*self.config.reclaim_stop_buffer_atr*state.reclaim_atr
                state.reclaim_side=None
                if extension and getattr(self.config,"reclaim_sweep_fade",False):
                    return OrderSide.BUY if sign>0 else OrderSide.SELL
                return OrderSide.SELL if sign>0 else OrderSide.BUY
            return None
        direction=pullback_side(state,self.config)
        if direction is None or state.prior_atr<=0:return None
        sign=1 if direction==OrderSide.BUY else -1
        state.reclaim_side=direction
        state.reclaim_started=timestamp
        state.reclaim_deadline=timestamp+self.config.reclaim_setup_ttl_bars*int(state.signal_type.spec.timedelta.total_seconds()*1_000_000_000)
        state.reclaim_close=close
        state.sweep_seen=False
        state.sweep_extreme=state.sweep_timestamp=0
        state.reclaim_boundary=float(bar.low) if sign>0 else float(bar.high)
        state.reclaim_target=state.prior_fast
        state.reclaim_atr=state.prior_atr
        state.reclaim_stop=(float(bar.high) if sign>0 else float(bar.low))+sign*self.config.reclaim_stop_buffer_atr*state.prior_atr
        return None

    def _peer_confirms(self, state, direction):
        """Only synchronized completed peer bars may confirm sector pressure."""
        threshold = self.config.min_peer_pressure
        for peer in self.assets.values():
            if peer is state:
                continue
            if not peer.ready or peer.bar is None:
                return False
            close = float(peer.bar.close)
            if direction == OrderSide.BUY:
                if not (peer.prior_fast > peer.prior_slow and close > peer.prior_fast and peer.pressure >= threshold):
                    return False
            elif not (peer.prior_fast < peer.prior_slow and close < peer.prior_fast and peer.pressure <= -threshold):
                return False
        return True

    def _leader_confirms(self, state, direction):
        """Relative leadership is computed from prices, never asset/date labels."""
        peers = [peer for peer in self.assets.values() if peer is not state]
        stamp=state.prior_relative_ts
        if not peers or stamp<=0 or stamp>=state.bar.ts_event:return False
        if any(peer.bar.ts_event!=state.bar.ts_event or peer.prior_relative_ts!=stamp for peer in peers):return False
        values=[state.prior_relative_momentum]+[peer.prior_relative_momentum for peer in peers]
        if not all(isfinite(v) for v in values):return False
        if direction == OrderSide.BUY:
            return values[0]>0 and all(values[0]>v for v in values[1:])
        return values[0]<0 and all(values[0]<v for v in values[1:])

    def _quantity(self, state, price):
        try:
            # Read account equity ONCE, not once per asset and then summed.
            # No one-asset fallback price may be used to mark another instrument.
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, self.config.instrument_ids)
            c, instrument = self.config, state.instrument
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw:instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(instrument.multiplier), min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None, min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None)
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(state.instrument_id), error=error)
            return None
        emit_order_sizing_approved(strategy_slug=STRATEGY_SLUG, instrument_id=str(state.instrument_id), context={"target_notional":decision.target_notional,"current_equity":snapshot.current_equity,"current_gross_exposure":snapshot.current_gross_exposure,"reserved_open_order_exposure":snapshot.reserved_open_order_exposure,"maximum_notional":decision.maximum_notional,"quantity":float(quantity),"actual_notional":minimums.actual_notional})
        return quantity

    def _open(self, state, side, close):
        if getattr(self,"_faulted",False) or getattr(self,"_stopping",False) or self._position(state) is not None or self._orders(state):
            return
        if any(getattr(s,"exit_pending",False) or getattr(s,"soft_pending",False) for s in getattr(self,"assets",{}).values()):return
        if getattr(self.config,"select_directional_leader",False) and not self._leader_confirms(state,side):return
        fade=getattr(self.config,"trade_failed_reclaim",False) or getattr(self.config,"signal_mode",None) in {"ar1_recovery","quality_failure","absorption_release","shock_recovery","shock_transition"}
        quality=getattr(self.config,"signal_mode",None)=="quality_pullback"
        if quality and state.signal_atr<=0:return
        rounded=passive_quote(state.instrument,close,side,self.config.entry_offset_bps,state.signal_quote if fade or quality else None)
        if rounded is None:
            return
        price=float(rounded)
        if quality:
            sign=1 if side==OrderSide.BUY else -1
            quote_target=price+sign*self.config.quality_target_atr*state.signal_atr
            if sign*(close-quote_target)>=0:return
        if getattr(self.config,"use_atr_trailing",False) and state.prior_atr<=0:
            return
        if fade:
            sign=1 if side==OrderSide.BUY else -1
            risk=sign*(price-state.signal_stop)
            reward=sign*(state.signal_target-price)
            fee=price*self.config.estimated_exit_fee_bps/10000
            if getattr(self.config,"signal_mode",None)=="absorption_release" and reward<fee*getattr(self.config,"absorption_min_target_fee_multiple",0):
                return
            if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"} and reward<fee*self.config.shock_min_target_fee_multiple:
                counts=state.shock_counts
                counts["fee_rejected"]=counts.get("fee_rejected",0)+1
                return
            eligibility_risk=risk
            if getattr(self.config,"signal_mode",None)=="ar1_recovery":
                if getattr(self.config,"ar_target_extension_sigma",0)>0:
                    reward=sign*(state.ar_mu-price)
                reserve=max(0,getattr(self.config,"ar_admission_extreme_buffer_sigma",0)-self.config.ar_stop_buffer_sigma)*state.ar_sigma
                eligibility_risk+=reserve
            if risk<=0 or reward-fee<self.config.reclaim_minimum_reward_risk*(eligibility_risk+fee):
                if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"}:
                    counts=state.shock_counts
                    counts["payoff_rejected"]=counts.get("payoff_rejected",0)+1
                if getattr(self.config,"signal_mode",None)=="quality_failure":
                    counts=state.quality_failure_counts
                    counts["payoff_rejected"]=counts.get("payoff_rejected",0)+1
                return
        if getattr(self.config,"minimum_stop_atr",0)>0 and price*self.config.stop_loss_pct/100 < self.config.minimum_stop_atr*state.prior_atr:
            state.noise_rejections+=1
            return
        quantity = self._quantity(state, price)
        if quantity is None:
            if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"}:
                counts=state.shock_counts
                counts["managed_rejected"]=counts.get("managed_rejected",0)+1
            return
        tags=[f"frozen_target={state.signal_target:.10f}",f"frozen_stop={state.signal_stop:.10f}",f"signal_quote={state.signal_quote:.10f}"] if fade else None
        if quality:tags=[f"quality_atr={state.signal_atr:.10f}",f"channel_level={state.quality_level:.10f}",f"signal_close={close:.10f}"]
        if getattr(self.config,"public_trend_family",""):
            tags.extend((f"trend_family={self.config.public_trend_family}",f"trend_turn_ts={state.family_started}",f"frozen_turn_level={state.family_level:.10f}",f"turn_er={state.family_arm_er:.10f}",f"turn_chop={state.family_arm_chop:.10f}"))
        if getattr(self.config,"select_directional_leader",False):
            peers=[peer.prior_relative_momentum for peer in self.assets.values() if peer is not state]
            if tags is None:tags=[]
            tags.extend((f"relative_asof={state.prior_relative_ts}",f"prior_relative_return={state.prior_relative_momentum:.10f}",f"peer_relative_min={min(peers):.10f}",f"peer_relative_max={max(peers):.10f}"))
        if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"}:
            tags.extend((f"variance_ratio={state.shock_ratio:.10f}",f"return_scale={state.shock_scale:.10f}",f"pre_shock_close={state.shock_preclose:.10f}",f"model_asof={state.shock_asof}",f"armed_ts={state.shock_started}",f"prior_atr={state.shock_atr:.10f}"))
            tags.extend((f"initial_invalidation={state.shock_invalidation:.10f}",f"first_giveback_ts={state.shock_first_recovery_ts}",f"retest_ts={state.shock_retest_ts}"))
            tags.extend((f"pullback_ts={state.shock_pullback_ts}",f"pullback_price={state.shock_pullback_price:.10f}",f"pullback_extreme={state.shock_pullback_extreme:.10f}"))
        if getattr(self.config,"signal_mode",None)=="absorption_release":
            tags.extend((f"absorption_pressure={state.absorption_pressure:.10f}",f"frozen_atr={state.absorption_atr:.10f}",f"absorbed_asof={state.absorption_asof}",f"armed_ts={state.absorption_started}",f"prior_fast={state.absorption_prior_fast:.10f}",f"prior_slow={state.absorption_prior_slow:.10f}"))
            tags.extend((f"price_reset_episode={int(state.absorption_reset_episode)}",f"reset_base={state.absorption_reset_base:.10f}",f"reset_atr={state.absorption_reset_atr:.10f}",f"reset_prior_close={state.absorption_reset_prior_close:.10f}",f"armed_price={state.absorption_price:.10f}"))
        if getattr(self.config,"signal_mode",None)=="quality_failure":
            tags.extend((f"breakout_direction={state.quality_episode}",f"frozen_level={state.quality_level:.10f}",f"frozen_atr={state.quality_atr:.10f}",f"armed_ts={state.quality_started}",f"acceptance_closes={state.quality_inside_count}"))
        if getattr(self.config,"signal_mode",None)=="ar1_recovery":
            tags.append(f"ar_context_return={state.ar_context_return:.10f}")
            tags+=(f"ar_phi={state.ar_phi:.10f}",f"ar_intercept={state.ar_intercept:.10f}",f"ar_mu={state.ar_mu:.10f}",f"ar_sigma={state.ar_sigma:.10f}",f"ar_half_life={state.ar_half_life:.10f}",f"ar_confidence={state.ar_confidence:.10f}",f"ar_model_asof={state.ar_model_ts}",f"ar_admission_buffer_sigma={self.config.ar_admission_extreme_buffer_sigma:.10f}")
        order=self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=quantity,price=rounded,post_only=True,reduce_only=False,tags=tags)
        state.active_opening_id=str(order.client_order_id)
        state.entry_side=side
        state.entry_target=state.signal_target if fade else 0.0
        state.entry_stop=state.signal_stop if fade else 0.0
        if quality:
            sign=1 if side==OrderSide.BUY else -1
            state.entry_atr=state.signal_atr
            state.opening_deadline=state.quality_started+self.config.quality_total_episode_minutes*60_000_000_000
            state.entry_level=state.quality_level
            state.level_invalid_closes=0
            state.trailing_extreme=price
            state.entry_stop=price-sign*self.config.quality_initial_stop_atr*state.entry_atr
            state.entry_target=price+sign*self.config.quality_target_atr*state.entry_atr
        if getattr(self.config,"use_atr_trailing",False):
            state.entry_atr=state.prior_atr
            state.trailing_extreme=price
            state.entry_stop=price+(-1 if side==OrderSide.BUY else 1)*self.config.trailing_stop_atr*state.entry_atr
        self.submit_order(order)

    def _maker_exit_unresolved(self,state,reason):
        self._faulted=True
        if not getattr(state,"exit_unresolved",False):
            state.exit_unresolved=True
            self.log.warning(f"MAKER_ONLY_EXIT_UNRESOLVED {state.instrument_id} {reason}; Runtime supervision required; no market fallback")

    def _hard_exit(self, state):
        """Latch exit intent; only actual-owned-quantity POST_ONLY reductions.

        A stop trigger does not guarantee a fill or stop price. Existing event
        callbacks drive ACK/partial handling; no timers or synthetic end close.
        """
        first_request=not state.exit_pending
        state.exit_pending = True
        state.soft_pending = False
        if getattr(state,"exit_dispatching",False):
            return
        if first_request:
            state.exit_maker_id=None
            state.exit_maker_attempts=state.exit_cancel_attempts=0
            state.exit_quote_ts=state.exit_next_quote_ts=0
            state.exit_quote_mark=0.0
            state.exit_cancel_wait=state.exit_unresolved=False
        state.exit_dispatching=True
        try:
            now=self.clock.timestamp_ns()
            ttl=self.config.maker_exit_ttl_minutes*60_000_000_000
            orders=self._orders(state)
            position=self._position(state)
            ours=bool(orders) and state.exit_maker_id is not None and all(str(getattr(o,"client_order_id",None))==state.exit_maker_id for o in orders)
            if orders:
                cancel=not ours or position is None
                if ours and position is not None and now-state.exit_quote_ts>=ttl:
                    tick=float(state.instrument.price_increment)
                    changed=abs(state.mark-state.exit_quote_mark)>=tick*(1-1e-8)
                    if changed and state.exit_maker_attempts>=self.config.maker_exit_max_attempts:
                        self._maker_exit_unresolved(state,"maker quote budget exhausted while still owned")
                        return  # leave the last reduce-only quote working
                    cancel=changed
                if cancel and (not state.exit_cancel_wait or state.cancel_retry):
                    if state.exit_cancel_attempts>=self.config.maker_exit_max_attempts+1:
                        self._maker_exit_unresolved(state,"cancel ACK budget exhausted")
                        return
                    state.exit_cancel_wait=True
                    state.exit_cancel_attempts+=1
                    state.cancel_retry=False
                    self.cancel_all_orders(state.instrument_id)
                if self._orders(state):return
            state.exit_cancel_wait=False
            position=self._position(state)  # ACKs/late partials can change owned qty
            if position is None:
                state.active_opening_id=None
                state.exit_maker_id=None
                state.exit_pending=False
                state.exit_unresolved=False
                return
            if now<state.exit_next_quote_ts:return
            if state.exit_maker_attempts>=self.config.maker_exit_max_attempts:
                self._maker_exit_unresolved(state,"maker quote attempts exhausted")
                return
            if state.instrument is None or not isfinite(state.mark) or state.mark<=0:
                self._maker_exit_unresolved(state,"no valid causal quote reference")
                return
            side=OrderSide.SELL if position.entry==OrderSide.BUY else OrderSide.BUY
            # A protective reduction uses the closest proven passive tick,
            # not the deliberately wider opening spread. Still post-only.
            rounded=passive_quote(state.instrument,state.mark,side,0)
            if rounded is None:
                self._maker_exit_unresolved(state,"no passive instrument-tick-separated price")
                return
            order=self.order_factory.limit(instrument_id=state.instrument_id,order_side=side,quantity=position.quantity,price=rounded,post_only=True,reduce_only=True)
            state.exit_maker_id=str(order.client_order_id)
            state.exit_maker_attempts+=1
            state.exit_quote_ts=now
            state.exit_quote_mark=state.mark
            self.submit_order(order)
        finally:
            state.exit_dispatching=False

    def _passive_exit(self, state, position, close, timestamp, *, floor=0.0):
        self._hard_exit(state)

    def _continue_passive_exit(self,state):
        self._hard_exit(state)

    def _target(self, state, position, entry):
        if self._orders(state):
            return
        long = position.entry == OrderSide.BUY
        distance = self.config.take_profit_pct/100
        price = state.entry_target if getattr(self.config,"trade_failed_reclaim",False) or getattr(self.config,"signal_mode",None) in {"quality_pullback","ar1_recovery","quality_failure","absorption_release","shock_recovery","shock_transition"} else entry*(1+distance if long else 1-distance)
        rounded=state.instrument.make_price(price)
        mark=state.mark
        tick=float(state.instrument.price_increment)
        if (float(rounded)-mark if long else mark-float(rounded))<tick*(1-1e-8):
            return
        self.submit_order(self.order_factory.limit(instrument_id=state.instrument_id,order_side=OrderSide.SELL if long else OrderSide.BUY,quantity=position.quantity,price=rounded,post_only=True,reduce_only=True))

    def _manage_asset(self, state, bar):
        position = self._position(state)
        if state.exit_pending:
            self._hard_exit(state)
            return
        close = float(bar.close)
        if position is None:
            if state.soft_pending:
                self.cancel_all_orders(state.instrument_id)
                state.soft_pending = False
            if getattr(self.config,"signal_mode",None) in {"shock_recovery","shock_transition"} and state.active_opening_id is not None and self._orders(state):
                observed_low=float(getattr(bar,"low",close))
                observed_high=float(getattr(bar,"high",close))
                stopped=state.entry_stop<=0 or (observed_low<=state.entry_stop if state.entry_side==OrderSide.BUY else observed_high>=state.entry_stop)
                recovered=state.entry_target>0 and (observed_high>=state.entry_target if state.entry_side==OrderSide.BUY else observed_low<=state.entry_target)
                if stopped or recovered:
                    self._hard_exit(state)
                    return
            opening_orders=[o for o in self.cache.orders_open(instrument_id=state.instrument_id,strategy_id=self.id) if not o.is_reduce_only]
            quality=getattr(self.config,"signal_mode",None)=="quality_pullback"
            invalid=False
            if quality and opening_orders and getattr(self.config,"quality_level_exit",False):
                sign=1 if state.entry_side==OrderSide.BUY else -1
                adverse=sign*(close-state.entry_level)<-self.config.quality_level_buffer_atr*state.entry_atr
                state.level_invalid_closes=state.level_invalid_closes+1 if adverse else 0
                invalid=state.entry_level<=0 or state.level_invalid_closes>=self.config.quality_level_exit_bars
            for order in opening_orders:
                bracket=getattr(self.config,"trade_failed_reclaim",False) or getattr(self.config,"signal_mode",None) in {"quality_pullback","ar1_recovery","quality_failure","absorption_release","shock_recovery","shock_transition"}
                target_passed=bracket and state.entry_target>0 and (close>=state.entry_target if state.entry_side==OrderSide.BUY else close<=state.entry_target)
                expired=bar.ts_event-order.ts_init>=self.config.entry_ttl_minutes*60_000_000_000
                episode_expired=quality and state.opening_deadline>0 and bar.ts_event>=state.opening_deadline
                if target_passed or expired or episode_expired or invalid:
                    if quality or getattr(self.config,"signal_mode",None) in {"ar1_recovery","quality_failure","absorption_release","shock_recovery","shock_transition"}:
                        # Cancel/ACK is latched even while flat: any partial or
                        # late fill must reduce immediately, not wait a signal bar.
                        self._hard_exit(state)
                        return
                    self.cancel_order(order)
            return
        # A partial opening fill is protected even with an unfilled remainder.
        for order in self.cache.orders_open(instrument_id=state.instrument_id, strategy_id=self.id):
            if not order.is_reduce_only:
                self.cancel_order(order)
        entry = float(position.avg_px_open)
        long = position.entry == OrderSide.BUY
        stop = self.config.stop_loss_pct/100
        target = self.config.take_profit_pct/100
        stop_hit = entry <= 0 or (close <= entry*(1-stop) if long else close >= entry*(1+stop))
        target_hit = close >= entry*(1+target) if long else close <= entry*(1-target)
        if getattr(self.config,"trade_failed_reclaim",False) or getattr(self.config,"signal_mode",None) in {"ar1_recovery","quality_failure","absorption_release","shock_recovery","shock_transition"}:
            if getattr(self.config,"signal_mode",None)=="ar1_recovery":
                state.entry_stop=recovery_profit_stop(long,entry,state.entry_target,state.entry_stop,close,self.config.ar_profit_lock_progress,self.config.estimated_exit_fee_bps)
            stop_hit=entry<=0 or state.entry_stop<=0 or (close<=state.entry_stop if long else close>=state.entry_stop)
            target_hit=state.entry_target>0 and (close>=state.entry_target if long else close<=state.entry_target)
        if getattr(self.config,"signal_mode",None)=="quality_pullback":
            sign=1 if long else -1
            if getattr(self.config,"quality_level_exit",False):
                adverse=sign*(close-state.entry_level)<-self.config.quality_level_buffer_atr*state.entry_atr
                state.level_invalid_closes=state.level_invalid_closes+1 if adverse else 0
                if state.entry_level<=0 or state.level_invalid_closes>=self.config.quality_level_exit_bars:
                    state.cooldown=self.config.cooldown_signal_bars
                    self._hard_exit(state)
                    return
            state.trailing_extreme=max(state.trailing_extreme,close) if long else min(state.trailing_extreme,close)
            favorable=sign*(state.trailing_extreme-entry)
            distance=-self.config.quality_initial_stop_atr*state.entry_atr
            if favorable>=self.config.quality_trail_activation_atr*state.entry_atr:
                distance=max(distance,favorable-self.config.quality_trail_distance_atr*state.entry_atr)
            stop_price=entry+sign*distance
            state.entry_stop=max(state.entry_stop,stop_price) if long else min(state.entry_stop,stop_price)
            state.entry_target=entry+sign*self.config.quality_target_atr*state.entry_atr
            stop_hit=state.entry_atr<=0 or (close<=state.entry_stop if long else close>=state.entry_stop)
            target_hit=close>=state.entry_target if long else close<=state.entry_target
        trailing=getattr(self.config,"use_atr_trailing",False)
        if trailing:
            # The entry ATR is frozen; volatility expansion cannot widen risk.
            state.trailing_extreme,state.entry_stop=ratchet_stop(long,state.entry_stop,state.trailing_extreme,close,self.config.trailing_stop_atr*state.entry_atr)
            stop_hit=state.entry_atr<=0 or (close<=state.entry_stop if long else close>=state.entry_stop)
            target_hit=False
        profit_lock=state.soft_pending and getattr(state,"soft_floor",0)>0
        if profit_lock:
            if (close<=state.soft_floor if long else close>=state.soft_floor) or bar.ts_event>=state.soft_deadline:
                self._hard_exit(state)
            else:self._continue_passive_exit(state)
            return
        if stop_hit and getattr(self.config,"signal_mode",None)=="quality_pullback" and getattr(self.config,"quality_passive_profit_exit",False) and not state.soft_pending:
            sign=1 if long else -1
            locked=sign*(state.entry_stop-entry)
            exit_fee=max(entry,close)*self.config.estimated_exit_fee_bps/10000
            floor_profit=max(exit_fee,locked-.25*state.entry_atr)
            if locked>=0 and sign*(close-entry)>floor_profit:
                self._passive_exit(state,position,close,bar.ts_event,floor=entry+sign*floor_profit)
                return
        if stop_hit or (state.soft_pending and bar.ts_event >= state.soft_deadline):
            state.cooldown = self.config.cooldown_signal_bars
            self._hard_exit(state)
        elif state.soft_pending:
            self._continue_passive_exit(state)
            return
        elif target_hit:
            state.cooldown = self.config.cooldown_signal_bars
            self._hard_exit(state)
        elif bar.ts_event-int(position.ts_opened) >= self.config.max_hold_minutes*60_000_000_000:
            state.cooldown = self.config.cooldown_signal_bars
            if self.config.passive_time_exit:
                self._passive_exit(state, position, close, bar.ts_event)
            else:
                self._hard_exit(state)
        elif not trailing:
            self._target(state, position, entry)

    def on_position_closed(self, event):
        state = self.assets.get(event.instrument_id)
        if state is not None:
            state.cooldown = self.config.cooldown_signal_bars
            state.soft_pending = False
            self._hard_exit(state)

    def _event_state(self,event):
        state=self.assets.get(event.instrument_id)
        if state is None:
            self._faulted=True
            for item in self.assets.values():
                self._hard_exit(item)
        return state

    def on_order_filled(self,event):
        state=self._event_state(event)
        if state is None:return
        observed=float(getattr(event,"last_px",0))
        if isfinite(observed) and observed>0:state.mark=observed
        order=self.cache.order(event.client_order_id)
        if order is None or (not order.is_reduce_only and str(event.client_order_id)!=state.active_opening_id):
            self._faulted=True
        if str(event.client_order_id)==getattr(state,"exit_maker_id",None) and not self._orders(state):
            state.exit_maker_id=None
            state.exit_next_quote_ts=0
        if state.exit_pending or self._faulted or self._stopping:self._hard_exit(state)
        elif state.soft_pending:self._continue_passive_exit(state)

    def on_order_canceled(self,event):
        state=self._event_state(event)
        if state is not None and str(getattr(event,"client_order_id",None))==getattr(state,"exit_maker_id",None):
            state.exit_maker_id=None
        if state is not None and (state.exit_pending or self._faulted or self._stopping):self._hard_exit(state)
        elif state is not None and state.soft_pending:self._continue_passive_exit(state)

    def on_order_rejected(self,event):
        state=self._event_state(event)
        if state is not None and str(getattr(event,"client_order_id",None))==getattr(state,"exit_maker_id",None):
            state.exit_maker_id=None
            state.exit_next_quote_ts=self.clock.timestamp_ns()+self.config.maker_exit_ttl_minutes*60_000_000_000
        elif state is not None and str(getattr(event,"client_order_id",None))==state.active_opening_id and self._position(state) is None and not self._orders(state):
            state.active_opening_id=None
        if state is not None and (state.exit_pending or self._faulted or self._stopping or self._position(state) is not None):self._hard_exit(state)

    def on_order_denied(self,event):
        self._faulted=True
        self.on_order_rejected(event)

    def on_order_expired(self,event):self.on_order_denied(event)

    def on_order_cancel_rejected(self,event):
        self._faulted=True
        state=self._event_state(event)
        if state is not None:state.cancel_retry=True

    def on_stop(self):
        self._faulted=self._stopping=True
        for state in self.assets.values():
            self.log.info(f"FRESH_WICK_DIAGNOSTICS {state.instrument_id} noise_rejections={state.noise_rejections}")
            self.log.info(f"QUALITY_FAILURE_DIAGNOSTICS {state.instrument_id} {getattr(state,'quality_failure_counts',{})}")
            self.log.info(f"SHOCK_RECOVERY_DIAGNOSTICS {state.instrument_id} {getattr(state,'shock_counts',{})}")
            self._hard_exit(state)
            remaining=self._position(state)
            if remaining is not None:
                self.log.warning(f"MAKER_ONLY_STOP_PENDING {state.instrument_id} owned_qty={remaining.quantity}; reduce may remain unfilled; callbacks after dispose not guaranteed")
            self.unsubscribe_bars(state.source_type)
            if state.subscription_type != state.source_type:
                self.unsubscribe_bars(state.subscription_type)
            if state.context_subscription is not None:
                self.unsubscribe_bars(state.context_subscription)

    def on_reset(self):
        self.last_decision_ts = 0
        self._faulted=self._stopping=False
        for state in self.assets.values():
            state.fast.reset()
            state.slow.reset()
            state.last_signal_ts = state.last_source_ts = 0
            state.bar = state.previous_bar = None
            state.prior_fast = state.prior_slow = 0.0
            state.ready = state.exit_pending = state.soft_pending = False
            state.soft_deadline = state.cooldown = 0
            state.volumes.clear()
            state.pressure = 0.0
            state.closes.clear()
            state.prior_relative_momentum=0.0
            state.prior_relative_ts=0
            state.family_direction=state.family_flip=state.family_started=state.family_age=0
            state.family_side=None
            state.family_upper=state.family_lower=state.family_atr=state.family_kama=state.family_er=state.family_previous_er=state.family_momentum=state.family_transition=0.0
            state.family_level=state.family_entry_atr=state.family_turn_close=state.family_arm_er=state.family_arm_chop=0.0
            state.family_chop=100.0
            state.mark=0.0
            state.cancel_retry=state.exit_dispatching=False
            state.exit_maker_id=None
            state.exit_maker_attempts=state.exit_cancel_attempts=state.exit_quote_ts=state.exit_next_quote_ts=0
            state.exit_quote_mark=0.0
            state.exit_cancel_wait=state.exit_unresolved=False
            state.active_opening_id=None
            state.opening_deadline=0
            state.ranges.clear()
            state.prior_atr=0.0
            state.noise_rejections=0
            state.signed_volumes.clear()
            state.prior_volume_balance=0.0
            state.context_direction=state.context_ts=0
            state.context_ranges.clear()
            state.context_close=state.context_atr=0.0
            state.soft_floor=0.0
            state.reclaim_side=state.entry_side=None
            state.reclaim_started=state.reclaim_deadline=0
            state.reclaim_close=state.reclaim_target=state.reclaim_stop=state.reclaim_atr=0.0
            state.reclaim_boundary=0.0
            state.sweep_seen=False
            state.sweep_extreme=state.sweep_timestamp=0
            state.signal_quote=state.signal_target=state.signal_stop=state.entry_target=state.entry_stop=0.0
            state.entry_atr=state.trailing_extreme=0.0
            state.quality_history.clear()
            state.quality_side=None
            state.quality_level=state.quality_midpoint=state.quality_peak=state.quality_atr=state.signal_atr=0.0
            state.quality_inside_count=0
            state.quality_failure_counts.clear()
            state.absorption_side=None
            state.absorption_episode=state.absorption_started=state.absorption_asof=0
            state.absorption_price=state.absorption_atr=state.absorption_pressure=0.0
            state.absorption_prior_fast=state.absorption_prior_slow=0.0
            state.absorption_reset_episode=False
            state.absorption_reset_base=state.absorption_reset_atr=state.absorption_reset_prior_close=0.0
            state.shock_side=None
            state.shock_started=state.shock_age=state.shock_asof=0
            state.shock_target=state.shock_price=state.shock_extreme=state.shock_atr=state.shock_size=state.shock_ratio=state.shock_scale=0.0
            state.shock_counts.clear()
            state.shock_invalidation=0.0
            state.shock_first_recovery_ts=state.shock_retest_ts=0
            state.shock_preclose=state.shock_pullback_price=state.shock_pullback_extreme=0.0
            state.shock_pullback_ts=0
            state.quality_age=state.quality_episode=state.quality_started=0
            state.entry_level=0.0
            state.level_invalid_closes=0
            state.ar_side=None
            state.ar_mu=state.ar_sigma=state.ar_phi=state.ar_confidence=state.ar_arm_close=state.ar_extreme=0.0
            state.ar_started=state.ar_model_ts=0
            state.ar_intercept=state.ar_half_life=0.0
