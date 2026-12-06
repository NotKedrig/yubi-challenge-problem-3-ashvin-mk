# Consensus design and its tells (Phase 1 red team)

Status: written without the tournament spec. All edge numbers are **priors in ticks**,
to be calibrated in the Phase 3 simulator and replaced by measurements. Where an
observable depends on an UNCONFIRMED assumption, the assumption number from
`ASSUMPTIONS.md` is given as `[A#]`.

## 1. The market maker I would build by default

Notation: `q` = signed inventory (lots), `Q` = hard limit, `u = q/Q` in [-1, 1],
`mid`, `spread`, top-of-book sizes `Qb`, `Qa`, tick = 1.

**Fair value.** Microprice `m = (ask*Qb + bid*Qa) / (Qb + Qa)`, then smoothed:
`fv = fv + 0.5*(m - fv)` (EWMA, ~2 events half-life). Depth imbalance over top 3 levels,
`I = (sum Qb - sum Qa) / (sum Qb + sum Qa)`, shifts it: `fv += 0.3 * I * spread`.

**Volatility.** EWMA of squared mid changes per second, lambda 0.94, `sigma_hat`.

**Reservation price (Avellaneda-Stoikov, linearized).**
`r = fv - gamma * sigma_hat^2 * (T - t) * q`, in practice `r = fv - k * u` with
`k ~ 2 ticks` at `|u| = 1`.

**Half-spread.** `h = max(h_min, c * sigma_hat * sqrt(dt_refresh)) + fee_taker_equiv`,
with `h_min = 1 tick`, `c ~ 1.5`.

**Toxicity (VPIN).** Volume buckets of size `V`, 50-bucket window,
`VPIN = mean(|V_buy - V_sell| / V)`. Rules: `VPIN > 0.6` widens `h *= 1 + 2*(VPIN-0.6)`;
`VPIN > 0.85` pulls all quotes for ~1 s.

**Quotes.** `bid = floor(r - h)`, `ask = ceil(r + h)`. Penny-jump: if the best bid is
below our bid, post at `best_bid + 1` provided `price <= bid`. Same on the ask.
Base size `s0`, symmetric, scaled `s = s0 * (1 - |u|)` on the side that increases inventory.

**Refresh.** Fixed cadence (say every 100 ms) plus an immediate refresh when `fv`
moves 1 tick. Refresh = cancel all, place all (loses queue priority every time).

**Risk.**
- Soft limit `|u| > 0.7`: stop quoting the side that adds inventory.
- Hard `|u| > 0.9`: send IOC orders at the touch to reduce back to 0.7, in chunks of `s0`.
- Final 5% of session: linearly tighten the target inventory to 0.
- Kill-quote if book crossed, stale data over 500 ms, or rate limit nearly exhausted.

## 2. Tells

| # | Tell | What it reveals | How it is observed from public data |
|---|------|-----------------|--------------------------------------|
| T1 | Quote skew `r - fv = -k*u` | Their inventory `u`, and so their pain direction | Distance of their best quotes from a model-free fair value (our own microprice or trade EMA). Needs identifiable quoters [A18]; with anonymous L2 only an aggregate skew of the touch |
| T2 | Size scaling `s0*(1-|u|)` on the inventory-adding side | Same, plus how close they are to soft limit | Size asymmetry between bid and ask at one price, per quoter [A18] |
| T3 | EWMA volatility with lambda 0.94 | Their spread is a lagged function of past realized vol: wide for a while after a shock ends, too tight just as a shock starts | Spread vs our own faster realized-vol estimate; decay time constant of spread after a jump |
| T4 | VPIN thresholds | Their toxicity state: spread widens, then quotes vanish | Depth at touch collapses after a run of same-direction aggressors; reappears after a lag |
| T5 | VPIN is one-sided volume imbalance, not information | It cannot tell informed flow from a rival's forced flattening or from noise | After flagged runs, check whether price actually moved; if not, the flag was a false positive |
| T6 | Fixed refresh cadence | Quote lifetime is deterministic; between refreshes quotes are stale | Inter-arrival times of their cancels and adds (autocorrelation, peak at period P) [A5, A18] |
| T7 | Cancel-all then place-all | They have worst queue position at every refresh | Their orders always carry new IDs or timestamps right after the refresh instant |
| T8 | Penny-jump bounded by `h_min` and by `price <= bid` | A hard floor: they never quote inside `r - h_min` | Minimum observed distance of their quotes from our fair value across many samples; a sharp lower edge in that histogram |
| T9 | Hard-limit flatten with IOC chunks | Price-insensitive, same-direction, equal-size aggressors, repeating each few ticks | Run of aggressor trades, same side, same size, regular spacing, without regard for book depth [A18, public trade aggressor flag] |
| T10 | Terminal linear flatten | Predictable one-sided flow in the last stretch of the session | Time-of-session conditional flow imbalance [A17] |
| T11 | Quote pull on VPIN > 0.85 | Liquidity vacuum for a fixed window | Depth at touch falls to near zero; many rivals share thresholds so many vanish together |
| T12 | Microprice as fair value | Their fair value depends on displayed top-of-book size | Their quote shifts follow displayed size changes. **Not exploited**: moving them by placing size we do not intend to fill is spoofing |

## 3. Exploit hypotheses

Edge is per fill unless stated, in ticks, net of the fee assumption (fee unknown [A10]).
"False if" is the observable that kills it. Each hypothesis has a kill switch: stop
if its running mean realized edge over the last N fills is below a bound, with a
confidence test, and re-enable only after a cool-down.

**H1 - Stale-quote pick-off (from T6).**
- Trigger: our independent fair value (trade-based EMA plus our own microprice) has moved by more than `half_spread_of_their_touch + fee + 1` ticks since their last observed refresh, and we estimate we are within one cadence period of their next refresh.
- Action: IOC for at most `s_h1` lots against the stale touch.
- Prior edge: +0.5 to +2 ticks, rare (a handful per session).
- Failure mode: our fair value is the wrong one (we buy a quote that was already right); latency larger than the refresh period [A13].
- False if: realized edge at 5 events after the fill averages below 0, or the refresh-period autocorrelation peak is absent (rivals are not on a fixed cadence).

**H2 - Fade forced flattening (from T9, T10).**
- Trigger: at least 3 aggressor prints in the same direction, similar size, regular spacing, inside a window, with the touch depth ignored (print continues through a depleting book).
- Action: rest passive liquidity on the opposite side (we bid into forced selling) at 1 to 2 ticks behind the touch, size capped, then exit on reversion or timeout.
- Prior edge: +1 to +3 ticks (the impact that reverts).
- Failure mode: the flow was informed, so price keeps going and we are long into a trend; inventory cap hit.
- False if: price at +20 events after the burst is not above the burst's average price (for a sell burst), over a sample of bursts.

**H3 - Inventory-skew lean (from T1, T2).**
- Trigger: a quoter's estimated `u_hat` is beyond 0.6 in magnitude (skew and size asymmetry agree).
- Action: shade our quotes toward being the counterparty that eases them, in direction only; do not widen or narrow beyond baseline edge. Pre-position for H2.
- Prior edge: +0.3 to +1 tick.
- Failure mode: skew estimate is noise because fair value is mis-modeled; works only if quoters are identifiable [A18].
- False if: predicted `u_hat` has correlation below 0.3 with the quoter's later direction of aggression.

**H4 - Capture the toxicity overreaction (from T4, T5, T11).**
- Trigger: depth collapse at the touch after a same-side run, and our own discriminator says the run is uninformed (price displacement over the run is small compared to volume, `|dP|/V` below a calibrated bound).
- Action: quote inside the widened spread with small size on both sides while rivals are away.
- Prior edge: +1 to +4 ticks per fill, at higher variance.
- Failure mode: the run really was informed and we are the only one there.
- False if: realized post-fill edge during pulls is below the edge in normal states, with significance.

**H5 - Undercut the floor (from T8).**
- Trigger: the histogram of rival quote distances shows a stable floor at `d_floor` ticks from fair value for a given quoter group, and the spread is above `2 * d_floor_ours`.
- Action: post at `d_floor - 1` tick when our fair value says it is profitable after fee.
- Prior edge: +0.5 to +1 tick per fill, frequent, queue priority at the first level they cannot answer.
- Failure mode: the floor is not hard (they just did not need to go inside); we are then picked off with thinner edge.
- False if: after our undercut they match within a tick on more than half of cases (floor is not binding), or realized edge per fill is below fee.

**H6 - Volatility-estimator lag (from T3).**
- Trigger: our fast realized vol has fallen by more than 40% below the level implied by their current spread (spread has not decayed).
- Action: quote inside their stale-wide spread, symmetric, normal size.
- Prior edge: +0.5 to +2 ticks per fill, for the length of the decay.
- Failure mode: a second shock arrives right after the first (clustering), and we are the tight quote.
- False if: post-fill realized edge in decay windows is below baseline, or their spread decays as fast as our own vol estimate.

**H7 - Terminal concession (from T10).**
- Trigger: last 10% of session, one-sided flow rising.
- Action: lean toward the opposite side, small.
- Prior edge: +1 to +2 ticks. Depends entirely on [A16, A17].
- False if: no time-of-session flow imbalance appears in sim or sample data.

**H8 - Queue seniority (from T7).**
- Trigger: always on; rivals cancel-all every refresh, so their queue position is the worst.
- Action: lazy refresh. Keep our resting order unchanged unless fair value has moved by more than `theta` ticks or inventory crosses a band; randomize refresh timing so we leak nothing.
- Prior edge: +0.2 to +0.5 tick per fill, and a lower message count; also hardens us against H1 done to us.
- Failure mode: a stale quote of our own gets picked off; `theta` too loose.
- False if: fill rate does not rise relative to periodic cancel-replace in A/B sim, or our adverse selection per fill rises more than the gain.

**Rejected on compliance grounds:** moving their microprice with size we do not mean to fill (T12); flickering orders to provoke their penny-jump reaction. Neither goes in.

## 4. Ranking

Scores 1 to 5; product is the rank value. Edge = expected ticks per session scaled by
frequency; Detectability = how reliably it is seen in public data; Safety = worst-case
inventory and adverse-selection exposure (5 = bounded and IOC or passive small).

| H | Edge | Detect | Safety | Product |
|---|------|--------|--------|---------|
| H8 queue seniority | 2 | 5 | 5 | 50 |
| H2 fade forced flatten | 4 | 4 | 3 | 48 |
| H5 undercut floor | 3 | 4 | 4 | 48 |
| H6 vol-lag | 3 | 4 | 4 | 48 |
| H1 stale pick-off | 3 | 3 | 4 | 36 |
| H4 toxicity overreaction | 4 | 3 | 3 | 36 |
| H3 skew lean | 3 | 2 | 4 | 24 |
| H7 terminal | 3 | 2 | 2 | 12 |

**Selected for implementation (6):** H8, H2, H5, H6 (core, ties broken by safety then
detectability); H1 and H4 (gated, enabled only if Phase 3 shows they survive the
kill-switch test against a heterogeneous rival population). H3 stays as a feature that
feeds H2; H7 is deferred until [A16, A17] are known.

## 5. Caveats I want on record

1. **Circularity.** If I build the simulated rivals from this document, every hypothesis will "work" in sim because the sim contains exactly the tell. Mitigation: a population of rivals with randomized parameters (including some without the tell), plus a rival class not derived from this document (noise traders, momentum, a random-quoting agent), and report results as mean over the population, not best case.
2. **All spec-dependent.** H1, H3, H5, H7 need quoter identity or timing resolution [A13, A18]; if the feed is anonymous aggregated L2, they degrade to market-wide statistics.
3. **Rivals are not all this design.** The bandit controller's job is to find out which tell exists; a hypothesis with no evidence stays at zero weight.
4. **Fees.** With a taker fee and zero rebate, H1 and H2's taking legs may vanish. Edges above are gross of that.
