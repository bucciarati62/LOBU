"""
Patched dwoi.py — Full file (updated per request)

Key changes vs prior version:
- Alerts emitted for every trigger (WATCH / ALERT / HIGH). No automatic halting/suspension.
- Alerts include: reason, value (numeric), and a detailed `confirmations` map with measured values.
- Cooldown remains (10 min) per identical-trigger ESCALATE history, but different alerts can fire immediately.
- Decision engine returns advisory actions only (no suspend_new_entries).
- LIQUIDITY_OI_MIN is set automatically per index in the main loop (NIFTY=10000, BANKNIFTY=5000) if not provided.
- Confirmatory checks are present; some remain stubs (parity/ltp/iv) and should be implemented when data is available.
- Preserves original behavior: console output, CSVs, JSONL time-series files, and alert JSONL.

Drop this file in place of your current dwoi.py.
"""

from kiteconnect import KiteConnect
from dotenv import load_dotenv
import os, json, time
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from math import log, sqrt, exp
from scipy.stats import norm
from scipy.optimize import brentq

# load local config if present
try:
    from config import API_KEY
except Exception:
    API_KEY = os.getenv("KITE_API_KEY", "")

# output paths
OUTPUT_DIR = os.path.join(os.getcwd(), "dwoi_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DELTA_TIMESERIES_FILE = os.path.join(OUTPUT_DIR, "dwoi_delta_timeseries.jsonl")
ALERTS_FILE = os.path.join(OUTPUT_DIR, "dwoi_alerts.jsonl")

# project imports (these must exist in your repo)
try:
    from strike_utils import build_tokens
    from session import get_access_token
except Exception:
    # placeholders to avoid import error during static analysis
    build_tokens = None
    get_access_token = lambda: None

# -------------------
# Black-Scholes helpers
# -------------------
RISK_FREE = 0.07

def bs_price(S, K, r, sigma, t, opt_type):
    if t <= 0:
        return max(0.0, S - K) if opt_type == "CE" else max(0.0, K - S)
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    if opt_type == "CE":
        return S * norm.cdf(d1) - K * exp(-r * t) * norm.cdf(d2)
    else:
        return K * exp(-r * t) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bs_delta(S, K, r, sigma, t, opt_type):
    if t <= 0:
        return 1.0 if (opt_type == "CE" and S > K) else (-1.0 if (opt_type == "PE" and S < K) else 0.0)
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt(t))
    return float(norm.cdf(d1)) if opt_type == "CE" else float(norm.cdf(d1) - 1.0)

def implied_vol_from_price(market_price, S, K, r, t, opt_type, bracket=(1e-6, 5.0)):
    if market_price is None or market_price <= 0:
        return 1e-6
    f = lambda sigma: bs_price(S, K, r, sigma, t, opt_type) - market_price
    try:
        return brentq(f, bracket[0], bracket[1], maxiter=100, xtol=1e-6)
    except Exception:
        try:
            return brentq(f, 1e-6, 10.0, maxiter=100, xtol=1e-6)
        except Exception:
            return None

# -------------------
# Kite client
# -------------------
def kite_client():
    kite = KiteConnect(api_key=API_KEY)
    token = get_access_token()
    if token:
        kite.set_access_token(token)
    return kite

# -------------------
# Market fetch helpers
# -------------------
def batch_ltp_and_oi(kite, tokens):
    out = {}
    if not tokens:
        return out
    try:
        ltp_resp = kite.ltp(tokens)
    except Exception:
        ltp_resp = {}
        try:
            ltp_resp = kite.ltp([str(t) for t in tokens])
        except Exception:
            pass
    for key, val in ltp_resp.items():
        tok = None
        try:
            tok = int(key)
        except Exception:
            try:
                tok = int(val.get("instrument_token"))
            except Exception:
                tok = None
        if tok is None:
            continue
        out[tok] = {"last_price": float(val.get("last_price", 0.0) or 0.0),
                    "oi": int(val.get("oi", 0) or 0)}
    # fallback via quote for missing OI
    missing = [t for t in tokens if t not in out or out.get(t, {}).get("oi") is None]
    for t in missing:
        try:
            q = kite.quote(int(t))
            inner = list(q.values())[0]
            out.setdefault(t, {})["last_price"] = float(out.get(t, {}).get("last_price") or inner.get("last_price", 0.0) or 0.0)
            out.setdefault(t, {})["oi"] = int(inner.get("oi", 0) or 0)
        except Exception:
            out.setdefault(t, {})["last_price"] = out.get(t, {}).get("last_price", None)
            out.setdefault(t, {})["oi"] = out.get(t, {}).get("oi", 0)
    return out

# -------------------
# Core cycle computation
# -------------------
def compute_cycle(kite, tokens_df):
    tokens_df = tokens_df.copy()
    tokens_df["instrument_token"] = tokens_df["instrument_token"].astype(int)
    tokens = tokens_df["instrument_token"].tolist()

    market = batch_ltp_and_oi(kite, tokens)

    root_sym = tokens_df["tradingsymbol"].iloc[0]
    if "BANK" in root_sym.upper():
        underlying = "NSE:BANKNIFTY"
    else:
        underlying = "NSE:NIFTY 50"

    try:
        spot_resp = kite.ltp(underlying)
        spot = float(list(spot_resp.values())[0]["last_price"])
    except Exception:
        spot = float(tokens_df["strike"].astype(float).median())

    now = datetime.now(timezone.utc)
    rows = []
    for _, r in tokens_df.iterrows():
        tok = int(r["instrument_token"])
        K = float(r["strike"])
        opt_type = r["tradingsymbol"][-2:]
        expiry_dt = pd.to_datetime(r["expiry"]).to_pydatetime()
        t_seconds = max((expiry_dt.replace(tzinfo=timezone.utc) - now).total_seconds(), 0.0)
        t_years = t_seconds / (365.0 * 24 * 3600)

        m = market.get(tok, {"last_price": None, "oi": 0})
        ltp = m.get("last_price", None)
        oi = int(m.get("oi") or 0)

        if ltp is None or ltp == 0:
            iv = None
            delta = 0.0
        else:
            iv = implied_vol_from_price(ltp, spot, K, RISK_FREE, t_years, opt_type)
            if iv is None:
                iv = 0.30
            delta = bs_delta(spot, K, RISK_FREE, iv, t_years, opt_type)

        dwoi = abs(delta) * oi
        signed_delta = delta * oi

        rows.append({
            "instrument_token": tok,
            "tradingsymbol": r["tradingsymbol"],
            "opt_type": opt_type,
            "strike": K,
            "expiry": expiry_dt,
            "ltp": ltp,
            "oi": oi,
            "iv": iv if iv is not None else None,
            "delta": delta,
            "dwoi": dwoi,
            "signed_delta": signed_delta
        })

    df_res = pd.DataFrame(rows)

    # Aggregates
    ce = df_res[df_res["opt_type"] == "CE"]
    pe = df_res[df_res["opt_type"] == "PE"]

    ce_dwoi = float(ce["dwoi"].sum())
    pe_dwoi = float(pe["dwoi"].sum())
    net_dwoi = ce_dwoi - pe_dwoi

    ce_net_delta = float(ce["signed_delta"].sum())
    pe_net_delta = float(pe["signed_delta"].sum())
    net_delta = ce_net_delta + pe_net_delta

    # Per-strike profile
    # compute ce_dwoi and pe_dwoi per strike robustly
    strikes = sorted(df_res["strike"].unique())
    rows_sp = []
    for s in strikes:
        sub = df_res[df_res["strike"] == s]
        ce_sum = float(sub[sub["opt_type"] == "CE"]["dwoi"].sum())
        pe_sum = float(sub[sub["opt_type"] == "PE"]["dwoi"].sum())
        rows_sp.append({"strike": float(s), "ce_dwoi": ce_sum, "pe_dwoi": pe_sum})
    strike_group = pd.DataFrame(rows_sp)
    if strike_group.empty:
        strike_group = pd.DataFrame(columns=["strike", "ce_dwoi", "pe_dwoi"])
    strike_group["total_dwoi"] = strike_group["ce_dwoi"] + strike_group["pe_dwoi"]
    total_dwoi_all = strike_group["total_dwoi"].sum()
    if total_dwoi_all == 0:
        strike_group["pct_of_total"] = 0.0
    else:
        strike_group["pct_of_total"] = (strike_group["total_dwoi"] / total_dwoi_all) * 100.0

    # HHI (shares in [0,1])
    if total_dwoi_all == 0:
        hhi = 0.0
    else:
        shares = (strike_group["total_dwoi"] / total_dwoi_all).astype(float)
        hhi = float((shares ** 2).sum())

    strike_group_sorted = strike_group.sort_values("strike").reset_index(drop=True)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "spot": float(spot),
        "ce_dwoi": ce_dwoi,
        "pe_dwoi": pe_dwoi,
        "net_dwoi": net_dwoi,
        "ce_net_delta": ce_net_delta,
        "pe_net_delta": pe_net_delta,
        "net_delta": net_delta,
        "detail_df": df_res.sort_values(["strike","opt_type"]).reset_index(drop=True),
        "strike_profile_df": strike_group_sorted,
        "hhi": hhi
    }

# -------------------
# Detection Engine Config
# -------------------
TOP_STRIKE_SHARE_WATCH = 0.35
TOP_STRIKE_SHARE_ALERT = 0.50
HHI_WATCH = 0.10
HHI_ALERT = 0.15
HHI_ESCALATE = 0.20
DELTA_HHI_JUMP_15MIN = 0.08
TOP_STRIKE_JUMP_PCTPOINT = 0.10  # +10 percentage points
ATM_BAND_PCT_WATCH = 0.35
ATM_BAND_PCT_ALERT = 0.50
TOTAL_DWOI_SPIKE_MULT = 1.4
TOTAL_DWOI_SPIKE_SHORT_PCT = 0.25  # 25% in short window
# default fallback; will be set per-index in main loop if not overridden
LIQUIDITY_OI_MIN_DEFAULT_NIFTY = 10000
LIQUIDITY_OI_MIN_DEFAULT_BANKNIFTY = 5000
DEBOUNCE_CYCLES = 2
AGGRESSOR_IMBALANCE_EXTREME = 0.75
COOLDOWN_HIGH_MIN = 10  # minutes for same-alert type cooldown
POLL_INTERVAL = 30
REBUILD_STRIKES_EVERY = 1
STRIKE_SIDE = 7

# -------------------
# History / persistence
# -------------------
class History:
    def __init__(self):
        self.ring = []  # list of dicts per cycle (timestamp + metrics)
        self.max_minutes = 120
        self.alert_history = []  # list of alerts with timestamp
    def append_cycle(self, cycle_metrics):
        ts = pd.to_datetime(cycle_metrics.get("generated_at"))
        self.ring.append({**cycle_metrics, "ts": ts})
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=self.max_minutes)
        self.ring = [r for r in self.ring if r["ts"] >= cutoff]
    def last(self, minutes=15):
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        return [r for r in self.ring if r["ts"] >= cutoff]
    def get_metric(self, key, minutes=15):
        buf = self.last(minutes)
        return [r.get(key) for r in buf if key in r]

H = History()

# -------------------
# Alert writer (updated: always include confirmations / reason / value)
# -------------------
def write_alert(alert):
    alert_record = dict(alert)  # shallow copy
    alert_record["logged_at"] = datetime.now(timezone.utc).isoformat()
    alert_record.setdefault("confirmations", {})
    alert_record.setdefault("evidence", {})
    with open(ALERTS_FILE, "a", encoding="utf8") as fh:
        fh.write(json.dumps(alert_record, default=str, ensure_ascii=False) + "\n")
    H.alert_history.append({"ts": datetime.now(timezone.utc), "alert": alert_record})

# -------------------
# Confirmatory checks (return booleans and values; fill stubs as data available)
# -------------------
def confirm_net_delta_alignment(cycle, strike_profile_df):
    """Return True if net_delta direction aligns with top strike side or if large magnitude swing detected."""
    net_delta = cycle.get("net_delta", 0.0)
    if strike_profile_df is None or strike_profile_df.empty:
        return False
    try:
        top_row = strike_profile_df.loc[strike_profile_df["total_dwoi"].idxmax()]
    except Exception:
        return False
    ce_at_top = float(top_row.get("ce_dwoi", 0.0))
    pe_at_top = float(top_row.get("pe_dwoi", 0.0))
    side = "CE" if ce_at_top > pe_at_top else "PE"
    if side == "CE" and net_delta > 0:
        return True
    if side == "PE" and net_delta < 0:
        return True
    # large magnitude swing check (30 min)
    last30 = H.get_metric("net_delta", minutes=30)
    last30 = [x for x in last30 if x is not None]
    if len(last30) >= 2:
        prev = last30[0]
        try:
            total_exposure = sum(abs(x) for x in last30) + 1e-6
            if abs(net_delta - prev) >= 0.25 * total_exposure:
                return True
        except Exception:
            pass
    return False

def confirm_parity_gap_stub(cycle):
    """
    Stub: parity gap requires call_mid, put_mid, futures.
    Return (bool, value) ideally. Here returns False.
    """
    return False

def confirm_ltp_impact_stub(tick_trades=None):
    """
    Stub: implement tick-based aggressor imbalance or inferred proxies.
    For now returns False.
    """
    return False

def confirm_iv_skew_change(cycle):
    """
    Stub: implement real IV skew delta logic when IV per strike saved in history.
    Returns False currently.
    """
    return False

# -------------------
# Detector functions (top-4 + HHI jump)
# Each returns dict with keys: trigger, level, and numeric fields relevant to reason/value
# -------------------
def detect_single_strike_concentration(cycle, strike_profile_df, liquidity_threshold):
    if strike_profile_df is None or strike_profile_df.empty:
        return None
    top_row = strike_profile_df.loc[strike_profile_df["total_dwoi"].idxmax()]
    top_share_pct = float(top_row.get("pct_of_total", 0.0))  # percent
    top_share = top_share_pct / 100.0  # [0,1]

    # liquidity guard: use delta-weighted exposure (total_dwoi at top strike)
    if float(top_row.get("total_dwoi", 0.0)) < float(liquidity_threshold):
        return None

    level = None
    if top_share >= TOP_STRIKE_SHARE_ALERT:
        level = "HIGH"
    elif top_share >= TOP_STRIKE_SHARE_WATCH:
        level = "WATCH"
    else:
        return None

    return {
        "trigger": "SINGLE_STRIKE_CONCENTRATION",
        "level": level,
        "top_strike": int(top_row["strike"]),
        "top_share_pct": round(top_share_pct, 2)
    }

def detect_intraday_concentration_jump(cycle):
    sp = cycle.get("strike_profile_df")
    if sp is None or sp.empty:
        return None
    top_now = float(sp.loc[sp["total_dwoi"].idxmax()]["pct_of_total"])  # percent
    prior_list = H.last(minutes=30)
    if not prior_list:
        return None
    earliest = prior_list[0]
    try:
        prior_sp = earliest["strike_profile_df"]
        top_prev = float(prior_sp.loc[prior_sp["total_dwoi"].idxmax()]["pct_of_total"])
    except Exception:
        top_prev = top_now
    delta_pctpoints = top_now - top_prev

    hhi_now = float(cycle.get("hhi", 0.0))
    hhi_prev_list = [p.get("hhi", 0.0) for p in prior_list if "hhi" in p]
    hhi_prev = float(hhi_prev_list[0]) if hhi_prev_list else 0.0
    hhijump = hhi_now - hhi_prev

    level = None
    if delta_pctpoints >= TOP_STRIKE_JUMP_PCTPOINT or hhijump >= DELTA_HHI_JUMP_15MIN:
        if hhijump >= DELTA_HHI_JUMP_15MIN:
            level = "HIGH"
        else:
            level = "ALERT"
    else:
        return None

    return {
        "trigger": "INTRADAY_CONCENTRATION_JUMP",
        "level": level,
        "delta_top_pctpoints": round(delta_pctpoints, 2),
        "hhijump": round(hhijump, 4),
        "hhi_now": round(hhi_now, 4),
        "hhi_prev": round(hhi_prev, 4)
    }

def detect_atm_band_domination(cycle):
    sp = cycle.get("strike_profile_df")
    if sp is None or sp.empty:
        return None
    spot = cycle.get("spot", None)
    if spot is None:
        return None
    strikes = sp["strike"].astype(float)
    atm_strike = strikes.iloc[(strikes - spot).abs().argsort()[:1]].values[0]
    band = sp[sp["strike"].between(atm_strike-100, atm_strike+100)]
    atm_pct = float(band["total_dwoi"].sum() / max(sp["total_dwoi"].sum(), 1) * 100.0)

    level = None
    if atm_pct >= ATM_BAND_PCT_ALERT:
        level = "HIGH"
    elif atm_pct >= ATM_BAND_PCT_WATCH:
        level = "WATCH"
    else:
        return None

    return {
        "trigger": "ATM_BAND_DOMINATION",
        "level": level,
        "atm_band_pct": round(atm_pct, 2),
        "atm_strike": int(atm_strike)
    }

def detect_total_dwoi_surge(cycle):
    sp = cycle.get("strike_profile_df")
    if sp is None or sp.empty:
        return None
    total = float(sp["total_dwoi"].sum())
    hist = H.last(minutes=30)
    ma30_vals = [h["strike_profile_df"]["total_dwoi"].sum() for h in hist if "strike_profile_df" in h]
    ma30 = float(np.mean(ma30_vals)) if ma30_vals else total
    recent = H.last(minutes=5)
    prev_total = recent[0]["strike_profile_df"]["total_dwoi"].sum() if recent else total
    pct_change_5 = (total - prev_total) / max(prev_total, 1.0)

    level = None
    if total > TOTAL_DWOI_SPIKE_MULT * ma30:
        level = "WATCH"
    if pct_change_5 >= TOTAL_DWOI_SPIKE_SHORT_PCT:
        level = "ALERT" if level != "HIGH" else "HIGH"
    if total >= 3 * ma30:
        level = "HIGH"

    if level is None:
        return None

    return {
        "trigger": "TOTAL_DWOI_SURGE",
        "level": level,
        "total_dwoi": round(total, 2),
        "ma30": round(ma30, 2),
        "pct_change_5": round(pct_change_5, 4)
    }

# -------------------
# Decision engine - always emits alerts, advisory only (no halting)
# -------------------
def decision_engine(cycle, detectors, liquidity_threshold):
    active_alerts = [d for d in detectors if d is not None]
    if not active_alerts:
        return {"state": "NORMAL", "actions": [], "evidence": []}

    # confirmations with measured values where possible
    confirmations = {}
    sp = cycle.get("strike_profile_df")
    net_delta = cycle.get("net_delta", 0.0)
    net_align = confirm_net_delta_alignment(cycle, sp)
    confirmations["net_delta_alignment"] = {"passed": bool(net_align), "value": float(net_delta)}

    parity_pass = confirm_parity_gap_stub(cycle)
    confirmations["parity_gap"] = {"passed": bool(parity_pass), "value": None}

    ltp_pass = confirm_ltp_impact_stub(None)
    confirmations["ltp_impact"] = {"passed": bool(ltp_pass), "value": None}

    iv_pass = confirm_iv_skew_change(cycle)
    confirmations["iv_skew"] = {"passed": bool(iv_pass), "value": None}

    confirms_count = sum(1 for v in confirmations.values() if v["passed"])

    now = datetime.now(timezone.utc)
    def recently_escalated_same(trigger_name):
        cutoff = now - timedelta(minutes=COOLDOWN_HIGH_MIN)
        for e in H.alert_history[::-1]:
            if e["ts"] < cutoff:
                break
            a = e["alert"]
            if a.get("trigger") == trigger_name and a.get("final_state") == "ESCALATE":
                return True
        return False

    any_high = any(a["level"] == "HIGH" for a in active_alerts)
    any_alert = any(a["level"] in ("HIGH", "ALERT") for a in active_alerts)

    # Advisory final_state logic (no enforcement)
    final_state = "WATCH"
    actions = ["log"]  # advisory only

    if any_high and confirms_count >= 2:
        triggers = set(a["trigger"] for a in active_alerts)
        blocked_triggers = [t for t in triggers if recently_escalated_same(t)]
        if len(blocked_triggers) != len(triggers):
            final_state = "ESCALATE"
            actions = ["notify_ops", "human_review"]
        else:
            final_state = "ALERT"
            actions = ["notify_ops"]
    elif any_alert and confirms_count >= 1:
        final_state = "ALERT"
        actions = ["notify_ops"]
    else:
        pillars = set(a["trigger"].split("_")[0] for a in active_alerts)
        if len(pillars) >= 2:
            final_state = "ALERT"
            actions = ["notify_ops"]
        else:
            final_state = "WATCH"
            actions = ["log", "notify_ops"]  # user requested alerts on WATCH too

    # write alerts for each detector (include detector-specific value + confirmations)
    for a in active_alerts:
        detector_value = {}
        for k in ("top_share_pct", "delta_top_pctpoints", "hhijump", "hhi_now", "hhi_prev",
                  "atm_band_pct", "total_dwoi", "ma30", "pct_change_5"):
            if k in a:
                detector_value[k] = a[k]
        if not detector_value:
            detector_value = {kk: vv for kk, vv in a.items() if kk not in ("trigger","level")}

        alert_payload = {
            "trigger": a.get("trigger"),
            "level": a.get("level"),
            "reason": a.get("trigger"),
            "value": detector_value,
            "confirmations": confirmations,
            "final_state": final_state,
            "actions": actions,
            "cycle_timestamp": cycle.get("generated_at"),
        }
        write_alert(alert_payload)

    return {
        "final_state": final_state,
        "actions": actions,
        "evidence": {"alerts": active_alerts, "confirmations": confirmations, "confirms_count": confirms_count}
    }

# -------------------
# Main loop
# -------------------
def main_loop():
    kite = kite_client()
    iteration = 0
    current_tokens_df = None
    current_expiry = None
    liquidity_threshold = None

    while True:
        try:
            # rebuild strikes occasionally
            if (current_tokens_df is None) or (iteration % REBUILD_STRIKES_EVERY == 0):
                if build_tokens is None:
                    raise RuntimeError("build_tokens function not available. Ensure strike_utils.py exists.")
                df_tokens, spot, expiry = build_tokens(root="NIFTY", count=STRIKE_SIDE)
                current_tokens_df = df_tokens
                current_expiry = expiry
                # auto-set liquidity threshold per index
                root_sym = df_tokens["tradingsymbol"].iloc[0] if not df_tokens.empty else "NIFTY"
                if "BANK" in root_sym.upper():
                    liquidity_threshold = LIQUIDITY_OI_MIN_DEFAULT_BANKNIFTY
                else:
                    liquidity_threshold = LIQUIDITY_OI_MIN_DEFAULT_NIFTY

            out = compute_cycle(kite, current_tokens_df)
            H.append_cycle(out)

            # console output
            ce_net = round(out["ce_net_delta"], 2)
            pe_net = round(out["pe_net_delta"], 2)
            net_delta = round(out["net_delta"], 2)
            strike_profile = out["strike_profile_df"][["strike", "pct_of_total"]].copy()
            strike_profile["pct_of_total"] = strike_profile["pct_of_total"].round(2)
            ts = out["generated_at"]
            print(f"[{ts}] NET_DELTA = {net_delta:+,.2f}")
            print("Strike  DWOI%")
            for _, row in strike_profile.iterrows():
                print(f"{int(row['strike']):6d}   {row['pct_of_total']:6.2f}%")

            # append timeseries record
            record = {"timestamp": ts, "spot": round(out["spot"], 2), "ce_net_delta": ce_net, "pe_net_delta": pe_net, "net_delta": net_delta}
            with open(DELTA_TIMESERIES_FILE, "a", encoding="utf8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            # Run detectors
            sp_df = out["strike_profile_df"].copy()
            single = detect_single_strike_concentration(out, sp_df, liquidity_threshold)
            intraday = detect_intraday_concentration_jump(out)
            atm = detect_atm_band_domination(out)
            total_surge = detect_total_dwoi_surge(out)

            final_action = decision_engine(out, [single, intraday, atm, total_surge], liquidity_threshold)

            # Advisory prints (no halting)
            if final_action["final_state"] == "ESCALATE":
                print(">> ADVISORY ESCALATE: human review recommended.")
            elif final_action["final_state"] == "ALERT":
                print(">> ADVISORY ALERT: check confirmations.")
            else:
                print(">> WATCH: monitoring.")

            # Write consolidated CSV snapshot for this cycle
            detail = out["detail_df"].copy()
            detail["oi"] = pd.to_numeric(detail.get("oi", 0), errors="coerce").fillna(0).astype(int)
            for col in ("ltp", "iv", "delta", "dwoi", "signed_delta"):
                detail[col] = pd.to_numeric(detail.get(col), errors="coerce")
            detail["ltp"] = detail["ltp"].round(2)
            detail["iv"] = detail["iv"].round(4)
            detail["delta"] = detail["delta"].round(4)
            detail["dwoi"] = detail["dwoi"].round(2)
            detail["signed_delta"] = detail["signed_delta"].round(4)

            strike_prof = out["strike_profile_df"].copy()
            strike_prof["ce_dwoi"] = strike_prof["ce_dwoi"].round(2)
            strike_prof["pe_dwoi"] = strike_prof["pe_dwoi"].round(2)
            strike_prof["total_dwoi"] = strike_prof["total_dwoi"].round(2)
            strike_prof["pct_of_total"] = strike_prof["pct_of_total"].round(1)

            detail = detail.merge(strike_prof[["strike", "pct_of_total"]], on="strike", how="left")

            consol_fname = os.path.join(OUTPUT_DIR, f"dwoi_combined_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            detail.to_csv(consol_fname, index=False)
            strike_fname = os.path.join(OUTPUT_DIR, f"dwoi_strike_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            strike_prof.to_csv(strike_fname, index=False)

            iteration += 1
            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            print("Exiting on user interrupt.")
            break
        except Exception as e:
            print("Cycle error:", repr(e))
            time.sleep(5)

if __name__ == "__main__":
    main_loop()
