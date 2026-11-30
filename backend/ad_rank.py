"""Ad ranking: pull ad-level insights from Meta and sort ads into groups the
user can act on.

- Top Rank        best cost per result among ads that spent enough to judge
- Bottom Rank     spent enough but delivered the worst cost per result
- Rising Stars    strong click-through but still on a small budget (scale up)
- Audience Growth reaches new people cheaply (low cost per 1,000 reach, low frequency)
- Benchmark       low / mid / high bands (25th/50th/75th percentile) from the
                  account's own data, so "good" means good for THIS account

All ranking is plain arithmetic on real numbers from the Graph API; nothing is
invented when data is missing.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

GRAPH = "https://graph.facebook.com/v19.0"

# What counts as a "result" for each goal (first match wins).
GOALS = {
    "auto": ["purchase", "lead", "onsite_conversion.messaging_conversation_started_7d", "link_click"],
    "purchase": ["purchase", "offsite_conversion.fb_pixel_purchase", "onsite_web_purchase"],
    "lead": ["lead", "onsite_conversion.lead_grouped", "offsite_conversion.fb_pixel_lead"],
    "message": ["onsite_conversion.messaging_conversation_started_7d"],
    "engagement": ["post_engagement", "page_engagement"],
    "video": ["video_view"],
    "click": ["link_click"],
}
GOAL_LABEL = {
    "auto": "อัตโนมัติ", "purchase": "ยอดซื้อ", "lead": "Leads", "message": "ทักแชท",
    "engagement": "การมีส่วนร่วม", "video": "ดูวิดีโอ", "click": "คลิกลิงก์",
}
PRESETS = ("last_7d", "last_14d", "last_30d", "this_month", "last_month", "maximum")


def _get(url: str, timeout: int = 25) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "GOffice-ads/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def fetch_ad_insights(token: str, ad_account_id: str, date_preset: str = "last_7d",
                      level: str = "ad") -> list:
    """Insight rows at campaign / adset / ad level (follows paging, max ~500 rows)."""
    level = level if level in ("campaign", "adset", "ad") else "ad"
    acct = ad_account_id if str(ad_account_id).startswith("act_") else f"act_{ad_account_id}"
    preset = date_preset if date_preset in PRESETS else "last_7d"
    q = urllib.parse.urlencode({
        "level": level, "date_preset": preset, "limit": 100, "access_token": token,
        "fields": "campaign_id,adset_id,ad_id,ad_name,adset_name,campaign_name,spend,impressions,reach,frequency,"
                  "inline_link_clicks,ctr,cpm,actions,purchase_roas",
    })
    url, rows = f"{GRAPH}/{acct}/insights?{q}", []
    for _ in range(5):
        d = _get(url)
        if "error" in d:
            raise RuntimeError((d["error"] or {}).get("message", "Graph API error"))
        rows.extend(d.get("data", []))
        url = ((d.get("paging") or {}).get("next")) or ""
        if not url:
            break
    return rows


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _action(actions, types) -> tuple[float, str]:
    by = {a.get("action_type"): _f(a.get("value")) for a in (actions or [])}
    for t in types:
        if by.get(t):
            return by[t], t
    return 0.0, ""


def normalize(rows: list, goal: str = "auto", level: str = "ad") -> list:
    types = GOALS.get(goal, GOALS["auto"])
    out = []
    for r in rows:
        spend = _f(r.get("spend"))
        imp = int(_f(r.get("impressions")))
        reach = int(_f(r.get("reach")))
        clicks = int(_f(r.get("inline_link_clicks")))
        results, rtype = _action(r.get("actions"), types)
        roas = 0.0
        if r.get("purchase_roas"):
            roas = _f((r["purchase_roas"][0] or {}).get("value"))
        out.append({
            "id": r.get({"campaign": "campaign_id", "adset": "adset_id"}.get(level, "ad_id")),
            "name": r.get({"campaign": "campaign_name", "adset": "adset_name"}.get(level, "ad_name")) or "(ไม่มีชื่อ)",
            "adset": r.get("adset_name", ""), "campaign": r.get("campaign_name", ""),
            "spend": round(spend, 2), "impressions": imp, "reach": reach, "clicks": clicks,
            "ctr": round(clicks / imp * 100, 2) if imp else 0.0,
            "cpm": round(spend / imp * 1000, 2) if imp else 0.0,
            "cpr_reach": round(spend / reach * 1000, 2) if reach else 0.0,   # cost per 1,000 people reached
            "frequency": round(_f(r.get("frequency")) or (imp / reach if reach else 0), 2),
            "results": results, "result_type": rtype,
            "cost_per_result": round(spend / results, 2) if results else 0.0,
            "roas": round(roas, 2),
        })
    return out


def _pct(values: list, p: float) -> float:
    v = sorted(x for x in values if x > 0)
    if not v:
        return 0.0
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 2)


def benchmark(ads: list) -> dict:
    """Low/mid/high bands from the account's own ads. For cost metrics lower is
    better; the UI reads 'good' accordingly."""
    out = {}
    for key, better in (("ctr", "high"), ("cpm", "low"), ("cost_per_result", "low"),
                        ("cpr_reach", "low"), ("frequency", "low"), ("roas", "high")):
        vals = [a[key] for a in ads if a["spend"] > 0]
        out[key] = {"p25": _pct(vals, .25), "p50": _pct(vals, .5), "p75": _pct(vals, .75),
                    "better": better, "n": len([x for x in vals if x > 0])}
    return out


def rank(ads: list, top_n: int = 5) -> dict:
    spenders = [a for a in ads if a["spend"] > 0]
    if not spenders:
        return {"top": [], "bottom": [], "rising": [], "growth": [], "benchmark": benchmark(ads),
                "min_spend": 0, "total_spend": 0, "count": len(ads)}
    med_spend = _pct([a["spend"] for a in spenders], .5)
    # "spent enough to judge" = at least half the median spend (avoids judging ads on pennies)
    judged = [a for a in spenders if a["spend"] >= med_spend * 0.5]
    with_res = [a for a in judged if a["results"] > 0]
    bm = benchmark(ads)

    top = sorted(with_res, key=lambda a: (a["cost_per_result"], -a["results"]))[:top_n]
    # bottom: spent enough but zero results first (by spend), then worst cost per result
    zero = sorted([a for a in judged if a["results"] == 0], key=lambda a: -a["spend"])
    worst = sorted([a for a in with_res if a not in top], key=lambda a: -a["cost_per_result"])
    bottom = (zero + worst)[:top_n]
    # rising: CTR in the top quarter but spend at/below the median → worth more budget
    ctr75 = bm["ctr"]["p75"]
    rising = sorted([a for a in spenders if ctr75 and a["ctr"] >= ctr75 and a["spend"] <= med_spend
                     and a not in bottom], key=lambda a: -a["ctr"])[:top_n]
    # audience growth: cheapest cost per 1,000 reached while frequency is still low
    growth = sorted([a for a in spenders if a["reach"] > 0 and (a["frequency"] or 0) < 2.0],
                    key=lambda a: a["cpr_reach"])[:top_n]
    return {"top": top, "bottom": bottom, "rising": rising, "growth": growth, "benchmark": bm,
            "min_spend": round(med_spend * 0.5, 2), "total_spend": round(sum(a["spend"] for a in ads), 2),
            "count": len(ads)}
