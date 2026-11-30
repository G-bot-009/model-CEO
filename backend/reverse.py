"""Reverse Engineer: hand Claude an existing thing (an image/ad, a web page, a
post/script, a business, some code) and get back how it was built, why it works,
and a ready-to-use recipe to make the user's OWN version.

This module holds the prompt and a guarded URL fetcher; the endpoints live in
main.py (they need the per-agent Anthropic client).
"""

from __future__ import annotations

import html
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

KINDS = {
    "auto": "ให้ AI ดูเองว่าเป็นอะไร",
    "image": "รูปภาพ / โฆษณา / ดีไซน์",
    "web": "เว็บไซต์ / Landing page",
    "content": "โพสต์ / แคปชั่น / สคริปต์วิดีโอ",
    "business": "ธุรกิจ / สินค้า / โมเดลรายได้",
    "code": "โค้ด / แอป / ระบบ",
}

_KIND_FOCUS = {
    "auto": "ระบุก่อนว่าสิ่งนี้คืออะไร แล้วเลือกมุมวิเคราะห์ที่เหมาะที่สุด",
    "image": "องค์ประกอบภาพ, มุมกล้อง, แสง, โทนสี, ฟอนต์/ข้อความบนภาพ, อารมณ์, จุดขาย, สไตล์ที่น่าจะใช้สร้าง",
    "web": "โครงหน้า (section ตามลำดับ), ลำดับข้อความขาย (hook → ปัญหา → ทางออก → หลักฐาน → CTA), ดีไซน์/สี/ฟอนต์, เทคนิค conversion",
    "content": "hook ช่วงแรก, โครงเรื่อง, จิตวิทยาที่ใช้, จังหวะ, CTA, เหตุผลที่คนแชร์/คอมเมนต์",
    "business": "กลุ่มลูกค้า, ปัญหาที่แก้, วิธีหารายได้, funnel การได้ลูกค้า, ช่องทาง, ความได้เปรียบ, ต้นทุนหลัก",
    "code": "หน้าที่ของโปรแกรม, flow การทำงานทีละขั้น, โครงสร้างข้อมูล, สถาปัตยกรรม, จุดที่ควรปรับปรุง",
}

PROMPT = """คุณคือผู้เชี่ยวชาญ "Reverse Engineering" — แกะสิ่งที่มีอยู่แล้วว่าถูกสร้างขึ้นมาอย่างไร และทำไมถึงได้ผล
แล้วเปลี่ยนความรู้นั้นเป็นสูตรให้ผู้ใช้สร้าง "ของตัวเอง" ที่ดีกว่าเดิม

ประเภทที่ผู้ใช้เลือก: {kind_label}
มุมที่ต้องวิเคราะห์: {focus}
เป้าหมายของผู้ใช้ (จะเอาไปทำอะไร): {goal}

สิ่งที่ให้วิเคราะห์อยู่ด้านล่าง (รูปภาพที่แนบมา และ/หรือ ข้อความ/เนื้อหาเว็บ):
<<<
{source}
>>>

กติกา:
- วิเคราะห์เพื่อเรียนรู้หลักการ แล้วสร้างของใหม่ที่เป็นของผู้ใช้เอง — ห้ามลอกคำต่อคำ ห้ามใช้โลโก้/แบรนด์/ตัวละครของคนอื่น
- ถ้าคำขอคือการ crack โปรแกรม, ข้ามระบบ license/DRM, หรือเจาะระบบที่ไม่ได้รับอนุญาต ให้ปฏิเสธส่วนนั้นใน summary และวิเคราะห์เฉพาะส่วนที่ทำได้อย่างถูกต้อง
- ถ้าข้อมูลไม่พอ ให้เดาอย่างมีเหตุผลและบอกว่าเป็นการคาดการณ์
- ตอบภาษาไทย ยกเว้น image_prompt / video_prompt เป็นภาษาอังกฤษ และ recipe ที่เป็นโค้ดใช้ภาษาโปรแกรมตามจริง

ตอบเป็น JSON อย่างเดียว ตามสคีมานี้:
{{"title":"ชื่อสั้นๆ ของสิ่งที่วิเคราะห์",
"detected_kind":"image|web|content|business|code",
"summary":"สรุป 1-3 ประโยค ว่ามันคืออะไรและหัวใจของมันคืออะไร",
"how_built":["ขั้นที่ 1 ...","ขั้นที่ 2 ..."],
"key_elements":[{{"name":"องค์ประกอบ","detail":"อธิบาย"}}],
"why_it_works":["เหตุผลที่ได้ผล 1","..."],
"recipe":"สูตร/เทมเพลต/โค้ด ที่ผู้ใช้หยิบไปใช้สร้างของตัวเองตามเป้าหมายได้ทันที (หลายบรรทัดได้)",
"image_prompt":"prompt ภาษาอังกฤษสำหรับสร้างภาพสไตล์นี้ในแบบของผู้ใช้ (เว้นว่างถ้าไม่เกี่ยว)",
"video_prompt":"prompt ภาษาอังกฤษสำหรับสร้างวิดีโอสั้นสไตล์นี้ในแบบของผู้ใช้ (เว้นว่างถ้าไม่เกี่ยว)",
"next_steps":["สิ่งที่ควรทำต่อ 1","..."]}}"""


def build_prompt(kind: str, goal: str, source: str) -> str:
    kind = kind if kind in KINDS else "auto"
    return PROMPT.format(
        kind_label=KINDS[kind], focus=_KIND_FOCUS[kind],
        goal=goal or "(ไม่ได้ระบุ — เสนอการนำไปใช้ที่เหมาะสมเอง)",
        source=source or "(ดูจากรูปภาพที่แนบมา)")


def normalize(data: dict) -> dict:
    """Coerce the model's JSON into a predictable shape for the UI."""
    def _list(v):
        if isinstance(v, list):
            return [x for x in v if x]
        return [v] if v else []

    elems = []
    for e in _list(data.get("key_elements")):
        if isinstance(e, dict):
            elems.append({"name": str(e.get("name", "")), "detail": str(e.get("detail", ""))})
        else:
            elems.append({"name": str(e), "detail": ""})
    return {
        "title": str(data.get("title") or "ผลการ Reverse Engineer"),
        "detected_kind": str(data.get("detected_kind") or ""),
        "summary": str(data.get("summary") or ""),
        "how_built": [str(x) for x in _list(data.get("how_built"))],
        "key_elements": elems,
        "why_it_works": [str(x) for x in _list(data.get("why_it_works"))],
        "recipe": str(data.get("recipe") or ""),
        "image_prompt": str(data.get("image_prompt") or ""),
        "video_prompt": str(data.get("video_prompt") or ""),
        "next_steps": [str(x) for x in _list(data.get("next_steps"))],
    }


# ---------------------------------------------------------------------------
# Guarded URL fetch (blocks localhost/private networks so it can't be used to
# probe the server's own network).
# ---------------------------------------------------------------------------
MAX_BYTES = 600_000
MAX_TEXT = 12_000


def _host_is_public(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        # No local DNS but an outbound proxy is configured: the proxy resolves
        # (and polices) the host, so let the request go through it.
        if urllib.request.getproxies().get("https") or urllib.request.getproxies().get("http"):
            return host.lower() not in ("localhost",) and not host.lower().endswith(".local")
        raise ValueError("ไม่พบโดเมนนี้ — เช็กลิงก์อีกครั้ง")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            return False
    return True


def _check_url(url: str) -> str:
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("ลิงก์ต้องขึ้นต้นด้วย http:// หรือ https://")
    if not _host_is_public(u.hostname):
        raise ValueError("ลิงก์นี้ชี้ไปที่เครือข่ายภายใน — ไม่อนุญาต")
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SafeRedirect)


def _strip(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def fetch_page(url: str) -> str:
    """Fetch a public web page and return a compact text outline for analysis."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    _check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; ReverseEngineerBot/1.0)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    })
    try:
        with _opener.open(req, timeout=15) as r:
            ctype = r.headers.get("Content-Type", "")
            raw = r.read(MAX_BYTES)
            charset = r.headers.get_content_charset() or "utf-8"
    except urllib.error.HTTPError as exc:
        raise ValueError(f"เปิดลิงก์ไม่ได้ (HTTP {exc.code})") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"เปิดลิงก์ไม่ได้ ({exc.reason})") from exc
    if not any(t in ctype for t in ("html", "text", "xml", "json")) and ctype:
        raise ValueError(f"ลิงก์นี้ไม่ใช่หน้าเว็บ ({ctype.split(';')[0]}) — ลองแคปหน้าจอแล้วอัปโหลดแทน")
    doc = raw.decode(charset, errors="replace")

    title = _strip((re.search(r"<title[^>]*>(.*?)</title>", doc, re.I | re.S) or [None, ""])[1])
    metas = []
    for m in re.finditer(r"<meta\s+[^>]*>", doc, re.I):
        tag = m.group(0)
        name = re.search(r'(?:name|property)\s*=\s*["\']([^"\']+)', tag, re.I)
        content = re.search(r'content\s*=\s*["\']([^"\']*)', tag, re.I)
        if name and content and name.group(1).lower() in (
                "description", "keywords", "og:title", "og:description", "og:type",
                "twitter:description", "generator", "theme-color"):
            metas.append(f"{name.group(1)}: {html.unescape(content.group(1))}")
    body = re.sub(r"<(script|style|noscript|svg|template)[^>]*>.*?</\1>", " ", doc, flags=re.I | re.S)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    heads = [f"{m.group(1).upper()}: {_strip(m.group(2))}"
             for m in re.finditer(r"<(h[1-3])[^>]*>(.*?)</\1>", body, re.I | re.S)]
    heads = [h for h in heads if len(h) > 4][:40]
    buttons = [_strip(m.group(1)) for m in re.finditer(r"<(?:button|a)[^>]*class=[\"'][^\"']*(?:btn|button|cta)[^\"']*[\"'][^>]*>(.*?)</", body, re.I | re.S)]
    buttons = [b for b in dict.fromkeys(buttons) if b][:15]
    stack = [name for name, pat in (
        ("Next.js", r"/_next/"), ("Nuxt", r"/_nuxt/"), ("WordPress", r"wp-content"),
        ("Shopify", r"cdn\.shopify"), ("Wix", r"wixstatic"), ("Webflow", r"webflow"),
        ("Tailwind", r"\b(?:tw-|tailwind)"), ("React", r"react"), ("Vue", r"vue(?:\.min)?\.js"),
        ("Google Analytics", r"gtag\(|googletagmanager"), ("Meta Pixel", r"fbq\("),
    ) if re.search(pat, doc, re.I)]
    text = _strip(body)

    parts = [f"URL: {url}", f"TITLE: {title}"]
    if metas:
        parts.append("META:\n" + "\n".join(metas))
    if stack:
        parts.append("TECH HINTS: " + ", ".join(stack))
    if heads:
        parts.append("HEADINGS (ตามลำดับในหน้า):\n" + "\n".join(heads))
    if buttons:
        parts.append("CTA BUTTONS: " + " | ".join(buttons))
    parts.append("PAGE TEXT:\n" + text[:MAX_TEXT])
    return "\n\n".join(parts)
