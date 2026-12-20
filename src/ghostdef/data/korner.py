"""Korner / ortalanan serbest vuruş tek-an verisi (plan 2026-12-17-korner-duran-top, K0-K1).

Satır = bir vuruş anı. Vuruş yapan takım +x'e hücum eder (gerekirse saha merkezi etrafında 180° döndürülür) ve y,
vuruş yeri y ≤ 34 olacak biçimde aynalanır (tüm kornerler tek köşeye); metre, 105×68. 11 hücum + 11 savunma yuvası
(yuva sırası anlamsızdır: küme); `*_var` dolu yuvaları, `*_kaleci` kalecileri, `*_gorunur` (yalnız PFF) VISIBLE'ı işaretler.
tur: 0 korner, 1 ortalanan serbest vuruş.
Kaynaklar: PFF olay anlık görüntüsü (vuruş anı, ham konum); IDSSE tracking (vuruş karesi izden bulunur, DFL damgası ±1 s gürültülü).
"""
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

from . import idsse, pas, pff
from .ortak_format import SAHA_X, SAHA_Y

KOK = Path(__file__).resolve().parents[3] / "data" / "processed" / "korner"
KORNER, SERBEST = 0, 1
ALANLAR = ("tur", "mac_id", "period", "t", "top_xy", "a_xy", "a_var", "a_kaleci", "a_vurucu", "a_gorunur",
           "d_xy", "d_var", "d_kaleci", "d_gorunur", "kisa")


def yonlendir(xy: np.ndarray, sola: bool, top_xy: np.ndarray):
    """xy [...,2] ve top_xy [2]: sola hücum ediyorsa 180° döndür; sonra vuruş yeri y > 34 ise y'yi aynala. Dönüş (xy, top_xy)."""
    xy, top_xy = pas.hucum_saga(xy, sola), pas.hucum_saga(top_xy, sola)
    if top_xy[1] > SAHA_Y / 2:
        xy = xy.copy()
        xy[..., 1] = SAHA_Y - xy[..., 1]
        top_xy = np.array([top_xy[0], SAHA_Y - top_xy[1]])
    return xy, top_xy


def _satir(tur, mac_id, period, t, top_xy, a, d, kisa):
    """a, d: dict(xy [11,2] NaN=yok, kaleci, gorunur[, vurucu])."""
    return dict(tur=tur, mac_id=str(mac_id), period=period, t=t, top_xy=top_xy,
                a_xy=a["xy"], a_var=~np.isnan(a["xy"][:, 0]), a_kaleci=a["kaleci"], a_vurucu=a["vurucu"], a_gorunur=a["gorunur"],
                d_xy=d["xy"], d_var=~np.isnan(d["xy"][:, 0]), d_kaleci=d["kaleci"], d_gorunur=d["gorunur"], kisa=kisa)


def _topla(satirlar: list) -> dict:
    n = len(satirlar)
    if n == 0:
        return {k: np.zeros(0) for k in ALANLAR}
    return {k: np.array([s[k] for s in satirlar]) for k in ALANLAR}


def birlestir(parcalar: list) -> dict:
    parcalar = [p for p in parcalar if len(p["tur"])]
    return {k: np.concatenate([p[k] for p in parcalar]) for k in ALANLAR}


# ---------------------------------------------------------------- PFF
def pff_vuruslari(mac_id: str, kok: Path = pff.KOK) -> tuple[dict, dict]:
    """Bir PFF maçının korner (setpieceType C) ve ortalanan serbest vuruş (F + CR) satırları; eleme sayaçları."""
    olaylar = json.loads((kok / "Event Data" / f"{mac_id}.json").read_text(encoding="utf-8"))
    dislanan = pff.TAKIM_TERS_DONEMLER.get(str(mac_id), set())
    ofset = {}
    for e in olaylar:
        g = e["gameEvents"]
        if g["gameEventType"] in pas.KICKOFF and g["period"] not in ofset:
            ofset[g["period"]] = e["startTime"]
    sayac = dict(korner=0, serbest_orta=0, ters_donem=0, yon_yok=0, ofset_yok=0, vurucu_yok=0, top_yok=0, kaleci_yok=0, vuruscu_uzak=0)
    satirlar = []
    for e in olaylar:
        g, pe = e["gameEvents"], e.get("possessionEvents") or {}
        tur_k = pe.get("possessionEventType")
        sp = g.get("setpieceType")
        if sp == "C" and tur_k in ("CR", "PA"):
            tur, kisa = KORNER, tur_k == "PA"
        elif sp == "F" and tur_k == "CR":
            tur, kisa = SERBEST, False
        else:
            continue
        sayac["korner" if tur == KORNER else "serbest_orta"] += 1
        if g["period"] in dislanan:
            sayac["ters_donem"] += 1
            continue
        yon = e["stadiumMetadata"].get("teamAttackingDirection")
        if yon not in ("L", "R"):
            sayac["yon_yok"] += 1
            continue
        if g["period"] not in ofset:
            sayac["ofset_yok"] += 1
            continue
        L, W = float(e["stadiumMetadata"]["pitchLength"]), float(e["stadiumMetadata"]["pitchWidth"])
        ev = bool(g["homeTeam"])
        ark, rak = (e["homePlayers"], e["awayPlayers"]) if ev else (e["awayPlayers"], e["homePlayers"])
        vid = pe.get("crosserPlayerId" if tur_k == "CR" else "passerPlayerId")

        def kur(oyuncular, vurucu_id=None):
            xy = np.full((11, 2), np.nan)
            kal, gor, vur = (np.zeros(11, bool) for _ in range(3))
            for i, p in enumerate(oyuncular[:11]):
                if p.get("x") is None or p.get("y") is None:
                    continue
                xy[i] = pas.pff_metre(p["x"], p["y"], L, W)
                kal[i] = p.get("positionGroupType") == "GK"
                gor[i] = p.get("visibility") == "VISIBLE"
                vur[i] = vurucu_id is not None and p.get("playerId") == vurucu_id
            return dict(xy=xy, kaleci=kal, gorunur=gor, vurucu=vur)
        a, d = kur(ark, vid), kur(rak)
        if not a["vurucu"].any():
            sayac["vurucu_yok"] += 1
            continue
        if not d["kaleci"].any():
            sayac["kaleci_yok"] += 1
            continue
        b = e.get("ball")
        b = b[0] if isinstance(b, list) and b else (b if isinstance(b, dict) else {})
        vur_xy = a["xy"][np.argmax(a["vurucu"])]
        # top konumu ESTIMATED olabilir: vurucudan >6 m uzaksa vurucunun konumu top sayılır
        top = np.array([np.nan, np.nan])
        if b.get("x") is not None and b.get("y") is not None:
            top = pas.pff_metre(b["x"], b["y"], L, W)
        if np.isnan(top[0]) or np.linalg.norm(top - vur_xy) > 6.0:
            sayac["vuruscu_uzak" if not np.isnan(top[0]) else "top_yok"] += 1
            top = vur_xy
        sola = yon == "L"
        if tur == KORNER:   # vuruş anında top köşe bayrağındadır (ESTIMATED top konumundan daha güvenilir); taraf vurucudan
            top = np.array([0.0 if sola else SAHA_X, 0.0 if vur_xy[1] < SAHA_Y / 2 else SAHA_Y])
        allxy, top = yonlendir(np.concatenate([a["xy"], d["xy"]]), sola, top)
        a["xy"], d["xy"] = allxy[:11], allxy[11:]
        # y aynalama NaN'ı bozmaz; vurucunun yönlendirilmiş konumu top yeri olarak kalır
        satirlar.append(_satir(tur, mac_id, g["period"], e["eventTime"] - ofset[g["period"]], top, a, d, kisa))
    sayac["satir"] = len(satirlar)
    return _topla(satirlar), sayac


# ---------------------------------------------------------------- IDSSE
def idsse_olaylari(mac_id: str, kok: Path = idsse.KOK) -> list:
    """DFL olay XML'inden korner ve ortalanan serbest vuruş (FreeKick içinde Cross) olayları: [{tur, takim_id, zaman_str, kisa}]."""
    kok_el = ET.parse(idsse.dosyalar(mac_id, kok)["event"]).getroot()
    cikti = []
    for ev in kok_el.iter("Event"):
        for ad, tur in (("CornerKick", KORNER), ("FreeKick", SERBEST)):
            k = ev.find(ad)
            if k is None:
                continue
            orta = k.find(".//Cross") is not None
            if tur == SERBEST and not orta:
                continue
            cikti.append(dict(tur=tur, takim_id=k.get("Team"), zaman=ev.get("EventTime"), karar=k.get("DecisionTimestamp"),
                              kisa=tur == KORNER and not orta))
    return cikti


def _donem_basi(mac_id: str, kok: Path = idsse.KOK) -> dict:
    """GameSection → ilk iz karesinin mutlak zamanı (epoch sn). Olay damgası − bu = HamMac.t ile aynı eksen (kloppy ts, ilk kare 0)."""
    bas, ilk = {}, False
    for _, el in ET.iterparse(idsse.dosyalar(mac_id, kok)["tracking"], events=("start",)):
        if el.tag == "FrameSet":
            sec, ilk = el.get("GameSection"), True
        elif el.tag == "Frame" and ilk:      # yedek oyuncular dönem başından sonra başlar → tüm kümelerin ilk karesinin en erkeni
            ilk = False
            z = datetime.fromisoformat(el.get("T")).timestamp()
            bas[sec] = min(bas.get(sec, z), z)
    return bas


def _takim_rolleri(mac_id: str, kok: Path = idsse.KOK) -> dict:
    return {t.get("TeamId"): t.get("Role") for t in ET.parse(idsse.dosyalar(mac_id, kok)["meta"]).getroot().iter("Team")}


def vurus_karesi(t, top, oyunda, t_olay, korner: bool, pencere=(-4.0, 8.0), olu_s=1.0):
    """Vuruş karesi = olay damgası çevresinde (t_olay + pencere) topun ölüden canlıya geçtiği ilk kare (önceki ≥olu_s s
    ölü). IDSSE'de ölü topta iz son çıkış yerinde donuk, vuruşta top ilk canlı karede vuruş noktasındadır (kornerde köşe
    ≤3 m). DFL damgası vuruştan medyan ~3 s ÖNCE (teşhis: J03WOH 2,6/3,2 s) → pencere asimetrik. Birden çok aday varsa
    damgaya en yakını. t [T] sn, top [T,3], oyunda [T] bool; dönüş kare indisi ya da None."""
    fps = 1.0 / np.median(np.diff(t))
    n = int(round(olu_s * fps))
    lo, hi = np.searchsorted(t, [t_olay + pencere[0], t_olay + pencere[1]])
    adaylar = []
    for f in range(max(lo, n), min(hi, len(t))):
        if not oyunda[f] or oyunda[f - n:f].any() or np.isnan(top[f, 0]):
            continue
        if korner:
            kose = np.array([[0, 0], [0, SAHA_Y], [SAHA_X, 0], [SAHA_X, SAHA_Y]])
            if np.linalg.norm(kose - top[f, :2], axis=1).min() > 3.0:
                continue
        adaylar.append(f)
    return min(adaylar, key=lambda f: abs(t[f] - t_olay)) if adaylar else None


def idsse_vuruslari(mac_id: str, ham=None, kok: Path = idsse.KOK) -> tuple[dict, dict]:
    """Bir IDSSE maçının korner / ortalanan serbest vuruş satırları. Vuruş karesi izden bulunur (`vurus_karesi`);
    bulunamayanlar sayılır. Savunma kalecisi: meta rolü TW; vurucu: vuruş anında en yakın hücum oyuncusu."""
    ham = ham if ham is not None else idsse.yukle(mac_id, kok)
    bas = _donem_basi(mac_id, kok)
    rol = _takim_rolleri(mac_id, kok)
    sec_ad = {1: "firstHalf", 2: "secondHalf"}
    sayac = dict(korner=0, serbest_orta=0, kare_yok=0, donem_yok=0, takim_yok=0, yon_belirsiz=0, oyuncu_eksik=0, kaleci_yok=0,
                 kisa_korner=0, sapma=[])
    satirlar = []
    for ev in idsse_olaylari(mac_id, kok):
        tur = ev["tur"]
        sayac["korner" if tur == KORNER else "serbest_orta"] += 1
        # (dönem, olay zamanı): hangi dönemin başına göre en makul (≥0) olan
        mutlak = datetime.fromisoformat(ev["zaman"]).timestamp()
        adaylar = [(p, mutlak - b) for p, s in sec_ad.items() if (b := bas.get(s)) is not None and 0 <= mutlak - b <= 3600 * 1.2]
        if not adaylar:
            sayac["donem_yok"] += 1
            continue
        # ikinci yarı iz kaydı birinciden sonra başlar: en geç başlayan dönem (en küçük pozitif t) gerçek dönemdir
        p, t_olay = min(adaylar, key=lambda x: x[1])
        s = ham.period == p
        idx = np.flatnonzero(s)
        f = vurus_karesi(ham.t[s], ham.top[s], ham.oyunda[s], t_olay, tur == KORNER)
        if f is None:
            sayac["kare_yok"] += 1
            continue
        f = idx[f]
        sayac["sapma"].append(float(ham.t[f] - ham.t[idx[0]] - t_olay))   # vuruş − damga (s)
        takim = {"home": 0, "guest": 1}.get(rol.get(ev["takim_id"]))
        if takim is None:
            sayac["takim_yok"] += 1
            continue
        xy = ham.xy[f]                                    # [P,2] NaN = sahada değil
        var = ~np.isnan(xy[:, 0])
        tk = ham.oyuncu_takim
        kal = np.array([r == "TW" for r in ham.oyuncu_rol])
        a_i, d_i = np.flatnonzero(var & (tk == takim))[:11], np.flatnonzero(var & (tk != takim))[:11]
        if len(a_i) < 10 or len(d_i) < 10:
            sayac["oyuncu_eksik"] += 1
            continue
        top = ham.top[f, :2].astype(np.float64)
        if tur == KORNER:
            top_x = top[0]
        else:
            # serbest vuruş: hücum yönü = topun yakın olduğu kale; ortada (±10 m) belirsiz
            top_x = top[0]
            if abs(top_x - SAHA_X / 2) < 10:
                sayac["yon_belirsiz"] += 1
                continue
        sola = top_x < SAHA_X / 2
        if not kal[d_i].any():
            sayac["kaleci_yok"] += 1
            continue

        def kur(ii, vurucu=False):
            o = dict(xy=np.full((11, 2), np.nan), kaleci=np.zeros(11, bool), gorunur=np.ones(11, bool), vurucu=np.zeros(11, bool))
            o["xy"][:len(ii)] = xy[ii]
            o["kaleci"][:len(ii)] = kal[ii]
            if vurucu:
                o["vurucu"][int(np.argmin(np.linalg.norm(xy[ii] - top, axis=1)))] = True
            return o
        a, d = kur(a_i, True), kur(d_i)
        kisa = ev["kisa"]
        allxy, top_o = yonlendir(np.concatenate([a["xy"], d["xy"]]), sola, top)
        a["xy"], d["xy"] = allxy[:11], allxy[11:]
        satirlar.append(_satir(tur, mac_id, p, float(ham.t[f] - ham.t[idx[0]]), top_o, a, d, kisa))
    sayac["satir"] = len(satirlar)
    return _topla(satirlar), sayac
