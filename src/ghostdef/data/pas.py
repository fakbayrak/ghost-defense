"""Pas isabet modeli verisi: PFF olay anlık görüntüsü + StatsBomb 360 → açık oyun pas tabloları (plan 2026-12-14-pas-modeli, adım 1).

Her pas satırı pasör takımı +x'e hücum edecek biçimde (gerekirse saha merkezi etrafında 180° döndürülmüş), metre, 105×68.
Oyuncu dizileri sabit 22 yuvadır: yuva 0–10 pasörün takımı, 11–21 rakip; `oyuncu_var` dolu yuvaları işaretler
(boşlar NaN). Tablo alanları satır indisiyle hizalıdır; `.npz` olarak yazılır (parquet için pyarrow kurulu değil).

PFF kod anlamları (olay şartnamesi v2.5, `data/raw/pff/Event Data/PFF FC Event Data Specification v2.5.pdf`):
- `passOutcomeType` (orta "CR" olayında `crossOutcomeType`, aynı kodlar; crosserPlayerId/targetPlayerId): B engellendi, C tamam, D savunma kesmesi, I istemsiz şut, G istemsiz kendi kale, O saha dışı, S duruş.
  Etiket: C → 1; D/B/O → 0; S/I/G → dışlanır (takım arkadaşına ulaşma durumu belirsiz).
- `gameEvents.setpieceType`: C korner, D hakem topu, F serbest vuruş, G aut, K başlama vuruşu, O açık oyun, P penaltı,
  T taç. Açık oyun = "O".
- `stadiumMetadata.teamAttackingDirection`: topa sahip takımın hücum yönü (R/L) → yön normalizasyonu.
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as _Yol
from scipy.optimize import linear_sum_assignment

from . import pff, statsbomb
from .ortak_format import SAHA_X, SAHA_Y

KOK = Path(__file__).resolve().parents[3] / "data" / "processed" / "pas"
N_YUVA = 22
PFF_ETIKET = {"C": 1, "D": 0, "B": 0, "O": 0}      # başka kod (S, I, G) → -1 (dışla)
SB_ETIKET = {None: 1, "Incomplete": 0, "Out": 0, "Pass Offside": 0}   # Unknown, Injury Clearance → -1
SB_ACIK_OYUN = {None, "Recovery", "Interception"}
KICKOFF = {"FIRSTKICKOFF", "SECONDKICKOFF", "THIRDKICKOFF", "FOURTHKICKOFF"}
ESLESME_PENCERE = 0.5   # s; δ düzeltmesinden sonra izin verilen zaman farkı (mesafe kapısı yok; uzaklık ayrıca saklanır)


# ---------------------------------------------------------------- saf yardımcılar
def etiket_pff(kod) -> int:
    return PFF_ETIKET.get(kod, -1)


def etiket_sb(ad) -> int:
    return SB_ETIKET.get(ad, -1)


def hucum_saga(xy: np.ndarray, sola: np.ndarray) -> np.ndarray:
    """`sola` (bool, xy'nin ön boyutlarıyla yayınlanabilir) olan noktaları saha merkezi etrafında 180° döndürür."""
    return statsbomb.mutlaga(np.asarray(xy, dtype=np.float64), np.asarray(sola, dtype=bool))


def pff_metre(x, y, uzunluk: float = SAHA_X, genislik: float = SAHA_Y) -> np.ndarray:
    """PFF (orijin saha merkezi) → sol alt köşe orijinli 105×68 m; ölçek pff.yukle ile aynı."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return np.stack([(x + uzunluk / 2) * SAHA_X / uzunluk, (y + genislik / 2) * SAHA_Y / genislik], axis=-1)


def _delta_bul(period_a, t_a, xy_a, takim_a, period_b, t_b, xy_b, takim_b) -> dict:
    """Dönem başına zaman kayması (t_a ≈ t_b + δ): aynı dönem ve takımda, pasör konumu ≤8 m olan çiftlerin zaman
    farkı histogramının (0,25 s kutu, ±60 s) tepesi; tepeyi çevreleyen ±0,5 s'nin medyanı."""
    sonuc = {}
    for p in np.intersect1d(period_a, period_b):
        fark = []
        for k in (0, 1):
            ia, ib = np.flatnonzero((period_a == p) & (takim_a == k)), np.flatnonzero((period_b == p) & (takim_b == k))
            if len(ia) == 0 or len(ib) == 0:
                continue
            dt = t_a[ia][:, None] - t_b[ib][None]
            yakin = (np.abs(dt) <= 60) & (np.linalg.norm(xy_a[ia][:, None] - xy_b[ib][None], axis=-1) <= 8.0)
            fark.append(dt[yakin])
        fark = np.concatenate(fark) if fark else np.zeros(0)
        if len(fark) == 0:
            continue
        sayi, kenar = np.histogram(fark, bins=np.arange(-60, 60.25, 0.25))
        merkez = 0.5 * (kenar[:-1] + kenar[1:])[np.argmax(sayi)]
        sonuc[int(p)] = float(np.median(fark[np.abs(fark - merkez) <= 0.5]))
    return sonuc


def eslestir(period_a, t_a, xy_a, takim_a, period_b, t_b, xy_b, takim_b,
             pencere: float = ESLESME_PENCERE):
    """İki pas listesini (a = PFF, b = SB) aynı dönem + takım + (δ düzeltmeli) |dt| ≤ pencere s koşuluyla
    Macar ataması (maliyet = |dt|) ile eşler; pasör uzaklığı eşik değil, çıktıdır. Dönüş: (ia, ib, uzaklık, δ sözlüğü); eşleşmeyenler yok."""
    period_a, period_b = np.asarray(period_a), np.asarray(period_b)
    takim_a, takim_b = np.asarray(takim_a), np.asarray(takim_b)
    t_a, t_b = np.asarray(t_a, float), np.asarray(t_b, float)
    xy_a, xy_b = np.asarray(xy_a, float), np.asarray(xy_b, float)
    delta = _delta_bul(period_a, t_a, xy_a, takim_a, period_b, t_b, xy_b, takim_b)
    ia_l, ib_l, d_l = [], [], []
    for p, dl in delta.items():
        for k in (0, 1):
            ia, ib = np.flatnonzero((period_a == p) & (takim_a == k)), np.flatnonzero((period_b == p) & (takim_b == k))
            if len(ia) == 0 or len(ib) == 0:
                continue
            d = np.linalg.norm(xy_a[ia][:, None] - xy_b[ib][None], axis=-1)
            dt = np.abs(t_a[ia][:, None] - t_b[ib][None] - dl)
            gecerli = dt <= pencere
            maliyet = np.where(gecerli, dt, 1e6)
            i, j = linear_sum_assignment(maliyet)
            iyi = gecerli[i, j]
            ia_l.append(ia[i[iyi]])
            ib_l.append(ib[j[iyi]])
            d_l.append(d[i[iyi], j[iyi]])
    if not ia_l:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), delta
    ia, ib, d = np.concatenate(ia_l), np.concatenate(ib_l), np.concatenate(d_l)
    s = np.argsort(ia)
    return ia[s], ib[s], d[s], delta


# ---------------------------------------------------------------- PFF
def _int(v) -> int:
    return -1 if v is None else int(v)


def _slotlar(takim_ark: list, rakip: list) -> list:
    """Pasörün takımı önde, en çok 11+11 yuva (fazlası atılır; sayılır)."""
    return takim_ark[:11], rakip[:11]


def pff_paslari(mac_id: str, kok: Path = pff.KOK) -> tuple[dict, dict]:
    """Bir PFF maçının açık oyun pas satırları (diziler sözlüğü) ve eleme sayaçları."""
    olaylar = json.loads((kok / "Event Data" / f"{mac_id}.json").read_text(encoding="utf-8"))
    meta = json.loads((kok / "Metadata" / f"{mac_id}.json").read_text(encoding="utf-8"))[0]
    meta_yon = pff.meta_yon(meta)
    dislanan = pff.TAKIM_TERS_DONEMLER.get(str(mac_id), set())
    # dönem başlangıcının video zamanı (tracking'de periodElapsedTime = 0 karesi)
    ofset = {}
    for e in olaylar:
        g = e["gameEvents"]
        if g["gameEventType"] in KICKOFF and g["period"] not in ofset:
            ofset[g["period"]] = e["startTime"]

    sayac = {"pas_toplam": 0, "ters_donem": 0, "duran_top": 0, "etiket_disi": 0, "yon_yok": 0, "ofset_yok": 0,
             "pasor_yok": 0, "orta": 0, "yon_celiskisi": 0, "yuva_fazla": 0}
    satir = {k: [] for k in ("period", "t", "olay_id", "takim", "pasor_id", "hedef_id", "pasor_xy", "hedef_xy",
                             "top_xyz", "top_gorunur", "yukseklik", "govde", "pas_turu", "etiket", "ortada",
                             "oyuncu_xy", "oyuncu_var", "oyuncu_arkadas", "oyuncu_pasor", "oyuncu_hedef", "oyuncu_gorunur",
                             "oyuncu_kaleci", "oyuncu_guven")}
    guven = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    for e in olaylar:
        pe = e.get("possessionEvents") or {}
        tur = pe.get("possessionEventType")
        if tur not in ("PA", "CR"):
            continue
        orta = tur == "CR"                       # orta: oyuncu/sonuç alanları crosser*/crossOutcomeType
        sayac["pas_toplam"] += 1
        g, sm = e["gameEvents"], e["stadiumMetadata"]
        if g["period"] in dislanan:
            sayac["ters_donem"] += 1
            continue
        if g.get("setpieceType") != "O":
            sayac["duran_top"] += 1
            continue
        et = etiket_pff(pe.get("crossOutcomeType" if orta else "passOutcomeType"))
        if et < 0:
            sayac["etiket_disi"] += 1
            continue
        yon = sm.get("teamAttackingDirection")
        if yon not in ("L", "R"):
            sayac["yon_yok"] += 1
            continue
        if g["period"] not in ofset:
            sayac["ofset_yok"] += 1
            continue
        ev = bool(g["homeTeam"])
        if g["period"] in meta_yon and (yon == "R") != (meta_yon[g["period"]] == ev):
            sayac["yon_celiskisi"] += 1          # satır yine de teamAttackingDirection ile alınır
        sola = yon == "L"
        L, W = float(sm["pitchLength"]), float(sm["pitchWidth"])
        pasor_id, hedef_id = _int(pe.get("crosserPlayerId" if orta else "passerPlayerId")), _int(pe.get("targetPlayerId"))
        ark, rak = (e["homePlayers"], e["awayPlayers"]) if ev else (e["awayPlayers"], e["homePlayers"])
        if len(ark) > 11 or len(rak) > 11:
            sayac["yuva_fazla"] += 1
        ark, rak = _slotlar(ark, rak)
        oy = [(p, True) for p in ark] + [(p, False) for p in rak]
        xy = np.full((N_YUVA, 2), np.nan)
        var = np.zeros(N_YUVA, bool)
        arkadas, pasor_f, hedef_f, gor, kal = (np.zeros(N_YUVA, bool) for _ in range(5))
        gv = np.zeros(N_YUVA, np.int8)
        for i, (p, a) in enumerate(oy):
            yuva = i if a else 11 + (i - len(ark))
            if p.get("x") is None or p.get("y") is None:
                continue
            xy[yuva] = pff_metre(p["x"], p["y"], L, W)
            var[yuva], arkadas[yuva] = True, a
            pasor_f[yuva] = a and _int(p.get("playerId")) == pasor_id
            hedef_f[yuva] = a and _int(p.get("playerId")) == hedef_id and hedef_id != pasor_id
            gor[yuva] = p.get("visibility") == "VISIBLE"
            kal[yuva] = p.get("positionGroupType") == "GK"
            gv[yuva] = guven.get(p.get("confidence"), -1)
        if not pasor_f.any():
            sayac["pasor_yok"] += 1
            continue
        xy = hucum_saga(xy, sola)
        b = e.get("ball")
        b = b[0] if isinstance(b, list) and b else (b if isinstance(b, dict) else {})
        top = np.full(3, np.nan)
        if b.get("x") is not None and b.get("y") is not None:
            top[:2] = hucum_saga(pff_metre(b["x"], b["y"], L, W), sola)
            top[2] = np.nan if b.get("z") is None else b["z"]
        ip, ih = int(np.argmax(pasor_f)), (int(np.argmax(hedef_f)) if hedef_f.any() else -1)
        for k, v in (("period", g["period"]), ("t", e["eventTime"] - ofset[g["period"]]), ("olay_id", e["possessionEventId"]),
                     ("takim", 0 if ev else 1), ("pasor_id", pasor_id), ("hedef_id", hedef_id), ("pasor_xy", xy[ip]),
                     ("hedef_xy", xy[ih] if ih >= 0 else np.full(2, np.nan)), ("top_xyz", top),
                     ("top_gorunur", b.get("visibility") == "VISIBLE"), ("yukseklik", pe.get("ballHeightType") or ""),
                     ("govde", pe.get("bodyType") or ""), ("pas_turu", pe.get("crossType" if orta else "passType") or ""), ("etiket", et),
                     ("ortada", orta),
                     ("oyuncu_xy", xy), ("oyuncu_var", var), ("oyuncu_arkadas", arkadas), ("oyuncu_pasor", pasor_f),
                     ("oyuncu_hedef", hedef_f), ("oyuncu_gorunur", gor), ("oyuncu_kaleci", kal), ("oyuncu_guven", gv)):
            satir[k].append(v)
    n = len(satir["etiket"])
    sayac["orta"] = int(np.sum(satir["ortada"]))
    out = {k: np.array(v) for k, v in satir.items()}
    out["period"] = out["period"].astype(np.int8) if n else np.zeros(0, np.int8)
    out["mac_id"] = np.full(n, str(mac_id))
    out["sb_mac_id"] = np.full(n, -1, np.int64)
    out["sb_satir"] = np.full(n, -1, np.int64)
    out["eslesme_uzaklik"] = np.full(n, np.nan)
    sayac["acik_oyun_pas"] = n
    return out, sayac


# ---------------------------------------------------------------- StatsBomb
def sb_paslari(match_id: int, sb_takim_pff, kok: Path = statsbomb.KOK) -> tuple[dict, dict]:
    """Bir SB maçının açık oyun pasları (360 karesi olanlar). `sb_takim_pff`: SB 0 ev/1 dep → PFF takım indisi.
    Yuva sırası: takım arkadaşları (en çok 11) sonra rakipler (en çok 11); sıra kaynak sırasıdır."""
    d360 = statsbomb.yukle_360(match_id, kok)
    olaylar = json.loads((kok / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    kare = {o: i for i, o in enumerate(d360["olay_id"])}
    sinir = np.searchsorted(d360["nokta_kare"], np.arange(len(d360["t"]) + 1))
    mac = next(m for m in statsbomb.maclar(kok) if m["match_id"] == int(match_id))
    takim_no = {mac["ev_id"]: 0, mac["dep_id"]: 1}
    sayac = {"pas_toplam": 0, "duran_top": 0, "etiket_disi": 0, "kare_yok": 0, "uzatma_penalti": 0, "pasor_yok": 0,
             "yuva_fazla": 0, "ortadan": 0}
    satir = {k: [] for k in ("period", "t", "olay_id", "takim", "pasor_xy", "hedef_xy", "top_xyz", "yukseklik", "govde",
                             "pas_turu", "etiket", "ortada", "oyuncu_xy", "oyuncu_var", "oyuncu_arkadas",
                             "oyuncu_pasor", "oyuncu_kaleci")}
    for o in olaylar:
        if o["type"]["name"] != "Pass":
            continue
        sayac["pas_toplam"] += 1
        p = o["pass"]
        if o["period"] > 4:
            sayac["uzatma_penalti"] += 1
            continue
        if (p.get("type") or {}).get("name") not in SB_ACIK_OYUN:
            sayac["duran_top"] += 1
            continue
        et = etiket_sb((p.get("outcome") or {}).get("name"))
        if et < 0:
            sayac["etiket_disi"] += 1
            continue
        k = kare.get(o["id"])
        if k is None:
            sayac["kare_yok"] += 1
            continue
        s = slice(sinir[k], sinir[k + 1])
        arkadas, aktor = d360["takim_arkadasi"][s], d360["aktor"][s]
        xy_n, kal = d360["nokta_xy"][s], d360["kaleci"][s]
        if not aktor.any():
            sayac["pasor_yok"] += 1
            continue
        if (arkadas.sum() > 11) or ((~arkadas).sum() > 11):
            sayac["yuva_fazla"] += 1
        yuva = np.r_[np.arange(min(arkadas.sum(), 11)), 11 + np.arange(min((~arkadas).sum(), 11))]
        idx = np.r_[np.flatnonzero(arkadas)[:11], np.flatnonzero(~arkadas)[:11]]
        xy = np.full((N_YUVA, 2), np.nan)
        var, ark, pf, kk = (np.zeros(N_YUVA, bool) for _ in range(4))
        xy[yuva], var[yuva], ark[yuva], pf[yuva], kk[yuva] = xy_n[idx], True, arkadas[idx], aktor[idx], kal[idx]
        if not pf.any():
            sayac["pasor_yok"] += 1
            continue
        ort = bool(p.get("cross"))
        sayac["ortadan"] += ort
        for kk_, v in (("period", o["period"]), ("t", statsbomb._sure(o["timestamp"])), ("olay_id", o["id"]),
                       ("takim", sb_takim_pff[takim_no[o["team"]["id"]]]), ("pasor_xy", xy[int(np.argmax(pf))]),
                       ("hedef_xy", statsbomb.metreye(p["end_location"][:2])), ("top_xyz", np.full(3, np.nan)),
                       ("yukseklik", p["height"]["name"]), ("govde", (p.get("body_part") or {}).get("name", "")),
                       ("pas_turu", (p.get("type") or {}).get("name", "")), ("etiket", et), ("ortada", ort),
                       ("oyuncu_xy", xy), ("oyuncu_var", var), ("oyuncu_arkadas", ark), ("oyuncu_pasor", pf),
                       ("oyuncu_kaleci", kk)):
            satir[kk_].append(v)
    n = len(satir["etiket"])
    out = {k: np.array(v) for k, v in satir.items()}
    if n:
        out["period"] = out["period"].astype(np.int8)
    out["mac_id"] = np.full(n, int(match_id), dtype=np.int64)
    out["pff_mac_id"] = np.full(n, "", dtype="<U8")
    out["pff_satir"] = np.full(n, -1, np.int64)
    out["eslesme_uzaklik"] = np.full(n, np.nan)
    sayac["acik_oyun_pas"] = n
    return out, sayac


# ---------------------------------------------------------------- birleştirme
def birlestir(parcalar: list[dict]) -> dict:
    """Maç başına sözlükleri satır ekseninde birleştirir; satır indisleri (`sb_satir`/`pff_satir`) çağıran tarafından
    birleştirmeden ÖNCE değil, SONRA yazılmalıdır (bkz. `esle`)."""
    parcalar = [p for p in parcalar if len(p["etiket"])]
    return {k: np.concatenate([p[k] for p in parcalar]) for k in parcalar[0]}


def esle(pff_t: dict, sb_t: dict, esleme: list[dict], **kw) -> dict:
    """Birleşik PFF ve SB tablolarına eşleşme indislerini yazar (yerinde); dönüş: maç ve dönem başına δ + sayaç."""
    bilgi = {"delta": {}, "uzaklik": []}
    for m in esleme:
        ia = np.flatnonzero(pff_t["mac_id"] == str(m["pff_id"]))
        ib = np.flatnonzero(sb_t["mac_id"] == int(m["sb_id"]))
        pff_t["sb_mac_id"][ia] = m["sb_id"]
        sb_t["pff_mac_id"][ib] = str(m["pff_id"])
        if len(ia) == 0 or len(ib) == 0:
            continue
        i, j, d, delta = eslestir(pff_t["period"][ia], pff_t["t"][ia], pff_t["pasor_xy"][ia], pff_t["takim"][ia],
                                  sb_t["period"][ib], sb_t["t"][ib], sb_t["pasor_xy"][ib], sb_t["takim"][ib], **kw)
        pff_t["sb_satir"][ia[i]] = ib[j]
        sb_t["pff_satir"][ib[j]] = ia[i]
        pff_t["eslesme_uzaklik"][ia[i]] = sb_t["eslesme_uzaklik"][ib[j]] = d
        bilgi["delta"][m["pff_id"]] = delta
        bilgi["uzaklik"].append(d)
    bilgi["uzaklik"] = np.concatenate(bilgi["uzaklik"]) if bilgi["uzaklik"] else np.zeros(0)
    return bilgi


def kaydet(tablo: dict, ad: str, klasor: Path = KOK) -> Path:
    klasor.mkdir(parents=True, exist_ok=True)
    yol = klasor / f"{ad}.npz"
    np.savez_compressed(yol, **tablo)
    return yol


def yukle(ad: str, klasor: Path = KOK) -> dict:
    with np.load(klasor / f"{ad}.npz") as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- P2: görünürlük koşulları
def kadrajda(xy: np.ndarray, poligon: np.ndarray) -> np.ndarray:
    """xy [K,2] noktalarının (NaN → False) poligon [M,2] içinde olup olmadığı [K]; poligon <3 köşeliyse hepsi False."""
    xy = np.asarray(xy, float)
    ic = np.zeros(len(xy), bool)
    ok = ~np.isnan(xy).any(1)
    if len(poligon) >= 3 and ok.any():
        ic[ok] = _Yol(np.asarray(poligon, float)).contains_points(xy[ok])
    return ic


def sb_poligonlari(sb_t: dict, satirlar: np.ndarray) -> list:
    """SB satırlarının 360 karesindeki `visible_area` poligonları (pasör takımı bakışı, hücum +x, metre; satır başına [M,2])."""
    cikti = {}
    for mid in np.unique(sb_t["mac_id"][satirlar]):
        d = statsbomb.yukle_360(int(mid))
        kare = {o: i for i, o in enumerate(d["olay_id"])}
        for r in satirlar[sb_t["mac_id"][satirlar] == mid]:
            k = kare[sb_t["olay_id"][r]]
            cikti[r] = d["poligon_xy"][d["poligon_bas"][k]:d["poligon_bas"][k + 1]]
    return [cikti[r] for r in satirlar]


def pff_sb_kayma(pff_t: dict, sb_t: dict, i: np.ndarray, en_az: int = 10, azami_uzaklik: float = 6.0) -> np.ndarray:
    """Eşleşen PFF satırları i için PFF → SB konum kayması [len(i),2], pasör-hedef normalize çerçevede.
    Kayma mutlak çerçevede sabit (y ≈ +1,5 m) olduğundan normalize çerçevede işareti hücum yönüyle döner; bu yüzden
    (maç, dönem, takım) başına VISIBLE pasörlerin (SB − PFF) medyanı alınır (≥ en_az satır; yoksa 0)."""
    j = pff_t["sb_satir"][i]
    fark = sb_t["pasor_xy"][j] - pff_t["pasor_xy"][i]
    gor = pff_t["oyuncu_gorunur"][i][np.arange(len(i)), pff_t["oyuncu_pasor"][i].argmax(1)]
    iyi = gor & (pff_t["eslesme_uzaklik"][i] <= azami_uzaklik)
    anahtar = np.char.add(np.char.add(pff_t["mac_id"][i].astype(str), "_"), np.char.add(pff_t["period"][i].astype(str), pff_t["takim"][i].astype(str)))
    kayma = np.zeros((len(i), 2))
    for a in np.unique(anahtar):
        g = anahtar == a
        if (g & iyi).sum() >= en_az:
            kayma[g] = np.median(fark[g & iyi], 0)
    return kayma


def gorunurluk_kosullari(pff_t: dict, sb_t: dict, i: np.ndarray, poligonlar: list, kayma: np.ndarray) -> dict:
    """P2 koşul tabloları: aynı eşleşen satır kümesi i (PFF satır indisleri, `sb_satir` ≥ 0 ve hedef var) için
    {ad: (tablo, kaynak, hedefsiz)}; hepsinde `etiket` PFF etiketi, `pff_satir` = i. Eksik oyuncu = `oyuncu_var` False
    (xy NaN); pasör ve hedef oyuncu hiçbir koşulda atılmaz."""
    j = pff_t["sb_satir"][i]
    dp = {k: v[i].copy() for k, v in pff_t.items()}
    ds = {k: v[j].copy() for k, v in sb_t.items()}
    dp["pff_satir"] = np.asarray(i)
    ds["etiket"] = dp["etiket"].copy()
    ozel = dp["oyuncu_pasor"] | dp["oyuncu_hedef"]

    def ele(tut):
        d = {k: v.copy() for k, v in dp.items()}
        d["oyuncu_var"] = dp["oyuncu_var"] & (tut | ozel)
        d["oyuncu_xy"] = np.where(d["oyuncu_var"][..., None], dp["oyuncu_xy"], np.nan)
        return d
    ic = np.stack([kadrajda(dp["oyuncu_xy"][r] + kayma[r], poligonlar[r]) for r in range(len(i))])
    sbh = {k: v.copy() for k, v in ds.items()}
    sbh["hedef_xy"] = dp["hedef_xy"].copy()
    return {"pff_tam": (dp, "pff", False), "pff_kadraj": (ele(ic), "pff", False), "pff_gorunur": (ele(dp["oyuncu_gorunur"]), "pff", False),
            "sb_hedefsiz": (ds, "sb", True), "sb_pffhedef": (sbh, "sb", False)}
