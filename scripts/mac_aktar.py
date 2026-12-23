"""Maç modu (web3d/mac.html) için tam maçı mutlak saha çerçevesinde dışa aktarır: outputs/mac3d/<maç>.json + .bin.

Kullanım:
    .venv/Scripts/python scripts/mac_aktar.py J03WOH [J03WMX ...] [--model d3_v] [--cihaz cuda|cpu] [--tohum 0] [--kenar 5]
İşlenmiş npz (data/processed/idsse) her segmentte hücum +x olacak şekilde 180° döndürülmüştür (ortak_format.ortak_formata);
burada hücum yönü ham veriden yeniden hesaplanıp (ev_saga_hucum) dönüş geri alınır. Hayalet (d3_v, kurulum A, tek örnek, sabit tohum;
sahne3d_aktar.modelden ile aynı çağrı) işlenmiş çerçevede üretilir, sonra aynı segment dönüşüyle mutlağa çevrilir.
Şema: meta JSON + Float32 little-endian ikili alanlar (meta["ikili"][alan] = {ofset (bayt), sekil}):
  t [n] (period içi saniye), period [n], xy [n,P,2], top [n,3], hayalet [n,P,2] (yalnız o segmentte savunan oyuncu; geri kalan NaN;
  segment ilk/son `kenar` karesi NaN). xy: NaN = sahada değil / maskeli. Oyuncu P sırası meta["oyuncular"].
Şema v2 (surum 2): zaman çizgisi TAM maç (ölü toplar dahil, ham IDSSE 10 Hz, mutlak koordinat); n = tüm kare. Ek alanlar:
  canli [n] (1 = kare işlenmiş npz'deki canlı bir segmentte; xy/top/hayalet bu karelerde v1 ile aynı), hayalet_hucum [n,P,2]
  (r1b ortak model + saha izdüşümü, yalnız o karede ÜRETİLEN hücumcu; topa sahip/ölü top/savunan NaN). Ölü karede hayalet yok.
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))

from ghostdef.data.ortak_format import dondur_180  # noqa: E402


def segment_donusu(d: dict, yon: dict) -> np.ndarray:
    """[S] bool: işlenmiş veride o segment 180° döndürülmüş mü (ortak_formata ile aynı karar)."""
    per = np.zeros(len(d["seg_hucum_takim"]), dtype=int)
    per[d["segment_id"]] = d["period"]
    return np.array([yon[int(p)] != (int(h) == 0) for p, h in zip(per, d["seg_hucum_takim"])])


def geri_dondur(a: np.ndarray, segment_id: np.ndarray, donen: np.ndarray) -> np.ndarray:
    """a [N,...,2] işlenmiş çerçeve → mutlak: döndürülmüş segmentlerin kareleri 180° geri döner."""
    out = a.copy()
    m = donen[segment_id]
    out[m] = dondur_180(a[m])
    return out


def hayalet_yerlestir(d: dict, hayalet: dict, donen: np.ndarray, pmap: dict, slot0: int) -> np.ndarray:
    """{segment: [n_seg,11,2] işlenmiş çerçeve, yuva slot0..slot0+10} → [n,P,2] mutlak, oyuncu-merkezli (geri kalan NaN)."""
    seg, so = d["segment_id"], d["seg_oyuncu"]
    hay = np.full((len(seg), len(pmap), 2), np.nan, np.float32)
    for s, hs in hayalet.items():
        k = np.flatnonzero(seg == s)
        h = geri_dondur(hs, np.zeros(len(k), int), donen[s:s + 1])
        for i in range(11):
            if so[s, slot0 + i] >= 0:
                hay[k, pmap[int(so[s, slot0 + i])]] = h[:, i]
    return hay


def mutlak_oyuncu_dizileri(d: dict, pos: np.ndarray, donen: np.ndarray, hayalet: dict | None):
    """Yuva sırasındaki d (seg_oyuncu yuva sırasında) → oyuncu-merkezli (xy [n,P,2], top [n,3], hayalet [n,P,2], oyuncu indisleri).
    `hayalet`: {segment: [n_seg,11,2] işlenmiş çerçevede, savunma yuvaları} ya da None."""
    seg, so, mask = d["segment_id"], d["seg_oyuncu"], d["mask"]
    oy = np.unique(so[so >= 0])
    pmap = {int(g): i for i, g in enumerate(oy)}
    n = len(seg)
    xy = np.full((n, len(oy), 2), np.nan, np.float32)
    ab = geri_dondur(pos, seg, donen)
    for s in range(len(so)):
        k = np.flatnonzero(seg == s)
        for j in range(22):
            if so[s, j] < 0:
                continue
            pi = pmap[int(so[s, j])]
            xy[k, pi] = np.where(mask[k, j, None], ab[k, j], np.nan)
    hay = hayalet_yerlestir(d, hayalet, donen, pmap, 11) if hayalet is not None else np.full_like(xy, np.nan)
    top = np.c_[np.where(mask[:, 22, None], ab[:, 22], np.nan), np.where(mask[:, 22], d["top_z"], np.nan)].astype(np.float32)
    return xy, top, hay, oy


def zaman_yerlestir(tam_period, tam_t, per, t, hz: float):
    """Segment kareleri (per, t) → tam zaman çizgisi indisleri (aynı period'da en yakın zaman). (idx, en büyük |Δt| s).
    Eşleşmeyen/çakışan kare varsa AssertionError (tolerans yarım kare)."""
    idx, fark = np.empty(len(t), int), 0.0
    for p in np.unique(per):
        k, kt = np.flatnonzero(per == p), np.flatnonzero(tam_period == p)
        ts = tam_t[kt]
        j = np.clip(np.searchsorted(ts, t[k]), 1, len(ts) - 1)
        j = np.where(np.abs(ts[j - 1] - t[k]) <= np.abs(ts[j] - t[k]), j - 1, j)
        idx[k] = kt[j]
        fark = max(fark, float(np.abs(ts[j] - t[k]).max()))
    assert fark < 0.5 / hz, f"zaman eşleşme farkı {fark:.4f} s"
    assert len(np.unique(idx)) == len(idx), "segment kareleri çakışıyor"
    return idx, fark


def tam_cizgi(n: int, idx: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Canlı kare dizisi a [m,...] → [n,...] (idx dışı NaN)."""
    out = np.full((n,) + a.shape[1:], np.nan, np.float32)
    out[idx] = a
    return out


def hucum_hayaleti(h: np.ndarray, uret: np.ndarray, kenar: int) -> np.ndarray | None:
    """Ortak modelin hücum çıktısı h [n,11,2] + uretilen [n,11] → yalnız üretilen hücumcu, geri kalanı NaN; uçlardan `kenar` kare NaN.
    50 kareden kısa segmentte (5 s pencere yok) None."""
    if len(h) < 50:
        return None
    out = np.where(uret[..., None], h, np.nan).astype(np.float32)
    out[:kenar] = np.nan
    out[len(out) - kenar:] = np.nan
    return out


def hayaletler_hucum(d: dict, m, kenar: int, tohum: int):
    """Segment başına r1b hücum hayaleti (tepki_aktar ile aynı çağrı: ortak=True, saha izdüşümü açık); d, r1b modelinin şablon sırasında."""
    import torch
    from hayalet_harita import hayalet_uret
    assert getattr(m, "ortak", False), "ortak model değil"
    m.saha_izdusum = True
    cikis = {}
    for s in range(len(d["seg_oyuncu"])):
        k = d["segment_id"] == s
        if k.sum() < 50:
            continue
        torch.manual_seed(tohum)
        h, uret = hayalet_uret(m, d["pos"][k].astype(np.float32), d["mask"][k], d["gorunur"][k], d["top_z"][k].astype(np.float32),
                               ortak=True, ortalama=False, tohum=tohum)
        cikis[s] = hucum_hayaleti(h[:, :11], uret[:, :11], kenar)
    return cikis


def meta_xml(mac: str):
    """({player_id: forma no}, [ev adı, deplasman adı]) ham IDSSE meta XML'inden; yoksa ({}, None)."""
    try:
        yol = next((KOK / "data" / "raw" / "idsse").glob(f"DFL_02_01*DFL-MAT-{mac}.xml"))
    except StopIteration:
        return {}, None
    kok = ET.parse(yol).getroot()
    adlar = {t.get("Role"): t.get("TeamName") for t in kok.iter("Team")}
    return ({p.get("PersonId"): p.get("ShirtNumber") for p in kok.iter("Player")}, [adlar.get("home"), adlar.get("guest")])


def hayaletler(d: dict, m, kenar: int, tohum: int):
    """Segment başına d3_v hayaleti (sahne3d_aktar.modelden ile aynı çağrı), uç `kenar` kare NaN; <5 s segment atlanır (NaN)."""
    import torch
    from hayalet_harita import L, hayalet_uret
    cikis = {}
    for s in range(len(d["seg_oyuncu"])):
        k = d["segment_id"] == s
        if k.sum() < L:  # 5 s'den kısa segmentte pencere yok: hayalet üretilmez (NaN)
            continue
        torch.manual_seed(tohum)
        h = hayalet_uret(m, d["pos"][k].astype(np.float32), d["mask"][k], d["gorunur"][k], d["top_z"][k].astype(np.float32),
                         ortak=False, ortalama=False, tohum=tohum)
        h = h.astype(np.float32)
        h[:kenar] = np.nan
        h[len(h) - kenar:] = np.nan
        cikis[s] = h
    return cikis


def aktar(mac: str, model: str, cihaz: str, tohum: int, kenar: int, hucum_model: str = "r1b_df_l0.04") -> Path:
    from hayalet_harita import yukle_mac
    from ghostdef.data import idsse
    from ghostdef.data.ortak_format import ev_saga_hucum, yeniden_ornekle
    t0 = time.time()
    modeller = KOK / "outputs" / "modeller" / "ayar"
    m, d = yukle_mac(mac, modeller / model / f"t{tohum}" / "A" / f"{mac}.pt", cihaz)
    m2, d2 = yukle_mac(mac, modeller / hucum_model / f"t{tohum}" / "A" / f"{mac}.pt", cihaz)
    ham = idsse.yukle(mac)
    yon = ev_saga_hucum(ham)
    tam = yeniden_ornekle(ham, 10.0)
    assert float(d["hz"]) == 10.0
    donen = segment_donusu(d, yon)
    h = hayaletler(d, m, kenar, tohum)
    xy, top, hay, oy = mutlak_oyuncu_dizileri(d, d["pos"], donen, h)
    pmap = {int(g): i for i, g in enumerate(oy)}
    hh = hayalet_yerlestir(d2, {s: v for s, v in hayaletler_hucum(d2, m2, kenar, tohum).items() if v is not None}, donen, pmap, 0)

    seg, per = d["segment_id"], d["period"]
    n = len(tam.t)
    idx, fark = zaman_yerlestir(tam.period, tam.t, per, d["t"], 10.0)
    canli = np.zeros(n, np.float32)
    canli[idx] = 1
    # oyuncu listesi: v1 sırası (npz'de görünenler) + yalnız ölü toplarda görünenler (ham oyuncu eksenine göre)
    olu = canli == 0
    ekstra = [g for g in np.flatnonzero(np.isfinite(tam.xy[olu][..., 0]).any(0)) if int(g) not in pmap]
    tum = np.array(list(oy) + [int(g) for g in ekstra])
    # ham eksen = npz oyuncu ekseni (ortak_formata aynı HamMac'ten)
    assert [str(i) for i in d["oyuncu_id"]] == [str(i) for i in tam.oyuncu_id]
    P = len(tum)
    pad = lambda a: np.concatenate([a, np.full((len(a), P - a.shape[1], 2), np.nan, np.float32)], 1)
    XY = tam.xy[:, tum].astype(np.float32).copy()
    XY[idx] = pad(xy)                       # canlı kareler npz'den (v1 ile aynı), ölü kareler ham veriden
    TOP = tam.top.astype(np.float32).copy()
    TOP[idx] = top
    HAY, HH = tam_cizgi(n, idx, pad(hay)), tam_cizgi(n, idx, pad(hh))
    ids = d["oyuncu_id"][tum]
    forma, adlar = meta_xml(mac)
    segmentler = []
    for s in range(len(d["seg_oyuncu"])):
        k = idx[seg == s]
        assert len(k) == k[-1] - k[0] + 1, f"segment {s} tam çizgide bitişik değil"
        segmentler.append({"no": s, "bas": int(k[0]), "son": int(k[-1]) + 1, "period": int(per[seg == s][0]),
                           "savunan": int(1 - d["seg_hucum_takim"][s])})
    alanlar = {"t": tam.t, "period": tam.period, "xy": XY, "top": TOP, "hayalet": HAY, "canli": canli, "hayalet_hucum": HH}
    ikili, ofset, bloklar = {}, 0, []
    for a, v in alanlar.items():
        v = np.ascontiguousarray(v, dtype="<f4")
        ikili[a] = {"ofset": ofset, "sekil": list(v.shape)}
        ofset += v.nbytes
        bloklar.append(v.tobytes())
    meta = {
        "surum": 2, "mac": mac, "hz": float(d["hz"]), "saha": [105, 68], "n": n, "t_birim": "s (period içi)",
        "takimlar": [{"takim": i, "ad": (adlar[i] if adlar and adlar[i] else ("Ev", "Deplasman")[i])} for i in (0, 1)],
        "oyuncular": [{"id": str(ids[i]), "takim": int(d["oyuncu_takim"][tum[i]]), "rol": str(d["oyuncu_rol"][tum[i]]),
                       "no": int(forma[ids[i]]) if forma.get(ids[i], "").isdigit() else None} for i in range(P)],
        "segmentler": segmentler, "ikili": ikili,
    }
    cikis = KOK / "outputs" / "mac3d"
    cikis.mkdir(parents=True, exist_ok=True)
    (cikis / f"{mac}.bin").write_bytes(b"".join(bloklar))
    (cikis / f"{mac}.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{mac}: P={P} (+{len(ekstra)} ölü top) n={n} canlı={int(canli.sum())} ({canli.mean():.1%}) segment={len(segmentler)} "
          f"zaman farkı={fark:.2g} s bin={ofset / 1e6:.1f} MB süre={time.time() - t0:.0f} s")
    return cikis / f"{mac}.json"


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("mac", nargs="+")
    ap.add_argument("--model", default="d3_v")
    ap.add_argument("--hucum-model", default="r1b_df_l0.04")
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--kenar", type=int, default=5)
    a = ap.parse_args()
    for mac in a.mac:
        aktar(mac, a.model, a.cihaz, a.tohum, a.kenar, a.hucum_model)


if __name__ == "__main__":
    from ghostdef.egitim import betik_calistir
    betik_calistir(main)
