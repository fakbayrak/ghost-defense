"""Temas kuralının (topa sahip hücumcular) DFL olaylarıyla tutarlılığı (plan 2026-12-10-tepki-veren-hucum.md, adım 1).

Yalnız kontrol (CPU): olay–iz eşlemesi hatta girmez. Çift = (olay, pencere), olay oyuncusunun pencerede HÜCUM yuvasında
olduğu çiftler; oran = oyuncunun pencerenin sabit kümesinde olduğu çiftlerin payı. Katı: pencere olay karesini içerir;
tolerans: pencere olay anı ±0,5 s ile kesişir. DUEL (TacklingGame) ana orana katılmaz, ayrı sütun.
Ayrıca olay anı oyuncu–top uzaklığı ve zaman kayması tanısı, R 1,5 K 3'te kaçan 10 pas.

    .venv/Scripts/python scripts/top_sahibi_olay_kontrol.py --mac J03WMX
"""
import argparse
import itertools

import numpy as np
from kloppy import sportec
from kloppy.domain import EventType

from ghostdef.data import idsse
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.ortak_format import N_TAKIM
from ghostdef.data.pencere import GELECEK, GECMIS, VERI_KOK, pencere_indeksleri, top_sahibi_hesapla
from ghostdef.data.sablon import Sablon, yuva_haritasi

TURLER = {EventType.PASS, EventType.SHOT, EventType.RECOVERY, EventType.INTERCEPTION, EventType.CLEARANCE,
          EventType.TAKE_ON}
AYRI = {EventType.DUEL, EventType.GENERIC}   # kloppy TacklingGame/OtherBallAction'ı GENERIC yapıyor; ana orana girmez
TOL = 5   # kare (0,5 s)


def yuzdelik(x, ad):
    x = np.asarray(x, float)
    print(f"  {ad}: n {len(x)} | " + " ".join(f"p{q} {np.percentile(x, q):.2f}" for q in (50, 75, 90, 95)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mac", default="J03WMX")
    a = p.parse_args()
    kat = next(k for k in mac_disari_katlar(idsse.MACLAR) if k["test"][0] == a.mac)
    sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
    d = dict(np.load(VERI_KOK / "idsse" / f"{a.mac}.npz"))
    seg = d["segment_id"]
    pos, mask, _, _ = sab.yeniden_sirala(d["pos"], d["mask"], d["rol"], seg, d["gorunur"] & d["mask"])
    harita = yuva_haritasi(d["pos"], d["mask"], d["rol"], seg, 0, sab.hucum)[seg]
    oyuncu = np.where(harita >= 0, d["seg_oyuncu"][seg[:, None], np.maximum(harita, 0)], -1)   # [N,11]
    kimlik = {str(k): i for i, k in enumerate(d["oyuncu_id"])}
    # kare başına oyuncu–top uzaklığı [N,11] (geçersiz = inf)
    dist = np.linalg.norm(pos[:, :N_TAKIM] - pos[:, 22:23], axis=-1)
    dist = np.where(mask[:, :N_TAKIM] & mask[:, 22:23], dist, np.inf)
    en_yakin = dist.argmin(1)

    L = GECMIS + GELECEK
    baslar = pencere_indeksleri(seg, L, 5)
    k = baslar[:, None] + np.arange(L)
    hucum, top, m = pos[k][:, :, :N_TAKIM], pos[k][:, :, 22], mask[k]
    dos = idsse.dosyalar(a.mac)
    ev = sportec.load_event(event_data=str(dos["event"]), meta_data=str(dos["meta"]), coordinates="sportec")
    anahtar = {(int(pp), round(float(t), 1)): i for i, (pp, t) in enumerate(zip(d["period"], d["t"]))}
    olaylar, atlanan = [], 0   # (kare, oyuncu, tür)
    for e in ev.events:
        if e.player is None or (e.event_type not in TURLER and e.event_type not in AYRI):
            continue
        fi = anahtar.get((e.period.id, round(e.timestamp.total_seconds(), 1)))
        oy = kimlik.get(e.player.player_id, -2)
        if fi is None or oy < 0:
            atlanan += 1
            continue
        olaylar.append((fi, oy, e.event_type.name))
    from collections import Counter
    print("olay türü sayıları (kloppy):", dict(Counter(e.event_type.name for e in ev.events if e.player is not None)))
    print(f"{a.mac}: {len(baslar)} pencere, {len(olaylar)} oyunculu olay (kare/oyuncu eşleşmeyen {atlanan})")

    # ---- 1. olay anı uzaklık ve zaman kayması (ana türler; olay oyuncusu hücum yuvasında)
    d0, yakin, dmin, kayma = [], [], [], []
    ge = []   # geniş pencere (±3 s) tanısı: kayma ±0,5 s kenarına yapışıyor mu?
    for fi, oy, tur in olaylar:
        s = np.flatnonzero(oyuncu[fi] == oy)
        if tur in ("DUEL", "GENERIC") or not len(s):
            continue
        s = s[0]
        fr = np.arange(max(fi - TOL, 0), min(fi + TOL + 1, len(seg)))
        fr = fr[(seg[fr] == seg[fi]) & (oyuncu[fr, s] == oy)]
        dd = dist[fr, s]
        g = np.arange(max(fi - 6 * TOL, 0), min(fi + 6 * TOL + 1, len(seg)))
        g = g[(seg[g] == seg[fi]) & (oyuncu[g, s] == oy)]
        ge.append(((g[dist[g, s].argmin()] - fi) / 10, dist[g, s].min()))
        d0.append(dist[fi, s]); yakin.append(en_yakin[fi] == s); dmin.append(dd.min()); kayma.append((fr[dd.argmin()] - fi) / 10)
    print(f"\n1. Olay anı (ana türler, oyuncu hücumda; n {len(d0)}); olay anında topa en yakın hücumcu = olay oyuncusu: "
          f"{np.mean(yakin):.3f}")
    yuzdelik(d0, "olay anı oyuncu–top uzaklığı (m)")
    yuzdelik(dmin, "±0,5 s içinde en küçük uzaklık (m)")
    yuzdelik(np.abs(kayma), "|kayma| (s; en küçük uzaklıklı kare − olay anı)")
    print(f"  kayma işareti: ort {np.mean(kayma):+.2f} s, medyan {np.median(kayma):+.2f} s; kaymasız (0) pay {np.mean(np.array(kayma) == 0):.2f}")

    ge = np.array(ge)
    print(f"  GENİŞ ±3 s: en küçük uzaklık p50 {np.percentile(ge[:, 1], 50):.2f} p90 {np.percentile(ge[:, 1], 90):.2f} m | "
          f"kayma (s) p10/p25/p50/p75/p90 " + "/".join(f"{np.percentile(ge[:, 0], q):+.1f}" for q in (10, 25, 50, 75, 90)))

    # ---- 2. ızgara
    def ciftler(tolerans):   # True: olaydan 2 s önce … 0,5 s sonra (olay zamanı temastan ~1 s geç)
        c = []
        for fi, oy, tur in olaylar:
            lo, hi = (fi - 4 * TOL, fi + TOL) if tolerans else (fi, fi)
            for w in np.flatnonzero((baslar <= hi) & (lo < baslar + L)):
                if (oyuncu[baslar[w]] == oy).any():
                    c.append((oy, w, tur))
        return c
    def duzelt(fi, oy):   # olay zamanı yerine ±3 s'de oyuncunun topa en yakın olduğu kare
        sl = np.flatnonzero(oyuncu[fi] == oy)
        if not len(sl):
            return fi
        g = np.arange(max(fi - 30, 0), min(fi + 31, len(seg)))
        g = g[(seg[g] == seg[fi]) & (oyuncu[g, sl[0]] == oy)]
        return g[dist[g, sl[0]].argmin()]
    cift = {t: ciftler(t) for t in (False, True)}
    olaylar_ham = olaylar
    olaylar = [(duzelt(fi, oy), oy, tur) for fi, oy, tur in olaylar_ham]
    cift["duz"] = ciftler(False)
    olaylar = olaylar_ham
    print("\n2. Izgara: oran (ana türler | DUEL+GENERIC ayrı), pencere başına sabit, %0 pencere")
    print("  R    K | katı ana        DUEL    | −2/+0,5 s ana    DUEL    | düzeltilmiş kare ana  DUEL | sabit  %0")
    for R, K in itertools.product((1.5, 2.0, 2.5, 3.0), (1, 2, 3)):
        sahip = top_sahibi_hesapla(hucum, top[..., :2], m, R, K)
        o = []
        for t in (False, True, "duz"):
            for duel in (False, True):
                v = [bool(sahip[w][oyuncu[baslar[w]] == oy].any()) for oy, w, tur in cift[t] if (tur in ("DUEL", "GENERIC")) == duel]
                o.append(f"{np.mean(v):.3f} ({len(v)})")
        print(f"  {R:.1f}  {K} | {o[0]:<14}{o[1]:<14}| {o[2]:<14}{o[3]:<14}| {o[4]:<14}{o[5]:<14}| {sahip.sum(1).mean():.2f}  {100 * (sahip.sum(1) == 0).mean():.1f}")

    # ---- 3. kaçan pas örneği (R 1,5 K 3, katı)
    sahip = top_sahibi_hesapla(hucum, top[..., :2], m, 1.5, 3)
    kacan = sorted({(fi, oy) for fi, oy, tur in olaylar if tur == "PASS" and any(
        not sahip[w][oyuncu[baslar[w]] == oy].any() for w in np.flatnonzero((baslar <= fi) & (fi < baslar + L))
        if (oyuncu[baslar[w]] == oy).any())})
    rng = np.random.default_rng(0)
    print(f"\n3. R 1,5 K 3'te kaçan pas (en az bir pencerede kaçıran) {len(kacan)} olay; rastgele 10:")
    print("  kare   oyuncu→d(olay) | temas karesi(±0,5 s, en yakın&≤1,5) | topa en yakın hücumcu (d)")
    for i in rng.choice(len(kacan), min(10, len(kacan)), replace=False):
        fi, oy = kacan[i]
        s = np.flatnonzero(oyuncu[fi] == oy)[0]
        fr = np.arange(max(fi - TOL, 0), min(fi + TOL + 1, len(seg)))
        fr = fr[seg[fr] == seg[fi]]
        tm = int(sum((en_yakin[f] == s) and dist[f, s] <= 1.5 for f in fr))
        yk = en_yakin[fi]
        print(f"  {fi:6d} {oy:4d}→{dist[fi, s]:5.2f} m | {tm:2d}/{len(fr)} | " + (
            "kendisi" if yk == s else f"slot {yk} oyuncu {oyuncu[fi, yk]} ({dist[fi, yk]:.2f} m)"))


if __name__ == "__main__":
    main()
