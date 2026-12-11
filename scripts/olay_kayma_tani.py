"""Olay zaman kayması tanısı (geçici betik): ham XML zamanları vs kloppy vs iz kareleri."""
import re, sys
import numpy as np
import xml.etree.ElementTree as ET
from datetime import datetime
from kloppy import sportec
from ghostdef.data import idsse
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.pencere import VERI_KOK
from ghostdef.data.sablon import Sablon, yuva_haritasi
from ghostdef.data.ortak_format import N_TAKIM

mac = "J03WMX"
dos = idsse.dosyalar(mac)
P = lambda s: datetime.fromisoformat(s).timestamp()
# ham iz: dönem başı mutlak zaman (ilk Frame T) ve top FrameSet
tr = ET.parse(dos["tracking"]).getroot()
bas = {}
for fs in tr.iter("FrameSet"):
    sec = fs.get("GameSection")
    ilk = fs.find("Frame")
    if ilk is not None:
        bas[sec] = min(bas.get(sec, 1e18), P(ilk.get("T")))
print("ham dönem başı (ilk kare T, UTC):", {k: datetime.fromtimestamp(v).isoformat() for k, v in bas.items()})
print("meta:", [ (e.tag, e.attrib) for e in ET.parse(dos["meta"]).getroot().iter() if "Start" in str(e.attrib) or e.tag=="General"][:2])
ev = ET.parse(dos["event"]).getroot()
ham = {e.get("EventId"): P(e.get("EventTime")) for e in ev.iter("Event")}
kl = sportec.load_event(event_data=str(dos["event"]), meta_data=str(dos["meta"]), coordinates="sportec")
fark = []
for e in kl.events:
    if e.event_id in ham and e.period.id == 1:
        fark.append(e.timestamp.total_seconds() - (ham[e.event_id] - bas["firstHalf"]))
print("kloppy ts − (ham mutlak − ilk iz karesi), dönem 1: n", len(fark), "medyan %.3f min %.3f max %.3f" % (np.median(fark), min(fark), max(fark)))
print("kloppy dönem başı:", [(p.id, p.start_timestamp) for p in kl.metadata.periods])

# --- kayma dağılımı: ham zaman eşlemesi vs kloppy eşlemesi
kat = next(k for k in mac_disari_katlar(idsse.MACLAR) if k["test"][0] == mac)
sab = Sablon.ogren(kat["egitim"], VERI_KOK / "idsse")
d = dict(np.load(VERI_KOK / "idsse" / f"{mac}.npz")); seg = d["segment_id"]
pos, mask, _, _ = sab.yeniden_sirala(d["pos"], d["mask"], d["rol"], seg, d["gorunur"] & d["mask"])
harita = yuva_haritasi(d["pos"], d["mask"], d["rol"], seg, 0, sab.hucum)[seg]
oyuncu = np.where(harita >= 0, d["seg_oyuncu"][seg[:, None], np.maximum(harita, 0)], -1)
kimlik = {str(k): i for i, k in enumerate(d["oyuncu_id"])}
dist = np.linalg.norm(pos[:, :N_TAKIM] - pos[:, 22:23], axis=-1)
dist = np.where(mask[:, :N_TAKIM] & mask[:, 22:23], dist, np.inf)
anahtar = {(int(p), round(float(t), 1)): i for i, (p, t) in enumerate(zip(d["period"], d["t"]))}
sec = {1: "firstHalf", 2: "secondHalf"}
sat = []
for e in kl.events:
    if e.player is None or e.event_id not in ham or e.period.id not in sec:
        continue
    oy = kimlik.get(e.player.player_id, -2)
    if oy < 0: continue
    for mod, t in (("kloppy", e.timestamp.total_seconds()), ("ham", ham[e.event_id] - bas[sec[e.period.id]])):
        fi = anahtar.get((e.period.id, round(t, 1)))
        if fi is None: continue
        s = np.flatnonzero(oyuncu[fi] == oy)
        if not len(s): continue
        g = np.arange(max(fi - 30, 0), min(fi + 31, len(seg)))
        g = g[(seg[g] == seg[fi]) & (oyuncu[g, s[0]] == oy)]
        sat.append((mod, e.period.id, e.event_type.name, t, (g[dist[g, s[0]].argmin()] - fi) / 10, dist[g, s[0]].min()))
import collections
def ozet(f, ad):
    k = np.array([r[4] for r in f]); m = np.array([r[5] for r in f])
    print(f"  {ad:28s} n {len(k):4d} kayma p10/25/50/75/90 " + "/".join(f"{np.percentile(k, q):+.1f}" for q in (10, 25, 50, 75, 90))
          + f" | min-uzaklık p50 {np.median(m):.2f}")
for mod in ("kloppy", "ham"):
    f = [r for r in sat if r[0] == mod]
    print(mod); ozet(f, "tümü")
    for p in (1, 2): ozet([r for r in f if r[1] == p], f"dönem {p}")
    ts = [r[3] for r in f if r[1] == 1]; q = np.percentile(ts, [33, 67])
    for ad, lo, hi in (("dönem1 ilk 1/3", 0, q[0]), ("dönem1 orta", q[0], q[1]), ("dönem1 son 1/3", q[1], 1e9)):
        ozet([r for r in f if r[1] == 1 and lo <= r[3] < hi], ad)
    for tur in ("PASS", "SHOT", "RECOVERY", "GENERIC"):
        ozet([r for r in f if r[2] == tur], tur)

print("\nSon temas karesi (dist<=1,5 m, ±3 s'de olay karesine en yakın temas bloğunun SONU) — olay − son temas (s):")
for mod in ("kloppy", "ham"):
    lag, dolu = [], 0
    for e in kl.events:
        if e.event_type.name != "PASS" or e.player is None or e.event_id not in ham or e.period.id not in sec: continue
        oy = kimlik.get(e.player.player_id, -2)
        t = e.timestamp.total_seconds() if mod == "kloppy" else ham[e.event_id] - bas[sec[e.period.id]]
        fi = anahtar.get((e.period.id, round(t, 1)))
        if fi is None or oy < 0: continue
        s = np.flatnonzero(oyuncu[fi] == oy)
        if not len(s): continue
        g = np.arange(max(fi - 30, 0), min(fi + 31, len(seg)))
        g = g[(seg[g] == seg[fi]) & (oyuncu[g, s[0]] == oy)]
        tm = g[dist[g, s[0]] <= 1.5]
        if not len(tm): dolu += 1; continue
        # olay karesine en yakın temas karesinin ait olduğu blok sonu
        c = tm[np.abs(tm - fi).argmin()]
        while c + 1 in set(tm): c += 1
        lag.append((fi - c) / 10)
    lag = np.array(lag)
    print(f"  {mod}: n {len(lag)} (±3 s'de temas yok {dolu}) olay−son temas p10/25/50/75/90 " + "/".join(f"{np.percentile(lag, q):+.1f}" for q in (10, 25, 50, 75, 90)))
