"""Pas simülasyonu dışa aktarımı (web3d/pas_sim.html): PFF'den kısa anlar + her karede "topu tutandan her arkadaşa pas ihtimali".

Pas modeli pas anı anlık görüntüsüyle eğitildi; pas atılmayan karelerde ihtimal "o arkadaşa ŞİMDİ pas atılsa" varsayımıdır.
Her an, o maçı eğitimde görmemiş kat modeliyle (outputs/modeller/pas/kat{k}.pt) hesaplanır. Hayalet = TİPİK savunma:
gerçek pas anı için P3'ün hesapladığı "tipik savunmayla" ihtimali (sonuc.npz) etikete eklenir.
Çıktı: outputs/pas_demo/sim_<n>.json + sim_liste.json. Kullanım: .venv/Scripts/python scripts/pas_sim_aktar.py
"""
import json
import sys

import numpy as np

import pas_hayalet as P
from ghostdef.data import pas_hayalet as ph
from ghostdef.data.sablon import Sablon
from ghostdef.modeller import pas as pm

sys.stdout.reconfigure(encoding="utf-8")
KOK = P.KOK
CIKTI = KOK / "outputs" / "pas_demo"
ONCE, SONRA = 6.0, 2.0          # pas anından önce / sonra saniye
HZ = 10
TOP_ESIK = 2.5                  # m: topa bu yakınlıktaki en yakın hücumcu topu tutar
HEDEF = [(1, (0.55, 0.80), (14, 30)), (0, (0.35, 0.65), (12, 30)), (1, (0.40, 0.75), (14, 30)),     # ilk 3 an değişmedi
         (0, (0.15, 0.45), (6, 16)), (1, (0.60, 0.95), (4, 12)), (0, (0.30, 0.60), (25, 45)), (1, (0.40, 0.75), (28, 50)),
         (0, (0.45, 0.80), (5, 14)), (1, (0.35, 0.65), (5, 14))]   # (başarı, p_gerçek aralığı, uzunluk aralığı)


def sablon_yukle():
    ham = P.torch.load(P.AYAR / P.DIF / "t0" / "A" / f"{P.IDSSE[0]}.pt", map_location="cpu", weights_only=True)
    return Sablon(np.array(ham["sablon"]["hucum"]), np.array(ham["sablon"]["savunma"]))


def kare_tablo(d, r, n, ark, sav, sav_var, ark_var, ark_gk, pasor, hedef, hedef_xy, gor, ort=None):
    """Pas tablosu satırı r şablonundan n satırlık tablo: konumlar verilen çerçeveden. pasor/hedef: ark indisi [n]."""
    t = {a: np.repeat(v[r:r + 1], n, 0) for a, v in d.items()}
    t["oyuncu_xy"] = np.concatenate([np.where(ark_var[..., None], ark, np.nan), np.where(sav_var[..., None], sav, np.nan)], 1)
    t["oyuncu_var"] = np.concatenate([ark_var, sav_var], 1)
    t["oyuncu_arkadas"] = np.concatenate([ark_var, np.zeros_like(sav_var)], 1)
    t["oyuncu_gorunur"] = np.concatenate([ark_var & gor[:, :11], sav_var & gor[:, 11:22]], 1)
    t["oyuncu_kaleci"] = np.concatenate([ark_gk, np.zeros_like(sav_var)], 1)
    t["oyuncu_kaleci"][:, 11] = sav_var[:, 0]
    ark_i = np.arange(11)[None]
    t["oyuncu_pasor"] = np.concatenate([ark_i == pasor[:, None], np.zeros_like(sav_var)], 1)
    t["oyuncu_hedef"] = np.concatenate([ark_i == hedef[:, None], np.zeros_like(sav_var)], 1)
    t["pasor_xy"] = np.take_along_axis(ark, pasor[:, None, None], 1)[:, 0]
    t["hedef_xy"] = hedef_xy
    return t


def hesapla(d, kat, kat_of, h, sonuc, i, r, m, pos, mk, rol, gor, tutan, j0, gk):
    """(p [F,11], gerçek hedef indisi, p_kontrol, p_ref, p_oof): tüm kareler × 11 arkadaş."""
    model, T = P.pas_modeli(kat_of[m], P.torch.device("cpu"))
    F = len(pos)
    ark, sav = pos[:, :11].astype(np.float64), pos[:, 11:22].astype(np.float64)
    ark_var, sav_var = mk[:, :11], mk[:, 11:22]
    ark_gk = np.isin(rol[:, :11], gk)
    pm_ = np.zeros((F, 11))
    for j in range(11):
        tut = np.where(tutan < 0, 0, tutan)
        t = kare_tablo(d, r, F, ark, sav, sav_var, ark_var, ark_gk, tut, np.full(F, j), ark[:, j], gor)
        t["ortada"][:] = False
        pm_[:, j] = pm.sigmoid(pm.logit_tahmin(model, pm.jetonlar(t, "pff", kat, False)).cpu().numpy() / T)
    hedef_xy = d["hedef_xy"][r]
    hj = int(np.argmin(np.linalg.norm(ark[j0] - hedef_xy, axis=1)))
    if np.linalg.norm(ark[j0, hj] - hedef_xy) > 3.0:
        return None
    return pm_, hj, pm_[j0, hj], float(sonuc["p_gercek"][i]), float(sonuc["p_snap"][i])


def main():
    d, idx, mac, kat, kat_of = P.veri()
    h, _ = P.yukle_hayalet(P.cikti_klasoru(""))
    sonuc = dict(np.load(P.cikti_klasoru("") / "sonuc.npz"))
    assert np.array_equal(sonuc["satir"], h["satir"])
    oof = np.load(KOK / "outputs" / "pas" / "oof_pff.npz")
    sira_oof = {int(s): i for i, s in enumerate(oof["satir"])}
    sab = sablon_yukle()
    ad = P.takim_adlari()
    uz = np.linalg.norm(d["hedef_xy"][h["satir"]] - d["pasor_xy"][h["satir"]], axis=1)
    kodlar = list(np.load(KOK / "data" / "processed" / "pff" / "10502.npz")["rol_kodlari"])
    gk = [i for i, c in enumerate(kodlar) if c in ("GK", "TW")]
    print("kaleci rol kodları:", [kodlar[i] for i in gk])
    rng = np.random.default_rng(1)
    kullanilan_takim = set()
    onbellek, kullanilan_mac, secilen, liste, hesap = {}, set(), [], [], []

    for hedef_no, (y, (plo, phi), (ulo, uhi)) in enumerate(HEDEF):
        aday = np.flatnonzero((sonuc["y"] == y) & (sonuc["p_gercek"] > plo) & (sonuc["p_gercek"] < phi) & (uz > ulo) & (uz < uhi) & h["var"].all(1))
        rng.shuffle(aday)
        for i in aday:
            r = int(h["satir"][i]); m = str(mac[r])
            takim_ad = ad[m][int(d['takim'][r])]
            if m in kullanilan_mac or takim_ad in kullanilan_takim:
                continue
            if m not in onbellek:
                onbellek[m] = dict(np.load(KOK / "data" / "processed" / "pff" / f"{m}.npz"))
            s = onbellek[m]
            k0 = int(h["kare"][i]); sg = s["segment_id"]
            a, b = k0 - int(ONCE * HZ), k0 + int(SONRA * HZ)
            if a < 0 or b >= len(sg) or sg[a] != sg[k0] or sg[b] != sg[k0]:
                continue
            if "sira" not in s:
                s["gor"] = s.get("gorunur", s["mask"]) & s["mask"]
                s["sira"] = sab.yeniden_sirala(s["pos"], s["mask"], s["rol"], sg, s["gor"])
            pos, mk, rol, gor = (x[a:b + 1] for x in s["sira"])
            top = pos[:, 22]
            if not mk[:, :22].all():           # tüm 22 oyuncu pencerede mevcut
                continue
            dist = np.linalg.norm(pos[:, :11] - top[:, None], axis=-1)
            tutan = np.where(dist.min(1) < TOP_ESIK, dist.argmin(1), -1)
            pasor_xy = d["pasor_xy"][r]
            j0 = k0 - a
            if tutan[j0] < 0 or np.linalg.norm(pos[j0, tutan[j0]] - pasor_xy) > 2.5:
                continue
            hs = hesapla(d, kat, kat_of, h, sonuc, i, r, m, pos, mk, rol, gor, tutan, j0, gk)
            if hs is None or abs(hs[2] - hs[3]) >= 0.02:   # shortcut: tracking-anlık görüntü farkı; yalnız P3 değeriyle <0,02 tutan anlar seçilir
                continue
            hesap.append(hs)
            secilen.append((i, r, m, a, b, pos, mk, rol, gor, tutan, top)); kullanilan_mac.add(m); kullanilan_takim.add(takim_ad)
            break
        else:
            raise SystemExit(f"hedef {hedef_no} için uygun an bulunamadı")

    for n, (i, r, m, a, b, pos, mk, rol, gor, tutan, top) in enumerate(secilen):
        k = kat_of[m]
        F = len(pos); j0 = int(h["kare"][i]) - a
        ark, sav = pos[:, :11].astype(np.float64), pos[:, 11:22].astype(np.float64)
        pm_, hj, p_kontrol, p_ref, p_oof = hesap[n]
        print(f"an {n + 1}: maç {m} kat {k}  hesaplanan {p_kontrol:.3f}  P3 p_gerçek {p_ref:.3f}  OOF p_snap {p_oof:.3f}")
        assert abs(p_kontrol - p_ref) < 0.02, (m, p_kontrol, p_ref)   # gerçek pas karesi: paslar.json p.gercek ile tutarlı
        kareler = []
        for f in range(F):
            kareler.append({"ark": np.round(ark[f], 1).tolist(), "sav": np.round(sav[f], 1).tolist(), "top": np.round(top[f], 1).tolist(),
                            "tutan": int(tutan[f]), "p": np.round(pm_[f], 3).tolist() if tutan[f] >= 0 else None})
        takim = int(d["takim"][r])
        o = {"mac": m, "hucum_takim": ad[m][takim], "savunan_takim": ad[m][1 - takim], "donem": int(d["period"][r]),
             "dakika": round(float(d["t"][r]) / 60, 1), "hz": HZ, "pas_kare": j0, "pasor": int(tutan[j0]), "hedef": hj,
             "basari": int(sonuc["y"][i]), "p_pas": round(float(p_kontrol), 3), "p_tipik": round(float(sonuc["p_hay"][i].mean()), 3),
             "p_savunmasiz": round(float(sonuc["p_savunmasiz"][i]), 3), "kareler": kareler}
        (CIKTI / f"sim_{n + 1}.json").write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        liste.append({"dosya": f"sim_{n + 1}.json", "ad": f"{n + 1}. {o['hucum_takim']} · {o['dakika']:.0f}. dk · {'başarılı ✓' if o['basari'] else 'başarısız ✗'} · model %{round(o['p_pas'] * 100)}"})
    (CIKTI / "sim_liste.json").write_text(json.dumps(liste, ensure_ascii=False), encoding="utf-8")
    print("yazıldı:", [l["dosya"] for l in liste])


if __name__ == "__main__":
    main()
