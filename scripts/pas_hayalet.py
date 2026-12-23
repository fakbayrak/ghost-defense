"""P3 (plan 2026-12-14-pas-modeli): pas, gerçek savunmaya karşı TİPİK savunmaya göre daha mı zordu?

Hayalet = IDSSE'de eğitilmiş d3_v (kurulum A, savunma verilmez) → PFF'ye alan dışı uygulanır (Metrica sıfır atışı gibi; PFF
hiçbir IDSSE katında yok → sızıntı yok). Hayalet TİPİK savunmadır (ideal değil): Δ = p_gerçek − ort(p_hayalet) "gerçek savunma
tipikten ne kadar zorlaştırdı/kolaylaştırdı"dır, "savunma kötüydü/iyiydi" değil.

Aşamalar (her biri ayrı çalışır, ara sonuç diske yazılır):
  --egit          PFF tam Transformer'ı 8 kat (tohum 0, pas_egit.py ile aynı bölme/ayar) yeniden eğitir ve kaydeder
                  → outputs/modeller/pas/kat{k}.pt (git dışı); test log-loss'u pas_egit OOF'uyla karşılaştırılır.
  --uret          maç başına hayalet izleri → outputs/pas/hayalet[_ek]/<maç>.npz
  --degerlendir   p'ler, metrikler, takım tablosu, şekiller → outputs/sonuclar/pas_hayalet*.csv/png
Kullanım: .venv/Scripts/python scripts/pas_hayalet.py --uret --maclar 10502 [--kat 0] [--ek kat3]
"""
from ghostdef.grafik import tr_kaydet
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef import egitim, metrikler
from ghostdef.data import pas, pff
from ghostdef.data import pas_hayalet as ph
from ghostdef.data.sablon import Sablon
from ghostdef.modeller import pas as pm
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer
from hayalet_harita import hayalet_uret

KOK = Path(__file__).resolve().parents[1]
SONUC = KOK / "outputs" / "sonuclar"
MODEL_PAS = KOK / "outputs" / "modeller" / "pas"
AYAR = KOK / "outputs" / "modeller" / "ayar"
K = 20
IDSSE = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]   # kat indisi = alfabetik test maçı
DIF, DET = "d3_v", "a3_lr1e-4"      # ana tablodaki Difüzyon A ve Transformer A (L4, lr 1e-4) modelleri


def cikti_klasoru(ek: str = "") -> Path:
    return KOK / "outputs" / "pas" / ("hayalet" + (f"_{ek}" if ek else ""))


def veri():
    """(filtrelenmiş pas tablosu, özgün satır indisleri, maç [N], kategoriler, maç→kat)."""
    d, idx = pm.hazirla(pas.yukle("pff"), "pff")
    mac = pm.pff_mac(d, "pff")
    return d, idx, mac, {"yukseklik": pm.kategoriler(d, "yukseklik"), "govde": pm.kategoriler(d, "govde")}, pm.kat_ata(set(mac))


# ---------------------------------------------------------------- 1) pas modeli: 8 kat yeniden eğit + kaydet
def egit(cihaz):
    d, idx, mac, kat, kat_of = veri()
    oof = np.load(KOK / "outputs" / "pas" / "oof_pff.npz")
    sira = {int(s): i for i, s in enumerate(oof["satir"])}
    y = d["etiket"].astype(np.float32)
    oy, mk, ps = pm.jetonlar(d, "pff", kat, False)
    kat_s = np.array([kat_of[m] for m in mac])
    MODEL_PAS.mkdir(parents=True, exist_ok=True)
    for k in range(pm.N_KAT):
        t0 = time.time()
        dog_m = pm.dogrulama_maclari({m for m in set(mac) if kat_of[m] != k}, k, tohum=0)
        test = kat_s == k
        dog = np.isin(mac, list(dog_m)) & ~test
        tr = ~test & ~dog
        g = lambda m: (oy[m], mk[m], ps[m])
        model = pm.transformer_egit((*g(tr), y[tr]), (*g(dog), y[dog]), cihaz, 0)
        T = pm.sicaklik_bul(pm.logit_tahmin(model, g(dog)).cpu().numpy(), y[dog])
        p = pm.sigmoid(pm.logit_tahmin(model, g(test)).cpu().numpy() / T)
        eski = oof["p_transformer_olcekli"][[sira[int(s)] for s in idx[test]]]
        torch.save({"durum": {a: v.cpu() for a, v in model.state_dict().items()}, "T": T, "kat": kat,
                    "f": (oy.shape[-1], ps.shape[-1]), "test_maclar": sorted(set(mac[test]))}, MODEL_PAS / f"kat{k}.pt")
        print(f"kat {k}: T {T:.3f}  test ll yeni {metrikler.log_loss(p, y[test]):.4f} eski {metrikler.log_loss(eski, y[test]):.4f}  "
              f"|Δp| ort {np.abs(p - eski).mean():.4f}  {time.time() - t0:.0f} s", flush=True)


def pas_modeli(k: int, cihaz):
    ham = torch.load(MODEL_PAS / f"kat{k}.pt", map_location="cpu", weights_only=False)
    m = pm.PasTransformer(*ham["f"]).to(cihaz)
    m.load_state_dict(ham["durum"])
    return m, ham["T"]


# ---------------------------------------------------------------- 2) hayalet izleri
def hayalet_modeli(ad: str, kat_no: int, cihaz):
    ham = torch.load(AYAR / ad / "t0" / "A" / f"{IDSSE[kat_no]}.pt", map_location="cpu", weights_only=True)
    sinif = HayaletDifuzyon if "S" in ham["model_ayar"] else HayaletTransformer
    m = sinif(**ham["model_ayar"]).to(cihaz)
    m.load_state_dict(ham["durum"])
    m.eval()
    m.ortak_gurultu = True    # difüzyon: pencere yığını aynı gürültü (hayalet_uret tohum=0 ile döngüye eş)
    return m, Sablon(np.array(ham["sablon"]["hucum"]), np.array(ham["sablon"]["savunma"]))


def uret(maclar, kat_no: int, ek: str, cihaz):
    d, _, mac, _, _ = veri()
    klasor = cikti_klasoru(ek)
    klasor.mkdir(parents=True, exist_ok=True)
    dif, sab_d = hayalet_modeli(DIF, kat_no, cihaz)
    det, sab_t = hayalet_modeli(DET, kat_no, cihaz)
    for m in maclar:
        if (klasor / f"{m}.npz").exists():
            continue                                  # devam edilebilir koşu
        t0 = time.time()
        r = np.flatnonzero(mac == m)
        s = dict(np.load(KOK / "data" / "processed" / "pff" / f"{m}.npz"))
        s["gorunur"] = s.get("gorunur", s["mask"]) & s["mask"]
        kare, neden = ph.kare_esle(s["period"], s["t"], s["segment_id"], s["seg_hucum_takim"], d["period"][r], d["t"][r], d["takim"][r])
        ok = kare >= 0
        sira = {}
        for ad, sab in (("d", sab_d), ("t", sab_t)):
            sira[ad] = sab.yeniden_sirala(s["pos"], s["mask"], s["rol"], s["segment_id"], s["gorunur"])
        n = int(ok.sum())
        hay, hdet = np.zeros((n, K, 11, 2), np.float32), np.zeros((n, 11, 2), np.float32)
        gercek = sira["d"][0][kare[ok], 11:22].astype(np.float32)
        out = {"var": sira["d"][1][kare[ok], 11:22], "gor": sira["d"][3][kare[ok], 11:22],
               "var_t": sira["t"][1][kare[ok], 11:22], "gor_t": sira["t"][3][kare[ok], 11:22]}
        seg = s["segment_id"][kare[ok]]
        for sg in np.unique(seg):
            sec = s["segment_id"] == sg
            ilk = np.flatnonzero(sec)[0]
            yerel = kare[ok][seg == sg] - ilk
            top_z = s["top_z"][sec].astype(np.float32)
            _, orn = hayalet_uret(dif, sira["d"][0][sec].astype(np.float32), sira["d"][1][sec], sira["d"][1][sec], top_z, n_ornek=K, tohum=0)
            h = hayalet_uret(det, sira["t"][0][sec].astype(np.float32), sira["t"][1][sec], sira["t"][1][sec], top_z, tohum=0)
            hay[seg == sg], hdet[seg == sg] = orn[yerel], h[yerel]
        sn = {a: d[a][r[ok]] for a in ("oyuncu_xy", "oyuncu_var", "oyuncu_gorunur")}
        pos, mk = s["pos"][kare[ok]], s["mask"][kare[ok]]
        hu, hg, ht = [], [], []
        for tur, sl, ps_ in ((0, slice(0, 11), slice(0, 11)), (1, slice(11, 22), slice(11, 22))):
            u, g = ph.hizalama_farki(sn["oyuncu_xy"][:, sl], sn["oyuncu_var"][:, sl], pos[:, ps_], mk[:, ps_], sn["oyuncu_gorunur"][:, sl])
            hu.append(u), hg.append(g), ht.append(np.full(len(u), tur))
        np.savez_compressed(klasor / f"{m}.npz", satir_mac=r, neden=neden, satir=r[ok], kare=kare[ok], hay=hay, det=hdet,
                            gercek=gercek, hiz_u=np.concatenate(hu), hiz_g=np.concatenate(hg), hiz_t=np.concatenate(ht), **out)
        print(f"{m}: {len(r)} pas, eşlenen {n}, nedenler {np.bincount(neden, minlength=4).tolist()}, {len(np.unique(seg))} segment, "
              f"{time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- 3) değerlendirme
def yukle_hayalet(klasor: Path):
    """Maç dosyalarını birleştirir: (satır indisleri [N] filtrelenmiş tabloya, diziler sözlüğü, neden sayaçları maç başına)."""
    parca, nedenler = [], {}
    for y in sorted(klasor.glob("*.npz")):
        if y.stem == "sonuc":
            continue
        z = dict(np.load(y))
        nedenler[y.stem] = np.bincount(z.pop("neden"), minlength=4)
        z.pop("satir_mac")
        parca.append(z)
    return {a: np.concatenate([p[a] for p in parca]) for a in parca[0]}, nedenler


def p_hesapla(d, h, kat_of, mac, kat, cihaz):
    """Her eşlenen pas için p: snap (ham anlık görüntü), gercek (işlenmiş savunmacı), hay [N,K], det, savunmasiz."""
    sat = h["satir"]
    t = {a: v[sat] for a, v in d.items()}
    N = len(sat)
    foldi = np.array([kat_of[m] for m in mac[sat]])
    p = {"snap": np.zeros(N), "gercek": np.zeros(N), "hay": np.zeros((N, K)), "det": np.zeros(N), "savunmasiz": np.zeros(N)}
    for k in range(pm.N_KAT):
        r = np.flatnonzero(foldi == k)
        if len(r) == 0:
            continue
        model, T = pas_modeli(k, cihaz)
        sub = {a: v[r] for a, v in t.items()}
        f = lambda tablo: pm.sigmoid(pm.logit_tahmin(model, pm.jetonlar(tablo, "pff", kat, False)).cpu().numpy() / T)
        p["snap"][r] = f(sub)
        p["gercek"][r] = f(ph.savunma_degistir(sub, h["gercek"][r], h["var"][r], h["gor"][r]))
        p["det"][r] = f(ph.savunma_degistir(sub, h["det"][r], h["var_t"][r], h["gor_t"][r]))
        p["savunmasiz"][r] = f(ph.savunmasiz(sub))
        for j in range(K):
            p["hay"][r, j] = f(ph.savunma_degistir(sub, h["hay"][r, j], h["var"][r], h["gor"][r]))
    return p, t


def takim_adlari():
    ad = {}
    for y in (pff.KOK / "Metadata").glob("*.json"):
        m = json.loads(y.read_text(encoding="utf-8"))[0]
        ad[y.stem] = (m["homeTeam"]["name"], m["awayTeam"]["name"])
    return ad


def boot_takim(topla, say, mac_idx, n=1000, tohum=0):
    """Maç düzeyinde bootstrap: maçlar yerine koymayla çekilir, ortalama = Σtoplam/Σsayı. Dönüş (alt, üst)."""
    g = np.random.default_rng(tohum).integers(0, len(topla), (n, len(topla)))
    o = topla[g].sum(1) / np.maximum(say[g].sum(1), 1)
    return np.percentile(o, [2.5, 97.5])


def yaz_csv(yol, satirlar):
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def degerlendir(klasor: Path, cihaz, cizim: bool = True, ek: str = ""):
    sfx = f"_{ek}" if ek else ""   # ek'li (duyarlılık) koşular ana CSV'leri ezmez
    d, idx, mac, kat, kat_of = veri()
    h, nedenler = yukle_hayalet(klasor)
    p, t = p_hesapla(d, h, kat_of, mac, kat, cihaz)
    y, m_, N = t["etiket"].astype(int), mac[h["satir"]], len(h["satir"])
    p_hay = p["hay"].mean(1)
    delta = p["gercek"] - p_hay
    rank = (p["hay"] < p["gercek"][:, None]).mean(1)
    np.savez_compressed(klasor / "sonuc.npz", satir=h["satir"], idx=idx[h["satir"]], mac=m_, y=y, delta=delta, rank=rank,
                        **{f"p_{a}": v for a, v in p.items()})
    # eşleme sayaçları
    toplam = sum(nedenler.values())
    print("eşleme (tamam, segment_dışı, takım_farklı, kısa_segment):", toplam.tolist(), "toplam", int(toplam.sum()))
    yaz_csv(SONUC / f"pas_hayalet_esleme{sfx}.csv", [dict(mac=a, **dict(zip(ph.NEDEN, map(int, v)))) for a, v in nedenler.items()])
    # koşul metrikleri
    kosul = {"gercek_ham": p["snap"], "gercek_islenmis": p["gercek"], "hayalet_ort": p_hay, "hayalet_det": p["det"],
             "savunmasiz": p["savunmasiz"]}
    satirlar = []
    for ad, pp in kosul.items():
        s = dict(kosul=ad, n=N, ort_p=pp.mean(), basari=y.mean(), p_sapma=pp.mean() - y.mean())
        for a, f in (("log_loss", metrikler.log_loss), ("brier", metrikler.brier), ("roc_auc", metrikler.roc_auc), ("ece", metrikler.ece)):
            lo, hi = metrikler.mac_bootstrap(pp, y, m_, f, n=300)
            s.update({a: f(pp, y), f"{a}_ga_alt": lo, f"{a}_ga_ust": hi})
        satirlar.append(s)
    # hayalet tek örnek (örnek başına metrik, K ortalaması): ortalamalamanın etkisini ayırmak için
    ll = np.mean([metrikler.log_loss(p["hay"][:, j], y) for j in range(K)])
    satirlar.append(dict(kosul="hayalet_tek_ornek_ort", n=N, ort_p=p["hay"].mean(), basari=y.mean(), p_sapma=p["hay"].mean() - y.mean(),
                         log_loss=ll, brier=np.mean([metrikler.brier(p["hay"][:, j], y) for j in range(K)]),
                         roc_auc=np.mean([metrikler.roc_auc(p["hay"][:, j], y) for j in range(K)]),
                         ece=np.mean([metrikler.ece(p["hay"][:, j], y) for j in range(K)])))
    satirlar.append(dict(kosul="delta_gercek_eksi_hayalet", n=N, ort_p=delta.mean(), basari=np.median(delta), p_sapma=np.nan,
                         log_loss=np.nan, brier=np.nan, roc_auc=np.nan, ece=np.nan))
    yaz_csv(SONUC / f"pas_hayalet{sfx}.csv", satirlar)
    # eşleştirilmiş log-loss farkları (aynı pas), maç düzeyinde bootstrap
    pl = lambda q: -(y * np.log(np.clip(q, 1e-7, 1 - 1e-7)) + (1 - y) * np.log(np.clip(1 - q, 1e-7, 1)))
    um = sorted(set(m_))
    fark = []
    for a_, b_ in (("hayalet_ort", "gercek_islenmis"), ("hayalet_det", "hayalet_ort"), ("savunmasiz", "hayalet_ort"), ("savunmasiz", "gercek_islenmis"),
                   ("gercek_islenmis", "gercek_ham")):
        dl = pl(kosul[a_]) - pl(kosul[b_])
        topla, say = np.array([dl[m_ == q].sum() for q in um]), np.array([(m_ == q).sum() for q in um])
        lo, hi = boot_takim(topla, say, None, n=2000)
        fark.append(dict(a=a_, eksi_b=b_, dlog_loss=dl.mean(), ga_alt=lo, ga_ust=hi))
        print(f"log-loss {a_} − {b_}: {dl.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    yaz_csv(SONUC / f"pas_hayalet_fark{sfx}.csv", fark)
    for s in satirlar:
        print({a: (round(v, 4) if isinstance(v, float) else v) for a, v in s.items() if not a.endswith(("_alt", "_ust"))})
    # Δ dağılımı
    print(f"Δ ort {delta.mean():+.4f} medyan {np.median(delta):+.4f} std {delta.std():.4f}; Δ(gerçek−det) ort {(p['gercek'] - p['det']).mean():+.4f}")
    for e in (0, 1):
        print(f"  etiket {e}: n {np.sum(y == e)}, Δ ort {delta[y == e].mean():+.4f} medyan {np.median(delta[y == e]):+.4f}, yüzdelik ort {rank[y == e].mean():.3f}")
    print(f"yüzdelik sıra ort {rank.mean():.3f} (0,5 = gerçek tipik), %2,5 altı {np.mean(rank < .025):.3f}, %97,5 üstü {np.mean(rank > .975):.3f}")
    # takım düzeyi (savunan takım)
    ad = takim_adlari()
    savunan = np.array([ad[a][1 if tk == 0 else 0] for a, tk in zip(m_, t["takim"])])
    satir_t = []
    for tm in sorted(set(savunan)):
        s_ = savunan == tm
        maclar = sorted(set(m_[s_]))
        topla = np.array([delta[s_ & (m_ == q)].sum() for q in maclar])
        say = np.array([(s_ & (m_ == q)).sum() for q in maclar])
        lo, hi = boot_takim(topla, say, None)
        satir_t.append(dict(takim=tm, n_mac=len(maclar), n_pas=int(s_.sum()), delta_ort=delta[s_].mean(), ga_alt=lo, ga_ust=hi,
                            p_gercek_ort=p["gercek"][s_].mean(), p_hayalet_ort=p_hay[s_].mean(), basari=y[s_].mean()))
    satir_t.sort(key=lambda r: r["delta_ort"])
    yaz_csv(SONUC / f"pas_hayalet_takim{sfx}.csv", satir_t)
    print("en çok zorlaştıran 5 (Δ en negatif):", [(r["takim"], round(r["delta_ort"], 4)) for r in satir_t[:5]])
    print("en çok kolaylaştıran 5:", [(r["takim"], round(r["delta_ort"], 4)) for r in satir_t[-5:]])
    print("GA'sı 0'ı içermeyen takım:", sum(not (r["ga_alt"] <= 0 <= r["ga_ust"]) for r in satir_t), "/", len(satir_t))
    # hizalama: ham anlık görüntü ↔ işlenmiş segment (Macar eşleme, oyuncu başına uzaklık)
    for tur, ad_ in ((0, "hücum"), (1, "savunma")):
        u, g = h["hiz_u"][h["hiz_t"] == tur], h["hiz_g"][h["hiz_t"] == tur]
        print(f"hizalama {ad_}: medyan {np.median(u):.2f} m (VISIBLE {np.median(u[g]):.2f}, ESTIMATED {np.median(u[~g]):.2f}), "
              f"p90 {np.percentile(u, 90):.2f}, n {len(u)}")
    if cizim:
        sekiller(t, p, p_hay, h, delta, y, satirlar, satir_t, m_)


def _v(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def sekiller(t, p, p_hay, h, delta, y, satirlar, satir_t, m_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    ad = {"gercek_islenmis": "Gerçek\nsavunma", "hayalet_ort": "Hayalet\n(difüzyon)", "hayalet_det": "Hayalet\n(Transformer)",
          "savunmasiz": "Savunmasız"}
    sat = {r["kosul"]: r for r in satirlar}
    f = plt.figure(figsize=(17, 6.5))
    ax = f.add_subplot(1, 3, 1)
    ks = list(ad)
    v = [sat[k]["log_loss"] for k in ks]
    e = [[sat[k]["log_loss"] - sat[k]["log_loss_ga_alt"] for k in ks], [sat[k]["log_loss_ga_ust"] - sat[k]["log_loss"] for k in ks]]
    ax.bar(range(4), v, yerr=e, color=["#0072B2", "#D55E00", "#E69F00", "#999999"], capsize=4)
    for i, x in enumerate(v):
        ax.text(i, x + 0.012, _v(x, 3), ha="center")
    ax.set_xticks(range(4), [ad[k] for k in ks])
    ax.set_ylabel("Log-loss (düşük = iyi; %95 maç-bootstrap GA)")
    ax.set_title("Aynı paslar, farklı savunma girdisi")
    ax = f.add_subplot(1, 3, 2)
    for e_, r, c in ((1, "Başarılı pas", "#0072B2"), (0, "Başarısız pas", "#D55E00")):
        ax.hist(delta[y == e_], bins=np.linspace(-.5, .5, 61), alpha=.6, color=c, density=True,
                label=f"{r} (n={np.sum(y == e_)}, ort. {_v(delta[y == e_].mean(), 3)})")
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Δ = p(gerçek savunma) − ort. p(hayalet savunma)\n< 0: gerçek savunma tipikten zorlaştırdı")
    ax.set_ylabel("Yoğunluk")
    ax.legend(fontsize=8)
    ax.set_title("Gerçek savunma tipik savunmadan ne kadar saptı")
    ax = f.add_subplot(1, 3, 3)
    n = len(satir_t)
    ax.barh(range(n), [r["delta_ort"] for r in satir_t], xerr=[[r["delta_ort"] - r["ga_alt"] for r in satir_t], [r["ga_ust"] - r["delta_ort"] for r in satir_t]],
            color="#009E73", capsize=2)
    ax.set_yticks(range(n), [r["takim"] for r in satir_t], fontsize=7)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Savunan takım başına ort. Δ (%95 maç-bootstrap GA)\n< 0: rakip pasları tipikten zorlaştırıyor")
    ax.set_title("Savunan takım sıralaması")
    f.tight_layout()
    tr_kaydet(f, SONUC / "pas_hayalet.png", dpi=140)
    plt.close(f)
    # örnek paslar: en negatif, en pozitif, ve sabit tohumla iki rastgele (hepsinde 11 savunmacı dolu)
    tam = np.flatnonzero(h["var"].all(1))
    sirali = tam[np.argsort(delta[tam])]
    rng = np.random.default_rng(0)
    sec = [sirali[0], sirali[-1], *rng.choice(sirali[1:-1], 2, replace=False)]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
    pit = Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, line_color="#777777", pitch_color="#f4f4f0")
    for a_, i in zip(axs.ravel(), sec):
        pit.draw(ax=a_)
        o = t["oyuncu_xy"][i]
        var = t["oyuncu_var"][i]
        ark = o[:11][var[:11]]
        pit.scatter(ark[:, 0], ark[:, 1], ax=a_, c="#0072B2", s=120, edgecolors="k", zorder=3, label="Hücum")
        g = h["gercek"][i][h["var"][i]]
        pit.scatter(g[:, 0], g[:, 1], ax=a_, c="#D55E00", s=140, edgecolors="k", zorder=4, label="Gerçek savunma (işlenmiş)")
        hy = h["hay"][i][:, h["var"][i]].reshape(-1, 2)
        pit.scatter(hy[:, 0], hy[:, 1], ax=a_, c="#56B4E9", s=14, alpha=.25, zorder=2, label="Hayalet örnekleri (20)")
        hm = h["hay"][i].mean(0)[h["var"][i]]
        pit.scatter(hm[:, 0], hm[:, 1], ax=a_, c="#56B4E9", s=120, edgecolors="k", alpha=.6, marker="s", zorder=3, label="Hayalet ortalaması")
        pit.arrows(t["pasor_xy"][i][0], t["pasor_xy"][i][1], t["hedef_xy"][i][0], t["hedef_xy"][i][1], ax=a_, color="k", width=2, headwidth=6, zorder=5)
        a_.set_title(f"maç {t['mac_id'][i]}, {'başarılı' if y[i] else 'başarısız'} pas — p gerçek {_v(p['gercek'][i])} · p hayalet {_v(p_hay[i])}"
                     f" · Δ {_v(delta[i], 2)}", fontsize=10)
    axs[0, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Pas anında gerçek savunma ve tipik (hayalet) savunma; oklar pas yönü (hücum soldan sağa)")
    fig.tight_layout()
    tr_kaydet(fig, SONUC / "pas_hayalet_ornek.png", dpi=120)
    plt.close(fig)


def sekil_kayittan(klasor: Path):
    """Yalnız şekiller: model/değerlendirme çalıştırmadan kayıtlı sonuc.npz + CSV'lerden (hesaplama yok)."""
    import pandas as pd
    d, idx, mac, kat, kat_of = veri()
    h, _ = yukle_hayalet(klasor)
    z = np.load(klasor / "sonuc.npz")
    t = {k: v[h["satir"]] for k, v in d.items()}  # p_hesapla ile aynı
    p = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
    satirlar = pd.read_csv(SONUC / "pas_hayalet.csv").to_dict("records")
    satir_t = pd.read_csv(SONUC / "pas_hayalet_takim.csv").to_dict("records")
    sekiller(t, p, p["hay"].mean(1), h, z["delta"], z["y"], satirlar, satir_t, z["mac"])


def karsilastir(klasor_a: Path, klasor_b: Path):
    """Duyarlılık: iki hayalet kümesinin ortak paslarında Δ korelasyonu (sonuc.npz)."""
    a, b = np.load(klasor_a / "sonuc.npz"), np.load(klasor_b / "sonuc.npz")
    _, i, j = np.intersect1d(a["satir"], b["satir"], return_indices=True)
    from scipy.stats import pearsonr, spearmanr
    print(f"ortak pas {len(i)}: Δ Pearson {pearsonr(a['delta'][i], b['delta'][j])[0]:.3f}, Spearman {spearmanr(a['delta'][i], b['delta'][j])[0]:.3f}, "
          f"Δ ort {a['delta'][i].mean():+.4f} / {b['delta'][j].mean():+.4f}, ort|ΔΔ| {np.abs(a['delta'][i] - b['delta'][j]).mean():.4f}, "
          f"işaret uyumu {np.mean(np.sign(a['delta'][i]) == np.sign(b['delta'][j])):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egit", action="store_true")
    ap.add_argument("--uret", action="store_true")
    ap.add_argument("--degerlendir", action="store_true")
    ap.add_argument("--karsilastir", help="ek: ikinci hayalet kümesi (örn. kat3) ile Δ korelasyonu")
    ap.add_argument("--maclar", nargs="*")
    ap.add_argument("--kat", type=int, default=0, help="hayalet modelinin IDSSE kat indisi (0 = J03WMX)")
    ap.add_argument("--ek", default="")
    ap.add_argument("--sekil", action="store_true", help="yalnız şekiller (kayıtlı sonuc.npz + CSV)")
    ap.add_argument("--sekilsiz", action="store_true")
    a = ap.parse_args()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.egit:
        egit(cihaz)
    if a.uret:
        maclar = a.maclar or sorted(p.stem for p in (KOK / "data" / "processed" / "pff").glob("*.npz"))
        uret(maclar, a.kat, a.ek, cihaz)
    if a.degerlendir:
        degerlendir(cikti_klasoru(a.ek), cihaz, not a.sekilsiz, a.ek)
    if a.sekil:
        sekil_kayittan(cikti_klasoru(a.ek))
    if a.karsilastir:
        karsilastir(cikti_klasoru(a.ek), cikti_klasoru(a.karsilastir))


if __name__ == "__main__":
    egitim.betik_calistir(main)
