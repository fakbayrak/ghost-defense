"""Video girişi V4: hayalet(etiket girdisi) ↔ hayalet(video girdisi) (plan docs/plans/2026-12-16-video-girisi.md).

Girdi: V3 çıktısı data/processed/gsr/{etiket,video}/<klip>.npz (+ isteğe bağlı video_ham/video/<klip>.npz = süzgeçsiz kol;
`scripts/gsr_isle.py --suzgec 0 --cikti data/processed/gsr/video_ham --csv ...` ile üretilir). Kurulum A, modeller IDSSE
7 kat × 3 tohum (Difüzyon d3_v, Transformer lr 1e-4), yalnız çıkarım. GSR hiçbir katın eğitiminde yok → her kat modeli ayrı
satır, özet kat ortalaması ± kat std. Yuvalar PFF şablonundan KAT şablonuna ETİKET kolundan türetilen haritayla çevrilir ve
AYNI harita üç kola uygulanır (yuva karşılığı kollar arası korunur). Hayaletler TİPİK savunmadır: "fark" kalite değil tipikten sapma.

Kullanım:
    .venv/Scripts/python scripts/video_degerlendir.py [--klipler 021 022 023] [--tohum 0 1 2] [--ozet]
Çıktı (outputs/sonuclar/): video_satirlar.csv (klip×model×tohum×kat×kol×grup), video_pencere.csv (klip başına işlenebilirlik),
video_ozet.csv, video_ozet.png. 021/022/023 geliştirme klipleri (`bolum=dev`) test özetine katılmaz.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghostdef import gercekcilik
from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import GECMIS, GELECEK, pencere_indeksleri, top_sahibi_hesapla
from ghostdef.data.sablon import yuva_haritasi
from ghostdef.egitim import betik_calistir, yukle
from ghostdef.metrikler import ade, fde, ort_ade
from sifir_atis import L4_AGLARI, MOD, sablon_al

KOK = Path(__file__).resolve().parents[1]
GSR = KOK / "data" / "processed" / "gsr"
SONUC = KOK / "outputs" / "sonuclar"
DEV = {"021", "022", "023"}
L = GECMIS + GELECEK
GRUP_ESIK = 0.5     # pencere video hücum girdisinin gözlenen oranı: ≥ eşik "gozlenen", altı "doldurulan" (dev dağılımına göre)
KOLLAR = ("etiket", "video", "ham")
MODELLER = {"Difüzyon": "Difüzyon (L4)", "Transformer": "Transformer (şablon, L4, lr 1e-4)"}
SAGLAMLIK = SONUC / "saglamlik.csv"


# ---------------------------------------------------------------- saf yardımcılar (testli)
def hayalet_farki(te: torch.Tensor, tv: torch.Tensor, mask: torch.Tensor) -> tuple:
    """İki kolun hayaleti [B,K,T,N,2], mask [B,T,N] → (fark_ort, fark_esl) metre.
    fark_ort: K örneğin ortalama hayaletleri arası yuva-kare uzaklığı; fark_esl: aynı gürültü indisli (k↔k) örnek çiftlerinin
    ortalama uzaklığı. Deterministikte (K=1) ikisi eşit. mask=0 yuva-kareler girmez; geçerli yoksa nan."""
    if te.dim() == 4:
        te, tv = te[:, None], tv[:, None]
    w = mask.float()
    n = w.sum()
    if n == 0:
        return float("nan"), float("nan")
    ort = (torch.linalg.norm(te.mean(1) - tv.mean(1), dim=-1) * w).sum() / n
    esl = (torch.linalg.norm(te - tv, dim=-1).mean(1) * w).sum() / n
    return float(ort), float(esl)


def kat_haritasi(d: dict, sablon):
    """Etiket kolu `d` için PFF yuva düzeninden `sablon` (kat) düzenine harita → (eski [N,23] indis, bos [N,23])."""
    N = len(d["pos"])
    eski, bos = np.tile(np.arange(TOP + 1), (N, 1)), np.zeros((N, TOP + 1), bool)
    for taraf, sab in ((0, sablon.hucum), (1, sablon.savunma)):
        b = taraf * N_TAKIM
        h = yuva_haritasi(d["pos"], d["mask"], d["rol"], d["segment_id"], taraf, sab)[d["segment_id"]]
        eski[:, b:b + N_TAKIM] = b + np.maximum(h, 0)
        bos[:, b:b + N_TAKIM] = h < 0
    return eski, bos


def uygula(d: dict, eski, bos) -> dict:
    """pos/mask/gorunur dizilerini haritayla yeniden sırala (boş yuva: mask=False)."""
    s = np.arange(len(eski))[:, None]
    pos, mask, gor = d["pos"][s, eski].copy(), d["mask"][s, eski] & ~bos, d["gorunur"][s, eski] & ~bos
    pos[bos] = 0
    return dict(d, pos=pos, mask=mask, gorunur=gor)


def yigin(d: dict) -> dict:
    """Her segment tam bir 5 s pencere (`gsr_on`) → modelin girdi sözlüğü; top z = 0 (GSR'de z yok, Metrica'da etkisi ≤0,01 m)."""
    b = pencere_indeksleri(d["segment_id"], L, L)
    k = b[:, None] + np.arange(L)
    pos, mask = d["pos"][k].astype(np.float32), d["mask"][k]
    top = np.concatenate([pos[:, :, TOP], np.zeros((*pos.shape[:2], 1), np.float32)], -1)
    o = {"hucum": pos[:, :, :N_TAKIM], "top": top, "hedef": pos[:, :, N_TAKIM:TOP], "mask": mask, "gorunur": d["gorunur"][k],
         "top_sahibi": top_sahibi_hesapla(pos[:, :, :N_TAKIM], pos[:, :, TOP], mask),
         "rol": d["rol"][b].astype(np.int64), "mac": np.zeros(len(b), np.int64), "segment": d["segment_id"][b]}
    return {a: torch.from_numpy(np.ascontiguousarray(v)) for a, v in o.items()}


def grup_maskeleri(y_video: dict) -> dict:
    """Pencere grupları (video kolunun hücum girdisinde gözlenen oran; üç kol için aynı kümeler)."""
    m, g = y_video["mask"][..., :N_TAKIM], y_video["gorunur"][..., :N_TAKIM]
    oran = (g & m).sum((1, 2)).float() / m.sum((1, 2)).clamp_min(1)
    return {"tum": torch.ones_like(oran, dtype=torch.bool), "gozlenen": oran >= GRUP_ESIK, "doldurulan": oran < GRUP_ESIK}, oran


# ---------------------------------------------------------------- değerlendirme
@torch.no_grad()
def uret(model, y: dict, cihaz) -> torch.Tensor:
    y = {a: v.to(cihaz) for a, v in y.items()}
    torch.manual_seed(0)   # üç kolda aynı başlangıç gürültüsü (aynı yığın boyutu)
    model.eval()
    t = model(y).cpu()
    return t[:, None] if t.dim() == 4 else t


@torch.no_grad()
def uret_k(model, y: dict, hucum_k: torch.Tensor, cihaz) -> torch.Tensor:
    """Örnek başına ayrı hücum: hucum_k [B,K,L,11,2] → k. hayalet örneği k. hücum örneğinden (video_model kolu). Gürültü akışı `uret` ile
    aynı (tohum 0, k. çağrı = k. örnek) → kollar arası k↔k eşleşmesi korunur. Deterministik modelde K çıktı = K hücum örneği."""
    y = {a: v.to(cihaz) for a, v in y.items()}
    torch.manual_seed(0)
    model.eval()
    k0 = getattr(model, "K", None)
    if k0 is not None:
        model.K = 1
    try:
        t = torch.cat([model(dict(y, hucum=hucum_k[:, k].to(cihaz))).cpu() for k in range(hucum_k.shape[1])], 1)
    finally:
        if k0 is not None:
            model.K = k0
    return t


def klip_yukle(klip: str) -> dict:
    yollar = {"etiket": GSR / "etiket" / f"{klip}.npz", "video": GSR / "video" / f"{klip}.npz",
              "ham": GSR / "video_ham" / "video" / f"{klip}.npz"}
    out = {}
    for kol, yol in yollar.items():
        if yol.exists():
            z = np.load(yol, allow_pickle=True)
            out[kol] = {a: z[a] for a in ("pos", "mask", "gorunur", "rol", "segment_id", "doldurma") if a in z.files}
    if "etiket" not in out or "video" not in out:
        raise SystemExit(f"{klip}: etiket/video npz yok")
    for kol, d in out.items():   # kollar aynı pencere kümesi (V3 sözleşmesi)
        assert np.array_equal(d["segment_id"], out["etiket"]["segment_id"]), f"{klip}/{kol}: pencere kümesi farklı"
    return out


def satirlar(klip, kollar, ad, model, tohum, kat, sab, cihaz, ek_hucum=None):
    """`ek_hucum` {kol adı: hücum [B,K,L,11,2]} (yalnız --model-kol): video kolunun yığınında hücum örnek başına değiştirilir."""
    eski, bos = kat_haritasi(kollar["etiket"], sab)
    ys = {kol: yigin(uygula(d, eski, bos)) for kol, d in kollar.items()}
    gruplar, _ = grup_maskeleri(ys["video"])
    H = GECMIS
    t = {kol: uret(model, y, cihaz)[:, :, H:] for kol, y in ys.items()}
    for kol, hk in (ek_hucum or {}).items():
        t[kol] = uret_k(model, ys["video"], hk, cihaz)[:, :, H:]
    hedef = ys["etiket"]["hedef"][:, H:]
    # gerçek savunma yalnız etiket kolunda GÖRÜLEN yuva-karelerde geçerli (doldurulanlar gerçek değil)
    m_ade = (ys["etiket"]["mask"][:, H:, N_TAKIM:TOP] & ys["etiket"]["gorunur"][:, H:, N_TAKIM:TOP])
    m_fark = ys["etiket"]["mask"][:, H:, N_TAKIM:TOP] & ys["video"]["mask"][:, H:, N_TAKIM:TOP]
    for kol in [*kollar, *(ek_hucum or {})]:
        for g, gm in gruplar.items():
            if not gm.any():
                continue
            ma = m_ade[gm]
            r = {"klip": klip, "bolum": "dev" if klip in DEV else "test", "model": ad, "tohum": tohum, "kat": kat, "kol": kol,
                 "grup": g, "n_pencere": int(gm.sum()), "n_nokta": int(ma.sum())}
            tk = t[kol][gm]
            r["ade"] = float(ade(tk, hedef[gm], ma)) if ma.any() else np.nan            # beklenen hata (K örnek ortalaması)
            r["ort_ade"] = float(ort_ade(tk, hedef[gm], ma)) if ma.any() else np.nan    # ortalama hayaletin hatası (AS3 ana metriği)
            r["fde"] = float(fde(tk, hedef[gm], ma)) if ma.any() else np.nan
            if kol == "etiket":
                r["fark_ort"] = r["fark_esl"] = np.nan
            else:
                r["fark_ort"], r["fark_esl"] = hayalet_farki(t["etiket"][gm], tk, m_fark[gm])
            if g == "tum":   # gerçekçilik yalnız tüm pencerelerde
                o = gercekcilik.olc(tk, ys["etiket"]["mask"][gm][:, H:, N_TAKIM:TOP])
                r.update(ivme_asim=o["ivme_asim"], hiz_asim=o["hiz_asim"], saha_disi=o["saha_disi"])
            yield r


def pencere_satiri(klip, kollar):
    """İşlenebilirlik: V3 özet CSV'sinden aday/pencere/eleme + modele giren pencere ve kare-yuva oranları."""
    r = {"klip": klip, "bolum": "dev" if klip in DEV else "test"}
    v3 = SONUC / "gsr_on_isleme.csv"
    if v3.exists():
        o = pd.read_csv(v3, dtype={"klip": str})
        o = o[o.klip == klip]
        if len(o):
            r.update({a: o.iloc[0][a] for a in ("n_aday", "pencere", "elenen_topsuz", "elenen_sahipsiz")})
    ys = {kol: yigin(d) for kol, d in kollar.items()}
    r["modele_giren"] = len(ys["video"]["segment"])
    for kol, y in ys.items():
        for ad, sl in (("hucum", slice(0, N_TAKIM)), ("savunma", slice(N_TAKIM, TOP))):
            m = y["mask"][..., sl]
            r[f"{kol}_{ad}_gorunur"] = float((y["gorunur"][..., sl] & m).sum() / m.sum())
    _, oran = grup_maskeleri(ys["video"])
    r["n_gozlenen_pencere"], r["n_doldurulan_pencere"] = int((oran >= GRUP_ESIK).sum()), int((oran < GRUP_ESIK).sum())
    r["hucum_gorunur_medyan"] = float(oran.median())
    return r


# ---------------------------------------------------------------- özet
def ozet(df: pd.DataFrame) -> pd.DataFrame:
    """bolum × model × grup × kol: klip ortalaması → tohum ortalaması → kat ortalaması ± kat std.
    Δ = kol − etiket (aynı klip/tohum/kat/grup). `n_klip` özet satırının klip sayısı."""
    ac = ["bolum", "model", "tohum", "kat", "grup"]
    e = df[df.kol == "etiket"].set_index(["klip", *ac])
    d = df.copy()
    for a in ("ade", "ort_ade", "fde"):
        d[f"d_{a}"] = d[a].values - e[a].reindex(pd.MultiIndex.from_frame(d[["klip", *ac]])).values
    sut = ["ade", "ort_ade", "fde", "d_ade", "d_ort_ade", "d_fde", "fark_ort", "fark_esl", "ivme_asim", "hiz_asim", "saha_disi",
           "n_pencere", "n_nokta"]
    kat = d.groupby([*ac, "kol"])[sut].mean().reset_index()                               # klip ort.
    kat = kat.groupby(["bolum", "model", "kat", "grup", "kol"])[sut].mean().reset_index()    # tohum ort.
    g = kat.groupby(["bolum", "model", "grup", "kol"])
    o = g[sut].mean()
    for a in sut[:-2]:
        o[f"{a}_std"] = g[a].std()
    o["n_klip"] = d.groupby(["bolum", "model", "grup", "kol"]).klip.nunique()
    return o.reset_index()


def as3_karsilik() -> dict:
    """AS3 simülasyonu (saglamlik.csv): (model → KG − temiz ortADE, kat×tohum ortalaması ± std) — A kurulumu."""
    if not SAGLAMLIK.exists():
        return {}
    s = pd.read_csv(SAGLAMLIK)
    out = {}
    for kisa, tam in MODELLER.items():
        a = s[(s.model == tam) & (s.kurulum == "A")]
        t = a[a.kosul == "temiz"].set_index(["tohum", "test_mac"]).ortADE
        k = a[a.kosul == "KG"].set_index(["tohum", "test_mac"]).ortADE
        f = (k - t).dropna()
        if len(f):
            out[kisa] = (float(f.mean()), float(f.groupby("test_mac").mean().std()))
    return out


def sekil(o: pd.DataFrame, yol: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bolum = "test" if (o.bolum == "test").any() else "dev"
    o = o[o.bolum == bolum]
    as3 = as3_karsilik()
    fig, eks = plt.subplots(1, 2, figsize=(12, 4.5))
    gr = ["tum", "gozlenen", "doldurulan"]
    renk = {"video": "#0072B2", "ham": "#D55E00"}
    for ax, (sut, bas) in zip(eks, [("d_ort_ade", "ΔADE = kol − etiket girdisi (ortADE, m)"), ("fark_ort", "Hayalet farkı (m)")]):
        for mi, model in enumerate(MODELLER):
            for ki, kol in enumerate(("video", "ham")):
                x0 = np.arange(len(gr)) * 3 + mi * 1.3 + ki * 0.55
                for xi, g in zip(x0, gr):
                    r = o[(o.model == model) & (o.kol == kol) & (o.grup == g)]
                    if len(r):
                        ax.bar(xi, r[sut].iloc[0], 0.5, yerr=r[sut + "_std"].iloc[0], color=renk[kol], alpha=1 if mi == 0 else 0.55,
                               capsize=2, label=f"{model} · {'video (süzgeçli)' if kol == 'video' else 'ham (süzgeçsiz)'}")
        if sut == "d_ort_ade":
            for mi, (model, (m, _)) in enumerate(as3.items()):
                ax.axhline(m, ls="--", lw=1, color="#777", alpha=0.8)
                ax.text(0.99, m, f"AS3 KG {model} {m:+.2f}", fontsize=7, va="bottom" if mi == 0 else "top", ha="right",
                        color="#555", transform=ax.get_yaxis_transform())
        ax.set_xticks(np.arange(len(gr)) * 3 + 0.9, [f"{g} (n={int(o[(o.grup == g)].n_pencere.max() or 0)})" for g in gr])
        ax.set(ylabel=bas, title=f"{bas.split(' (')[0]} — {bolum} klipleri")
        ax.grid(axis="y", alpha=0.3)
    h, e = eks[0].get_legend_handles_labels()
    k = dict(zip(e, h))
    fig.legend(k.values(), k.keys(), ncol=4, fontsize=7, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(yol, dpi=150)
    print(f"Şekil: {yol}")


def yaz_ozet(df: pd.DataFrame):
    o = ozet(df)
    o.round(4).to_csv(SONUC / "video_ozet.csv", index=False)
    sekil(o, SONUC / "video_ozet.png")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for b in o.bolum.unique():
            x = o[(o.bolum == b) & (o.grup == "tum")]
            print(f"\n## {b} — tüm pencereler (kat ort. ± kat std)")
            print(x[["model", "kol", "ort_ade", "ort_ade_std", "d_ort_ade", "d_ort_ade_std", "fark_ort", "fark_esl", "ivme_asim",
                     "saha_disi", "n_klip"]].round(3).to_string(index=False))
            print(f"\n## {b} — gözlenen / doldurulan pencereler (video kolu)")
            y = o[(o.bolum == b) & (o.grup != "tum") & (o.kol != "etiket")]
            print(y[["model", "kol", "grup", "n_pencere", "ort_ade", "d_ort_ade", "d_ort_ade_std", "fark_ort"]].round(3).to_string(index=False))
    print("\nAS3 KG - temiz (ortADE, kat std):", {k: (round(m, 3), round(s, 3)) for k, (m, s) in as3_karsilik().items()})


# ---------------------------------------------------------------- ana
def aglar(tohumlar):
    for ad, sinif, kurulum, yol in L4_AGLARI:
        kisa = next((k for k, tam in MODELLER.items() if ad.startswith(tam + " · ")), None)
        t = int(re.search(r"· t(\d)$", ad)[1])
        if kisa and kurulum == "A" and t in tohumlar:
            yield kisa, t, sinif, yol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klipler", nargs="*", help="varsayılan: data/processed/gsr/etiket altındaki tüm klipler")
    p.add_argument("--tohum", nargs="*", type=int, default=[0], help="model tohumları (süre: difüzyon 58 klipte tohum başına ~35 dk tahmini)")
    p.add_argument("--ozet", action="store_true", help="modelleri koşmadan video_satirlar.csv'den özet/şekil")
    p.add_argument("--model-kol", action="store_true", help="video_model kolu (kadraj dışı hücum ortak modelle doldurulur; docs/deney_notlari.md); "
                   "yalnız etiket/video/video_model_* kolları, çıktı video_model_*.csv (mevcut CSV'lere dokunmaz)")
    a = p.parse_args()
    if a.model_kol:
        from video_model_doldur import calistir
        return calistir(a.klipler or sorted(DEV), a.tohum)
    yol = SONUC / "video_satirlar.csv"
    if a.ozet:
        return yaz_ozet(pd.read_csv(yol, dtype={"klip": str}))
    klipler = a.klipler or sorted(z.stem for z in (GSR / "etiket").glob("*.npz"))
    kollar = {k: klip_yukle(k) for k in klipler}
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    katlar = sorted(p.stem for p in (MOD / "ayar/d3_v/t0/A").glob("*.pt"))
    t0, rows = time.time(), []
    for kisa, t, sinif, yolsab in aglar(a.tohum):
        for kat in katlar:
            dosya = MOD / yolsab.format(kat=kat)
            if not dosya.exists():
                print(f"YOK: {dosya} — atlandı", flush=True)
                continue
            model, ka = yukle(dosya, sinif, cihaz)
            sab = sablon_al(ka)
            for klip, kl in kollar.items():
                rows += list(satirlar(klip, kl, kisa, model, t, kat, sab, cihaz))
            print(f"{kisa} t{t} {kat}: tamam ({time.time() - t0:.0f} s)", flush=True)
            del model
    df = pd.DataFrame(rows)
    # yalnız bu koşunun (klip, tohum) çiftleri yenilenir; diğer satırlar (ör. dev, başka tohum) korunur
    if yol.exists():
        eski = pd.read_csv(yol, dtype={"klip": str})
        yeni = set(zip(df.klip, df.tohum))
        df = pd.concat([eski[[(k, t) not in yeni for k, t in zip(eski.klip, eski.tohum)]], df], ignore_index=True)
    SONUC.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(yol, index=False)
    pen = pd.DataFrame([pencere_satiri(k, kl) for k, kl in kollar.items()])
    ypen = SONUC / "video_pencere.csv"
    if ypen.exists():
        pen = pd.concat([pd.read_csv(ypen, dtype={"klip": str}).query("klip not in @pen.klip"), pen], ignore_index=True)
    pen.round(4).to_csv(ypen, index=False)
    print(f"CSV: {yol} ({len(df)} satır), {ypen}")
    yaz_ozet(df)


if __name__ == "__main__":
    betik_calistir(main)
