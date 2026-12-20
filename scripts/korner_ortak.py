"""Korner / duran top hayalet savunması: tensörleştirme, ölçütler, kural tabanlı baseline'lar, modeller, durdurulabilir eğitim
(plan 2026-12-17-korner-duran-top, K2-K3). Tek an: koşul = vuruş anı hücum dizilimi + top (+ tür), hedef = 10 saha savunmacısı
(KÜME: sıra anlamsız; kaleci hedef dışı). Metrik Macar eşleştirmeli.

Modeller: (1) deterministik Transformer: 10 öğrenilen sorgu + çapraz dikkat, DETR benzeri EŞLEŞTİRMELİ kayıp (sorgu ↔ gerçek
savunmacı Macar ataması, metre cinsinden Öklid uzaklığı); (2) difüzyon: 10 gürültülü nokta kümesi üzerinde permütasyon-eşdeğer
gürültü giderici (yuva gömmesi YOK → veri sırası önemsiz, eşleştirme gerekmez), ε tahmini, kosinüs şeması, DDIM örnekleme.
"""
import copy
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance

from ghostdef.data.ortak_format import SAHA_X, SAHA_Y

OLCEK = np.array([SAHA_X, SAHA_Y])
N_SD = 10                                   # saha savunmacısı sayısı (kaleci hedef dışı)
CEZA = (SAHA_X - 16.5, 13.84, 54.16)        # ceza sahası: x > 88,5, 13,84 < y < 54,16
ALTI = (SAHA_X - 5.5, 24.84, 43.16)         # altı pas
DIREKLER = np.array([[SAHA_X, 30.34], [SAHA_X, 37.66]])   # köşe y=0 tarafında yakın, uzak direk
DIREK_R = 1.5


class Durduruldu(Exception):
    """DURDUR dosyası görüldü; checkpoint yazıldı."""


# ---------------------------------------------------------------- tensörleştirme
def tensorle(T: dict) -> dict:
    """npz tablosu → numpy dizileri. cond: a [N,11,2] normalize (/105,/68), a_m (var), a_kal, a_vur; top [N,2]; tur [N];
    y [N,10,2] METRE (saha savunmacıları, boşlar 0), y_m [N,10] bool."""
    N = len(T["tur"])
    y, ym, gor = np.zeros((N, N_SD, 2)), np.zeros((N, N_SD), bool), np.zeros((N, N_SD), bool)
    for i in range(N):
        ok = np.flatnonzero(T["d_var"][i] & ~T["d_kaleci"][i])[:N_SD]
        y[i, :len(ok)], ym[i, :len(ok)], gor[i, :len(ok)] = T["d_xy"][i][ok], True, T["d_gorunur"][i][ok]
    a = np.nan_to_num(T["a_xy"], nan=0.0)
    return dict(a=a / OLCEK, a_m=T["a_var"].copy(), a_kal=T["a_kaleci"].copy(), a_vur=T["a_vurucu"].copy(),
                top=T["top_xy"] / OLCEK, tur=T["tur"].astype(np.int64), y=y, y_m=ym, mac=T["mac_id"].astype(str),
                gor=gor)


def altkume(D: dict, idx) -> dict:
    return {k: v[idx] for k, v in D.items()}


def pff_katlari(maclar, n_kat: int = 4, tohum: int = 0) -> list:
    """PFF maçları → n_kat maç grubu (karışık, sabit tohum); kat i: doğrulama = grup i, eğitim = geri kalan (test PFF'de yok; IDSSE test)."""
    maclar = np.array(sorted(set(maclar)))
    karisik = np.random.default_rng(tohum).permutation(maclar)
    gruplar = np.array_split(karisik, n_kat)
    return [dict(dogrulama=list(g), egitim=[m for h, o in enumerate(gruplar) if h != i for m in o]) for i, g in enumerate(gruplar)]


# ---------------------------------------------------------------- ölçütler
def eslestir_hata(tahmin: np.ndarray, y: np.ndarray, ym: np.ndarray) -> float:
    """tahmin [10,2], y [10,2], ym [10] (metre) → gerçek savunmacıların tahminlerle Macar eşleşmesinde ortalama uzaklık."""
    g = y[ym]
    if len(g) == 0:
        return float("nan")
    c = np.linalg.norm(g[:, None] - tahmin[None], axis=-1)
    i, j = linear_sum_assignment(c)
    return float(c[i, j].mean())


def hata_tablosu(tahmin: np.ndarray, D: dict, maske: str = "y_m") -> np.ndarray:
    """tahmin [N,K,10,2] metre → eşleştirilmiş hata [N,K]. `maske`: hangi gerçek savunmacılar sayılır ('y_m' hepsi, 'gor' yalnız VISIBLE)."""
    N, K = tahmin.shape[:2]
    m = D[maske]
    return np.array([[eslestir_hata(tahmin[i, k], D["y"][i], m[i]) for k in range(K)] for i in range(N)])


def _kutu_say(xy, kutu):
    x0, y0, y1 = kutu
    return ((xy[..., 0] > x0) & (xy[..., 1] > y0) & (xy[..., 1] < y1)).sum(-1)


def gercekcilik(tahmin: np.ndarray, D: dict) -> dict:
    """Küme düzeyi gerçekçilik; tahmin [N,K,10,2] metre. Gerçek dağılımla havuzlanmış W1 (ya da oran farkı):
    ceza sahası içi / altı pas savunmacı sayısı (W1; gerçek: yalnız gözlenen savunmacılar), en yakın hücumcuya uzaklık (W1),
    yakın / uzak direk tutma oranı (|tahmin − gerçek| oran farkı; direk = ≤1,5 m'de savunmacı)."""
    N, K = tahmin.shape[:2]
    out = {}
    gy = [D["y"][i][D["y_m"][i]] for i in range(N)]
    for ad, kutu in (("ceza", CEZA), ("alti", ALTI)):
        g = np.array([_kutu_say(y, kutu) for y in gy])
        p = _kutu_say(tahmin, kutu).reshape(-1)
        out[f"{ad}_say_W1"] = wasserstein_distance(p, g)
        out[f"{ad}_say_ort_fark"] = float(p.mean() - g.mean())
    # en yakın hücumcu (kaleci ve vurucu dışı hücum oyuncuları)
    def hucumcular(i):
        m = D["a_m"][i] & ~D["a_kal"][i] & ~D["a_vur"][i]
        return D["a"][i][m] * OLCEK
    gu, pu = [], []
    for i in range(N):
        h = hucumcular(i)
        if len(h) == 0:
            continue
        gu.append(np.linalg.norm(gy[i][:, None] - h[None], axis=-1).min(1))
        pu.append(np.linalg.norm(tahmin[i][:, :, None] - h[None, None], axis=-1).min(-1).reshape(-1))
    out["enyakin_hucumcu_W1"] = wasserstein_distance(np.concatenate(pu), np.concatenate(gu))
    for j, ad in enumerate(("yakin", "uzak")):
        g = np.mean([(np.linalg.norm(y - DIREKLER[j], axis=-1) <= DIREK_R).any() for y in gy])
        p = (np.linalg.norm(tahmin - DIREKLER[j], axis=-1) <= DIREK_R).any(-1).mean()
        out[f"direk_{ad}_oran_fark"] = float(p - g)
        out[f"direk_{ad}_gercek"] = float(g)
    return out


# ---------------------------------------------------------------- kural tabanlı baseline'lar
def sablon_ogren(D: dict) -> dict:
    """Rol ortalaması (alan şablonu): tür başına eğitim savunmacı kümelerinden kısıtlı k-ortalama (10 yuva, Macar ataması;
    `ghostdef.data.sablon.sablon_ogren` yeniden kullanılır). Başlangıç sırası: y'ye göre."""
    from ghostdef.data.sablon import sablon_ogren as _so
    sab = {}
    for tur in (0, 1):
        k = np.flatnonzero(D["tur"] == tur)
        sekil = np.zeros((len(k), N_SD, 2))
        gec = np.zeros((len(k), N_SD), bool)
        for r, i in enumerate(k):
            y = D["y"][i][D["y_m"][i]]
            y = y[np.argsort(y[:, 1])]
            sekil[r, :len(y)], gec[r, :len(y)] = y, True
        sab[tur], _ = _so(sekil, gec)
    return sab


def sablon_tahmin(sab: dict, D: dict) -> np.ndarray:
    return np.stack([sab[int(t)] for t in D["tur"]])[:, None]


def adam_adama_tahmin(D: dict, s: float) -> np.ndarray:
    """Her hücum saha oyuncusunun (kaleci hariç, vurucu dahil) konumundan s metre kale merkezine doğru; eksik yuvalar ceza yayı noktasına."""
    N = len(D["tur"])
    out = np.tile(np.array([SAHA_X - 11.0, SAHA_Y / 2]), (N, 1, 1)).repeat(N_SD, 1).astype(float)
    kale = np.array([SAHA_X, SAHA_Y / 2])
    for i in range(N):
        m = np.flatnonzero(D["a_m"][i] & ~D["a_kal"][i])[:N_SD]
        p = D["a"][i][m] * OLCEK
        v = kale - p
        out[i, :len(m)] = p + s * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    return out[:, None]


def adam_adama_s_sec(D: dict, adaylar=(0, 1, 2, 3, 4, 5, 6, 8, 10)) -> float:
    """Kayma s'sini yalnız EĞİTİM kümesinde seçer (en düşük eşleştirilmiş ortalama hata)."""
    h = [hata_tablosu(adam_adama_tahmin(D, s), D).mean() for s in adaylar]
    return float(adaylar[int(np.argmin(h))])


# ---------------------------------------------------------------- modeller
def _girdi(D, cihaz):
    t = lambda x, d=torch.float32: torch.as_tensor(x, dtype=d, device=cihaz)
    a = torch.cat([t(D["a"]), t(D["a_kal"])[..., None], t(D["a_vur"])[..., None]], -1)   # [N,11,4]
    return a, ~t(D["a_m"], torch.bool), t(D["top"]), t(D["tur"], torch.long)


class KosulKodlayici(nn.Module):
    def __init__(self, d=64, kat=3, bas=4, dropout=0.1):
        super().__init__()
        self.a = nn.Linear(4, d)
        self.top = nn.Linear(2, d)
        self.tur = nn.Embedding(2, d)
        enc = nn.TransformerEncoderLayer(d, bas, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, kat, enable_nested_tensor=False)

    def forward(self, a, a_pad, top, tur):
        x = torch.cat([self.a(a), self.top(top)[:, None]], 1) + self.tur(tur)[:, None]
        pad = torch.cat([a_pad, torch.zeros_like(a_pad[:, :1])], 1)
        return self.enc(x, src_key_padding_mask=pad), pad


class KornerTransformer(nn.Module):
    """Deterministik: 10 öğrenilen sorgu, çapraz dikkat; çıktı [B,10,2] metre."""
    ad = "transformer"

    def __init__(self, d=64, kat=3, bas=4, dropout=0.1):
        super().__init__()
        self.kosul = KosulKodlayici(d, kat, bas, dropout)
        self.sorgu = nn.Parameter(torch.randn(N_SD, d) * 0.1)
        dec = nn.TransformerDecoderLayer(d, bas, 2 * d, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, kat)
        self.cikis = nn.Linear(d, 2)
        nn.init.zeros_(self.cikis.weight)
        self.register_buffer("merkez", torch.tensor([0.8, 0.5]))

    def forward(self, D, cihaz):
        a, pad, top, tur = _girdi(D, cihaz)
        m, mp = self.kosul(a, pad, top, tur)
        q = self.sorgu[None].expand(len(a), -1, -1) + self.kosul.tur(tur)[:, None]
        h = self.dec(q, m, memory_key_padding_mask=mp)
        return (self.cikis(h) + self.merkez) * torch.tensor(OLCEK, dtype=torch.float32, device=cihaz)

    def kayip(self, D, cihaz):
        tah = self(D, cihaz)
        y, ym = torch.as_tensor(D["y"], dtype=torch.float32, device=cihaz), D["y_m"]
        with torch.no_grad():
            tc = tah.detach().cpu().numpy()
            es = []
            for i in range(len(tc)):
                g = np.flatnonzero(ym[i])
                c = np.linalg.norm(D["y"][i][g][:, None] - tc[i][None], axis=-1)
                r, s = linear_sum_assignment(c)
                es.append((i, g[r], s))
        ii = torch.as_tensor(np.concatenate([[e[0]] * len(e[1]) for e in es]), device=cihaz)
        gi = torch.as_tensor(np.concatenate([e[1] for e in es]), device=cihaz)
        si = torch.as_tensor(np.concatenate([e[2] for e in es]), device=cihaz)
        return (tah[ii, si] - y[ii, gi]).norm(dim=-1).mean()

    @torch.no_grad()
    def uret(self, D, cihaz, K=1, **_):
        self.eval()
        return self(D, cihaz).cpu().numpy()[:, None]


def _zaman_gomme(t, d):
    f = torch.exp(-math.log(1e4) * torch.arange(d // 2, device=t.device) / (d // 2))
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class KornerDifuzyon(nn.Module):
    """Küme difüzyonu: x ∈ [-1,1]², 10 nokta, permütasyon-eşdeğer gürültü giderici (yuva gömmesi yok), ε tahmini."""
    ad = "difuzyon"

    def __init__(self, d=64, kat=3, bas=4, dropout=0.1, T=100, S=25):
        super().__init__()
        self.T, self.S = T, S
        self.kosul = KosulKodlayici(d, kat, bas, dropout)
        self.x = nn.Linear(2, d)
        self.zaman = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.d = d
        dec = nn.TransformerDecoderLayer(d, bas, 2 * d, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, kat)
        self.cikis = nn.Linear(d, 2)
        nn.init.zeros_(self.cikis.weight)
        s = torch.linspace(0, T, T + 1) / T
        ab = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("ab", (ab / ab[0]).clamp(1e-5, 1.0))   # ᾱ_0..ᾱ_T

    def eps(self, xt, t, a, a_pad, top, tur, y_pad=None):
        m, mp = self.kosul(a, a_pad, top, tur)
        h = self.x(xt) + self.zaman(_zaman_gomme(t, self.d))[:, None] + self.kosul.tur(tur)[:, None]
        h = self.dec(h, m, tgt_key_padding_mask=y_pad, memory_key_padding_mask=mp)
        return self.cikis(h)

    def kayip(self, D, cihaz):
        a, pad, top, tur = _girdi(D, cihaz)
        x0 = torch.as_tensor(D["y"] / OLCEK * 2 - 1, dtype=torch.float32, device=cihaz)
        ym = torch.as_tensor(D["y_m"], device=cihaz)
        t = torch.randint(1, self.T + 1, (len(x0),), device=cihaz)
        ab = self.ab[t][:, None, None]
        e = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * e
        tah = self.eps(xt, t, a, pad, top, tur, ~ym)
        return (((tah - e) ** 2).sum(-1) * ym).sum() / ym.sum()

    @torch.no_grad()
    def uret(self, D, cihaz, K=20, tohum=None):
        """K örnek: [N,K,10,2] metre (DDIM, η=0, S adım)."""
        self.eval()
        a, pad, top, tur = _girdi(D, cihaz)
        N = len(a)
        g = torch.Generator(device=cihaz).manual_seed(tohum) if tohum is not None else None
        rep = lambda z: z.repeat_interleave(K, 0)
        a, pad, top, tur = rep(a), rep(pad), rep(top), rep(tur)
        x = torch.randn(N * K, N_SD, 2, device=cihaz, generator=g)
        adim = torch.linspace(self.T, 0, self.S + 1, device=cihaz).round().long()
        for t, tn in zip(adim[:-1], adim[1:]):
            ab, abn = self.ab[t], self.ab[tn]
            e = self.eps(x, t.repeat(len(x)), a, pad, top, tur)
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1.5, 1.5)
            x = abn.sqrt() * x0 + (1 - abn).sqrt() * e
        x = (x.clamp(-1, 1) + 1) / 2 * torch.tensor(OLCEK, dtype=torch.float32, device=cihaz)
        return x.reshape(N, K, N_SD, 2).cpu().numpy()


MODELLER = {"transformer": KornerTransformer, "difuzyon": KornerDifuzyon}


# ---------------------------------------------------------------- durdurulabilir eğitim
def doguma(model, D, cihaz, K, tohum=0) -> dict:
    """Doğrulama özeti: ort / min hata (minK yalnız K>1)."""
    tah = model.uret(D, cihaz, K=K, tohum=tohum) if K > 1 else model.uret(D, cihaz)
    h = hata_tablosu(tah, D)
    return dict(ort=float(np.nanmean(h)), min=float(np.nanmean(h.min(1))))


def egit_kat(ad, Dtr, Dva, ckpt: Path, durdur: Path, tohum=0, epoch=200, batch=64, lr=3e-4, sabir=40, secim_her=5,
             secim_K=4, cihaz="cpu", ilerleme=True, hooks=None, ckpt_her=10, model_kw=None):
    """Bir model × kat eğitimi; epoch sonlarında `durdur` dosyası varsa checkpoint yazıp `Durduruldu` fırlatır; `ckpt` varsa
    oradan sürdürür. Seçim: doğrulama ortADE (yalnız `secim_her` epoch'ta; difüzyonda K=secim_K örnek, sabit tohum)."""
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    model = MODELLER[ad](**(model_kw or {})).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n = len(Dtr["tur"])
    durum = dict(ep=0, en_iyi=float("inf"), en_iyi_ep=-1, en_iyi_agirlik=None, gunluk=[])
    if ckpt.exists():
        c = torch.load(ckpt, map_location=cihaz, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); durum = c["durum"]
        torch.set_rng_state(c["rng"].cpu()); np.random.set_state(c["np_rng"])
        if cihaz != "cpu" and c.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(c["cuda_rng"].cpu())
        if ilerleme:
            print(f"  [{ad}] checkpoint'ten sürdürülüyor: epoch {durum['ep']}", flush=True)

    def yaz():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), durum=durum, rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                        cuda_rng=torch.cuda.get_rng_state() if cihaz != "cpu" else None), ckpt.with_suffix(".tmp"))
        os.replace(ckpt.with_suffix(".tmp"), ckpt)

    while durum["ep"] < epoch:
        ep = durum["ep"]
        model.train()
        sira = torch.randperm(n).numpy()
        toplam, adim = 0.0, 0
        for i in range(0, n, batch):
            b = altkume(Dtr, sira[i:i + batch])
            k = model.kayip(b, cihaz)
            opt.zero_grad(set_to_none=True)
            k.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            toplam, adim = toplam + float(k.detach()), adim + 1
        satir = dict(epoch=ep, egitim_kayip=toplam / adim)
        if (ep + 1) % secim_her == 0 or ep + 1 == epoch:
            m = doguma(model, Dva, cihaz, secim_K if ad == "difuzyon" else 1)
            satir["dogrulama_ortADE"] = m["ort"]
            if m["ort"] < durum["en_iyi"]:
                durum.update(en_iyi=m["ort"], en_iyi_ep=ep, en_iyi_agirlik=copy.deepcopy(model.state_dict()))
        durum["gunluk"].append(satir)
        durum["ep"] = ep + 1
        if ilerleme and "dogrulama_ortADE" in satir:
            print(f"  [{ad}] epoch {ep + 1}/{epoch}: kayıp {satir['egitim_kayip']:.3f} doğrulama ortADE {satir['dogrulama_ortADE']:.3f} "
                  f"(en iyi {durum['en_iyi']:.3f} @ {durum['en_iyi_ep'] + 1})", flush=True)
        if hooks:
            hooks(durum["ep"])
        if durdur.exists():
            yaz()
            raise Durduruldu(f"DURDUR görüldü: epoch {durum['ep']} sonrası checkpoint yazıldı ({ckpt})")
        if durum["ep"] % ckpt_her == 0:
            yaz()
        if durum["en_iyi_ep"] >= 0 and ep - durum["en_iyi_ep"] >= sabir and (ep + 1) % secim_her == 0:
            break
    model.load_state_dict(durum["en_iyi_agirlik"])
    return model, durum


# ---------------------------------------------------------------- veri ve sonuç yazımı
import csv  # noqa: E402

from ghostdef.data import korner as _korner  # noqa: E402

SONUC = Path(__file__).resolve().parents[1] / "outputs" / "sonuclar"
CIKTI = Path(__file__).resolve().parents[1] / "outputs" / "korner"
TURLER = {0: "korner", 1: "serbest"}


def veri_yukle():
    """(PFF tensörleri, IDSSE tensörleri, kat listesi). Katlar PFF maç gruplarıdır; `dog`/`egt` satır indisleri."""
    P = tensorle({k: v for k, v in np.load(_korner.KOK / "pff.npz").items()})
    I = tensorle({k: v for k, v in np.load(_korner.KOK / "idsse.npz").items()})
    katlar = []
    for k in pff_katlari(P["mac"]):
        katlar.append(dict(egt=np.flatnonzero(np.isin(P["mac"], k["egitim"])), dog=np.flatnonzero(np.isin(P["mac"], k["dogrulama"]))))
    return P, I, katlar


def sonuc_satirlari(kat, model, veri, D, tah) -> tuple:
    """tahmin [N,K,10,2] → (CSV satırları [tür × {tum, gorunur}], hata dizisi [N,K])."""
    h = hata_tablosu(tah, D)
    hg = hata_tablosu(tah, D, "gor") if veri == "pff_dog" else None
    satir = []
    for tur, tad in TURLER.items():
        k = np.flatnonzero(D["tur"] == tur)
        if len(k) == 0:
            continue
        Dk = altkume(D, k)
        r = dict(kat=kat, model=model, veri=veri, tur=tad, n=len(k), ortADE=float(np.nanmean(h[k])),
                 minK=float(np.nanmean(h[k].min(1))) if tah.shape[1] > 1 else float("nan"),
                 ortADE_gorunur=float(np.nanmean(hg[k])) if hg is not None else float("nan"))
        r.update(gercekcilik(tah[k], Dk))
        satir.append(r)
    return satir, h


def csv_yaz(yol: Path, satirlar: list):
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in satirlar for k in r)), restval="")
        w.writeheader()
        w.writerows(satirlar)


def kat_degerlendir(kat, ad, P, I, dog_idx, tah_fn, klasor: Path = SONUC):
    """tah_fn(D) → [N,K,10,2]; PFF doğrulama kümesi + IDSSE; CSV + kümelenmiş hata dizileri yazılır."""
    Dv = altkume(P, dog_idx)
    s1, h1 = sonuc_satirlari(kat, ad, "pff_dog", Dv, tah_fn(Dv))
    s2, h2 = sonuc_satirlari(kat, ad, "idsse", I, tah_fn(I))
    csv_yaz(klasor / f"korner_kat{kat}_{ad}.csv", s1 + s2)
    CIKTI.mkdir(parents=True, exist_ok=True)
    np.savez(CIKTI / f"hata_{ad}_kat{kat}.npz", pff=h1, pff_idx=dog_idx, idsse=h2)
    return s1 + s2
