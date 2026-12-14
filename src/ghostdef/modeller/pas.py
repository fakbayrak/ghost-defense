"""Pas isabet modeli (plan 2026-12-14-pas-modeli, adım 3): bölme, el yapımı özellikler, jeton üretimi, Transformer, sıcaklık.

Tablolar `ghostdef.data.pas.yukle` çıktısıdır (hücum +x, metre 105×68, yuva 0–10 pasörün takımı, 11–21 rakip).
`hedefsiz=True`: hedef konumuna bağlı her girdi çıkarılır (SB `end_location` başarısızda kesilme yeri → etiket sızıntısı).
"""
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch import nn

from ..data.ortak_format import SAHA_X, SAHA_Y

BUYUK = 50.0          # eksik rakipte en yakın uzaklık yerine (+ `rakip_yok` göstergesi)
KALE = np.array([SAHA_X, SAHA_Y / 2])
N_KAT = 8
N_DOGRULAMA_MAC = 8


# ---------------------------------------------------------------- veri / bölme
def hazirla(d: dict, kaynak: str) -> tuple[dict, np.ndarray]:
    """PFF'de `hedef_xy` NaN satırlarını çıkarır. Dönüş: (tablo, özgün satır indisleri)."""
    tut = np.ones(len(d["etiket"]), bool)
    if kaynak == "pff":
        tut = ~np.isnan(d["hedef_xy"]).any(1)
    idx = np.flatnonzero(tut)
    return {k: v[idx] for k, v in d.items()}, idx


def pff_mac(d: dict, kaynak: str) -> np.ndarray:
    """Satırın PFF maç kimliği (bölme anahtarı)."""
    return np.asarray(d["mac_id"] if kaynak == "pff" else d["pff_mac_id"]).astype(str)


def kat_ata(maclar, n_kat: int = N_KAT, tohum: int = 0) -> dict:
    """PFF maç kimliği → kat (0..n_kat-1); maçlar sabit tohumla karıştırılıp eşit bölünür."""
    m = np.array(sorted(set(maclar)))
    np.random.default_rng(tohum).shuffle(m)
    return {str(x): k for k, parca in enumerate(np.array_split(m, n_kat)) for x in parca}


def dogrulama_maclari(egitim_maclari, kat: int, n: int = N_DOGRULAMA_MAC, tohum: int = 0) -> set:
    m = np.array(sorted(set(egitim_maclari)))
    return set(map(str, np.random.default_rng(tohum + 1000 + kat).choice(m, n, replace=False)))


# ---------------------------------------------------------------- özellikler
def _segmente_uzaklik(P, H, Q):
    """Q [N,K,2] noktalarının P→H doğru parçasına uzaklığı [N,K]."""
    d = H - P
    t = ((Q - P[:, None]) * d[:, None]).sum(-1) / np.maximum((d ** 2).sum(-1), 1e-9)[:, None]
    yakin = P[:, None] + np.clip(t, 0, 1)[..., None] * d[:, None]
    return np.linalg.norm(Q - yakin, axis=-1)


def kategoriler(d: dict, alan: str, en_az: int = 500) -> list:
    """Sıklığı ≥ en_az olan değerler (etiketten bağımsız); gerisi 'diğer'."""
    v, c = np.unique(d[alan], return_counts=True)
    return [str(x) for x, n in zip(v, c) if n >= en_az]


def _onehot(deger, kat: list) -> np.ndarray:
    deger = np.asarray(deger).astype(str)
    cikti = np.stack([deger == k for k in kat], 1).astype(np.float32)
    return np.concatenate([cikti, (~cikti.astype(bool).any(1))[:, None].astype(np.float32)], 1)


def ozellikler(d: dict, kaynak: str, kat: dict, hedefsiz: bool = False) -> tuple[np.ndarray, list]:
    """El yapımı özellik matrisi [N,F] (NaN yok) ve adları. `kat`: {'yukseklik': [...], 'govde': [...]}."""
    P, H = d["pasor_xy"], d["hedef_xy"]
    Q = d["oyuncu_xy"][:, 11:]
    var = d["oyuncu_var"][:, 11:]
    Qn = np.nan_to_num(Q)
    kolon = {}
    fark = H - P
    uz = np.linalg.norm(fark, axis=1)
    kolon["pas_uzaklik"] = uz
    kolon["aci_cos"] = fark[:, 0] / np.maximum(uz, 1e-9)
    kolon["aci_sin"] = fark[:, 1] / np.maximum(uz, 1e-9)
    kolon["pasor_x"], kolon["pasor_y"] = P[:, 0], P[:, 1]
    kolon["hedef_x"], kolon["hedef_y"] = H[:, 0], H[:, 1]

    def en_yakin(nokta):
        dist = np.where(var, np.linalg.norm(Qn - nokta[:, None], axis=-1), np.inf).min(1)
        return np.where(np.isfinite(dist), dist, BUYUK)

    seg = np.where(var, _segmente_uzaklik(P, H, Qn), np.inf)
    kolon["hedef_en_yakin_rakip"] = en_yakin(H)
    kolon["pasor_en_yakin_rakip"] = en_yakin(P)
    kolon["koridor_2m"] = (seg <= 2.0).sum(1)
    kolon["koridor_5m"] = (seg <= 5.0).sum(1)
    en = seg.min(1)
    kolon["cizgi_en_yakin_rakip"] = np.where(np.isfinite(en), en, BUYUK)
    kolon["hedef_kale_uzaklik"] = np.linalg.norm(H - KALE, axis=1)
    kolon["orta"] = d["ortada"].astype(float)
    kolon["rakip_yok"] = (~var.any(1)).astype(float)
    if kaynak == "pff":
        g = d["oyuncu_gorunur"][:, 11:] & var
        kolon["gorunur_rakip_oran"] = g.sum(1) / np.maximum(var.sum(1), 1)
    else:
        kolon["kadraj_oyuncu_sayisi"] = d["oyuncu_var"].sum(1)
    ad = list(kolon)
    X = np.stack([kolon[a] for a in ad], 1).astype(np.float32)
    if hedefsiz:
        hedefli = {"pas_uzaklik", "aci_cos", "aci_sin", "hedef_x", "hedef_y", "hedef_en_yakin_rakip", "koridor_2m",
                   "koridor_5m", "cizgi_en_yakin_rakip", "hedef_kale_uzaklik"}
        tut = [i for i, a in enumerate(ad) if a not in hedefli]
        X, ad = X[:, tut], [ad[i] for i in tut]
    yuk, gov = _onehot(d["yukseklik"], kat["yukseklik"]), _onehot(d["govde"], kat["govde"])
    return np.concatenate([X, yuk, gov], 1), ad + [f"yuk_{i}" for i in range(yuk.shape[1])] + [f"govde_{i}" for i in range(gov.shape[1])]


def jetonlar(d: dict, kaynak: str, kat: dict, hedefsiz: bool = False):
    """Transformer girdisi: oyuncu jetonları [N,22,13], oyuncu maskesi [N,22] (True = dolu), pas jetonu [N,Fp]."""
    P, H = d["pasor_xy"], d["hedef_xy"]
    var = d["oyuncu_var"]
    xy = np.nan_to_num(d["oyuncu_xy"])
    gp, gh = xy - P[:, None], xy - H[:, None]
    gorunur = d["oyuncu_gorunur"] if kaynak == "pff" else np.ones_like(var)
    hedef_bayrak = d["oyuncu_hedef"] if kaynak == "pff" else np.zeros_like(var)
    hs = 0.0 if hedefsiz else 1.0
    oy = np.concatenate([
        xy / [SAHA_X, SAHA_Y], gp / 30, np.linalg.norm(gp, axis=-1, keepdims=True) / 30,
        hs * gh / 30, hs * np.linalg.norm(gh, axis=-1, keepdims=True) / 30,
        np.stack([d["oyuncu_arkadas"], d["oyuncu_kaleci"], d["oyuncu_pasor"], hs * hedef_bayrak, gorunur], -1)], -1).astype(np.float32)
    oy = np.where(var[..., None], oy, 0.0).astype(np.float32)
    fark = H - P
    uz = np.linalg.norm(fark, axis=1, keepdims=True)
    pas = np.concatenate([
        P / [SAHA_X, SAHA_Y], hs * H / [SAHA_X, SAHA_Y], hs * uz / 50, hs * fark / np.maximum(uz, 1e-9),
        d["ortada"][:, None].astype(np.float32), _onehot(d["yukseklik"], kat["yukseklik"]), _onehot(d["govde"], kat["govde"])], 1)
    return oy, var.copy(), pas.astype(np.float32)


# ---------------------------------------------------------------- Transformer
class PasTransformer(nn.Module):
    """Oyuncu jetonları + bir pas jetonu → tek logit; eksik yuvalar `key_padding_mask` ile dışlanır."""

    def __init__(self, f_oyuncu: int, f_pas: int, d: int = 64, katman: int = 3, kafa: int = 4, ileri: int = 128, dropout: float = 0.1):
        super().__init__()
        self.oy, self.pas = nn.Linear(f_oyuncu, d), nn.Linear(f_pas, d)
        self.kodlayici = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, kafa, ileri, dropout, batch_first=True, norm_first=True),
            katman, enable_nested_tensor=False)
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, oy, maske, pas):
        x = torch.cat([self.pas(pas)[:, None], self.oy(oy)], 1)
        bos = torch.cat([torch.zeros_like(maske[:, :1]), ~maske], 1)      # True = yok say
        return self.cikis(self.kodlayici(x, src_key_padding_mask=bos)[:, 0]).squeeze(-1)


def transformer_egit(tr: tuple, dog: tuple, cihaz, tohum: int = 0, batch: int = 512, lr: float = 1e-3, en_cok: int = 40,
                     sabir: int = 5, log=None) -> PasTransformer:
    """tr/dog = (oy, maske, pas, y) NumPy; erken durdurma doğrulama log-loss'uyla; en iyi ağırlıklar yüklenir."""
    torch.manual_seed(tohum)
    g = torch.Generator().manual_seed(tohum)
    T = lambda dizi: [torch.as_tensor(a).to(cihaz) for a in dizi]
    (oy, mk, ps, y), (voy, vmk, vps, vy) = T(tr), T(dog)
    model = PasTransformer(oy.shape[-1], ps.shape[-1]).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    kayip = nn.BCEWithLogitsLoss()
    en_iyi, durum, en_iyi_ep = np.inf, None, 0
    for ep in range(en_cok):
        model.train()
        for b in torch.randperm(len(y), generator=g).split(batch):
            b = b.to(cihaz)
            opt.zero_grad()
            kayip(model(oy[b], mk[b], ps[b]), y[b].float()).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        dl = float(nn.functional.binary_cross_entropy_with_logits(logit_tahmin(model, (voy, vmk, vps)), vy.float()))
        if log:
            log(f"    ep {ep:2d} dog_ll {dl:.4f}")
        if dl < en_iyi:
            en_iyi, en_iyi_ep, durum = dl, ep, {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - en_iyi_ep >= sabir:
            break
    model.load_state_dict(durum)
    return model


@torch.no_grad()
def logit_tahmin(model, girdi: tuple, batch: int = 4096) -> torch.Tensor:
    """girdi = (oy, maske, pas) (tensör ya da NumPy); logit tensörü model cihazında döner."""
    model.eval()
    cihaz = next(model.parameters()).device
    g = [torch.as_tensor(a).to(cihaz) for a in girdi]
    return torch.cat([model(*(a[i:i + batch] for a in g)) for i in range(0, len(g[0]), batch)])


# ---------------------------------------------------------------- sıcaklık ölçekleme
def logit_den(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def sicaklik_bul(logit, y) -> float:
    """Doğrulama BCE'sini en aza indiren T (σ(logit/T)); aralık [0,2, 5] T=1'i içerir → doğrulamada kötüleşmez."""
    z, y = np.asarray(logit, float), np.asarray(y, float)

    def bce(lt):
        p = np.clip(sigmoid(z / np.exp(lt)), 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    r = minimize_scalar(bce, bounds=(np.log(0.2), np.log(5.0)), method="bounded")
    return float(np.exp(r.x)) if bce(r.x) <= bce(0.0) else 1.0
