"""AS3 sağlamlık bozulmaları (plan docs/plans/2026-12-05-as3-saglamlik.md).

Yalnız GİRİŞ bozulur: hücum oyuncuları; kurulum B'de ayrıca savunmanın ilk H karesi (`savunma_gecmis`).
Top ve hedef dokunulmaz; A'da savunma maskesi (metrik maskesi) değişmez, B'de yalnız ilk H karesi.

- Kamera maskesi: StatsBomb 360 gerçek yayın kamerası poligonları (`kamera_alanlari.npz`), topa göre göreli
  biçim pencere boyunca topla taşınır. IDSSE'nin ana kamera tarafı bilinmediği için poligon pencere başına %50
  180° döndürülür (pencere hücum yönüne göre zaten döndürülmüş olabilir → yön bilgisi bu durumda işe yaramaz).
- OU gürültüsü: eksen başına durağan std σ, zaman sabiti τ (10 Hz).
Oyuncu sırası şablondan bağımsızdır (ilk kare konumuna göre kanonik sıra) → aynı tohumla her model, kendi şablon
sıralamasından bağımsız olarak birebir aynı bozuk girdiyi görür.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from matplotlib.path import Path as MPath

from .data.ortak_format import N_TAKIM, SAHA_X, SAHA_Y
from .data.pencere import VERI_KOK

HZ = 10
MEDYAN_NORM = np.sqrt(2 * np.log(2))   # 2B izotrop normalde |e| medyanı = σ·√(2 ln 2)
SIGMA_G = 2.5 / MEDYAN_NORM            # m; PFF–360 VISIBLE medyan farkı 2,5 m (kayma düzeltilmiş)
SIGMA_TAHMIN = 4.3 / MEDYAN_NORM       # m; kadraj kenarı ESTIMATED ≈4,3 m (kadraj dışı için alt sınır)
KAYMA_Y = 1.5                          # m; PFF–360 sabit y kayması
YAKINLIK_M = 10.0                      # kütüphaneden, topu pencerenin ilk karesindeki topa bu kadar yakın kareler
KAMERA_NPZ = VERI_KOK / "statsbomb" / "kamera_alanlari.npz"


@dataclass(frozen=True)
class Kosul:
    ad: str
    sigma: float = 0.0          # SIGMA_G çarpanı
    tau: float = 1.0            # s
    kamera: str | None = None   # None | "gizle" | "tahmin"
    kayma: bool = False
    yumusat: bool = False       # gürültüden sonra Savitzky–Golay (izleyicinin yumuşatmasının taklidi; ek koşul 2026-12-05)


SG_PENCERE, SG_DERECE = 11, 2   # 1,1 s, ikinci derece; pencere içinde (geçmiş + gelecek hücum) uçlar 'interp'

KOSULLAR = [Kosul("temiz"),
            *[Kosul(f"G{s:g}", s) for s in (0.25, 0.5, 1, 2)],
            Kosul("G1_tau0.2", 1, 0.2), Kosul("G1_tau5", 1, 5), Kosul("G1_kayma", 1, kayma=True),
            Kosul("K_gizle", kamera="gizle"), Kosul("K_tahmin", kamera="tahmin"),
            Kosul("KG", 1, kamera="tahmin"),
            Kosul("temiz_SG", yumusat=True), Kosul("G0.5_SG", 0.5, yumusat=True), Kosul("G1_SG", 1, yumusat=True),
            Kosul("KG_SG", 1, kamera="tahmin", yumusat=True)]


def ou(rng, sekil, tau: float) -> np.ndarray:
    """Birim durağan std'li OU süreci; zaman ekseni 1 (sekil = [B,L,...])."""
    a = np.exp(-1.0 / (HZ * tau))
    e = rng.standard_normal(sekil)
    z = np.empty(sekil)
    z[:, 0] = e[:, 0]
    for t in range(1, sekil[1]):
        z[:, t] = a * z[:, t - 1] + np.sqrt(1 - a * a) * e[:, t]
    return z


class KameraKutuphanesi:
    """Topu içeren geçerli 360 poligonları; `sec` pencere başına (döndür, kütüphane indisi) seçer."""

    def __init__(self, yol: Path = KAMERA_NPZ):
        z = np.load(yol)
        bas, xy, top = z["poligon_bas"], z["poligon_xy"], z["top"]
        aday = np.flatnonzero((np.diff(bas) >= 3) & np.isfinite(top).all(1) & np.isfinite(z["t_pff"]))
        ic = [MPath(xy[bas[i]:bas[i + 1]]).contains_point(top[i]) for i in aday]
        self.idx = aday[np.array(ic)]
        self.bas, self.xy, self.top = bas, xy, top

    def goreli(self, i: int, dondur: bool) -> np.ndarray:
        p = self.xy[self.bas[i]:self.bas[i + 1]] - self.top[i]
        return -p if dondur else p

    def sec(self, top0: np.ndarray, rng) -> list:
        """top0 [B,2] (pencere koordinatı, m) → [(döndür, indis)]."""
        saha = np.array([SAHA_X, SAHA_Y])
        kt = self.top[self.idx]
        secim = []
        for b in range(len(top0)):
            dondur = bool(rng.random() < 0.5)
            d = np.linalg.norm((saha - kt if dondur else kt) - top0[b], axis=1)
            yakin = np.flatnonzero(d < YAKINLIK_M)
            j = rng.choice(yakin) if len(yakin) else int(np.argmin(d))
            secim.append((dondur, int(self.idx[j])))
        return secim


def kanonik_sira(pos0: np.ndarray, var0: np.ndarray) -> np.ndarray:
    """[B,22] — takım içinde ilk kare (x, y)'ye göre sıra (yoksa sona); şablon sırasından bağımsız."""
    sira = np.empty(pos0.shape[:2], dtype=np.int64)
    for b0 in (0, N_TAKIM):
        x = np.where(var0[:, b0:b0 + N_TAKIM], pos0[:, b0:b0 + N_TAKIM, 0], np.inf)
        y = np.where(var0[:, b0:b0 + N_TAKIM], pos0[:, b0:b0 + N_TAKIM, 1], np.inf)
        sira[:, b0:b0 + N_TAKIM] = b0 + np.stack([np.lexsort((y[i], x[i])) for i in range(len(x))])
    return sira


def boz(yigin: dict, kosul: Kosul, kut: KameraKutuphanesi | None = None, tohum: int = 0,
        secim: list | None = None) -> dict:
    """Bozulmuş kopya (CPU tensörleri). `secim`: önceden `kut.sec` ile seçilmiş kamera (aynı maçta önbellek)."""
    if kosul.ad == "temiz":
        return yigin
    y = {k: v.clone() for k, v in yigin.items()}
    hucum, hedef, mask = y["hucum"].numpy(), y["hedef"].numpy(), y["mask"].numpy()
    top = y["top"].numpy()[..., :2]
    B, L = mask.shape[:2]
    B_kurulum = "savunma_gecmis" in y
    H = y["savunma_gecmis"].shape[1] if B_kurulum else 0
    pos = np.concatenate([hucum, hedef], axis=2).astype(np.float64)   # [B,L,22,2]
    var = mask[..., :2 * N_TAKIM].copy()
    sira = kanonik_sira(pos[:, 0], var[:, 0])

    rng_yon = np.random.default_rng([tohum, 0])
    if secim is None and kut is not None:
        secim = kut.sec(top[:, 0], rng_yon)
    gor = np.ones((B, L, 2 * N_TAKIM), dtype=bool)
    if kosul.kamera:
        for b, (dondur, i) in enumerate(secim):
            rel = (pos[b] - top[b][:, None]).reshape(-1, 2)
            gor[b] = MPath(kut.goreli(i, dondur)).contains_points(rel).reshape(L, -1)

    z = np.zeros_like(pos)
    if kosul.sigma > 0 or kosul.kamera == "tahmin":
        zk = ou(np.random.default_rng([tohum, 2]), (B, L, 2 * N_TAKIM, 2), kosul.tau)
        np.put_along_axis(z, sira[:, None, :, None].repeat(L, 1).repeat(2, 3), zk, axis=2)
    sig = np.full((B, L, 2 * N_TAKIM), kosul.sigma * SIGMA_G)
    if kosul.kamera == "tahmin":
        sig = np.where(gor, sig, SIGMA_TAHMIN)
    pos = pos + z * sig[..., None]
    if kosul.yumusat:   # B'de yalnız ilk H kare girişe gider → geçmiş ayrı süzülür (gelecek kareler sızmasın)
        from scipy.signal import savgol_filter
        sg = lambda a: savgol_filter(a, SG_PENCERE, SG_DERECE, axis=1, mode="interp")
        pos[:, :, :N_TAKIM] = sg(pos[:, :, :N_TAKIM])
        if B_kurulum:
            pos[:, :H, N_TAKIM:] = sg(pos[:, :H, N_TAKIM:])
    if kosul.kayma:
        isaret = np.array([-1.0 if d else 1.0 for d, _ in secim]) if secim else np.ones(B)
        pos[..., 1] += KAYMA_Y * isaret[:, None, None]
    gizli = (~gor) & var if kosul.kamera == "gizle" else np.zeros_like(var)
    pos[gizli] = 0.0

    y["hucum"] = torch.from_numpy(np.where(var[..., :N_TAKIM, None], pos[..., :N_TAKIM, :], hucum)
                                  .astype(np.float32))
    m = mask.copy()
    m[..., :N_TAKIM] &= ~gizli[..., :N_TAKIM]
    if B_kurulum:
        g = np.where(var[:, :H, N_TAKIM:, None], pos[:, :H, N_TAKIM:], hedef[:, :H])
        y["savunma_gecmis"] = torch.from_numpy(g.astype(np.float32))
        m[:, :H, N_TAKIM:2 * N_TAKIM] &= ~gizli[:, :H, N_TAKIM:]
    y["mask"] = torch.from_numpy(m)
    if "gorunur" in y:
        y["gorunur"] = y["gorunur"] & y["mask"]
    return y
