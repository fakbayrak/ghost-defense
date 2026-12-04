"""Difüzyon hayalet modeli (plan docs/plans/2026-12-03-difuzyon.md).

Omurga `HayaletTransformer` (aynı jetonlar, ayrışık dikkat). Savunmanın ürettiği kareler (A: hepsi, B: H'den sonrası)
bir tabana göre artık olarak B-spline katsayı uzayında gürültülenir: c [B,k,11,2], yörünge = taban + ÖLÇEK · B c
(normalize koordinat). Taban A'da saha ortası, B'de sabit hız uzatması (Transformer-B ile aynı fikir). Gürültü
katsayılarda olduğu için ara adımlar ve örnekler kendiliğinden pürüzsüz (titreme yapısal olarak yok).

Denoiser: gürültülü yörünge savunma jetonlarına girer ("veri var" biti 1, "görünür" 0; gerçek savunma maskesi girmez),
gürültü seviyesi gömmesi `ek` yoluyla her jetona eklenir; kare başına çıkış B⁺ ile katsayıya izdüşürülür.
`tahmin`: "x0" çıkış = temiz katsayı; "v" çıkış = v, x0 = √ᾱ c_t − √(1−ᾱ) v.

Eğitim (`train`): rastgele t ile temiz yörünge tahmini [B,1,L,11,2] metre → `egit()`'in Öklid kaybı (x0 kaybı).
Çıkarım (`eval`): K örnek, S adımlı DDIM (η = 0) → [B,K,L,11,2]. Kosinüs çizelgesi, T adım.
"""
import math

import torch
from torch import nn

from ..baseline.basit import SabitHiz
from ..data.pencere import denormalize, normalize
from .transformer import SAV, TABAN_K, HayaletTransformer, jeton_ozellikleri, spline_taban

# Artık ölçeği (normalize birim): A'da savunma konumunun saha ortasına göre yayılımı ~0,2; B'de sabit hızdan sapma
# 3 s'de birkaç metre (~0,03). Gürültü std 1 olduğundan sinyal ~1 olsun diye.
OLCEK = {"A": 0.2, "B": 0.03}


def kosinus_abar(T: int, s: float = 0.008) -> torch.Tensor:
    """ᾱ_t, t = 1..T (Nichol & Dhariwal 2021), [T]."""
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    return torch.tensor([f(t) / f(0) for t in range(1, T + 1)]).clamp(1e-5, 0.9999)


class ZamanGomme(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, t):
        yari = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(yari, device=t.device) / yari)
        a = t.float()[:, None] * f[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], -1))


class HayaletDifuzyon(HayaletTransformer):
    def __init__(self, kurulum: str = "A", d: int = 128, baslik: int = 4, blok: int = 4, ff: int = 256,
                 dropout: float = 0.1, kare: int = 50, savunma_etkilesim: bool = True, tahmin: str = "x0",
                 T: int = 100, K: int = 20, S: int = 10):
        super().__init__(kurulum, d, baslik, blok, ff, dropout, kare, savunma_etkilesim)
        if tahmin not in ("x0", "v"):
            raise ValueError(f"tahmin 'x0' veya 'v' olmalı, {tahmin!r} verildi")
        self.ayar.update(tahmin=tahmin, T=T, K=K, S=S)
        self.tahmin, self.T, self.K, self.S = tahmin, T, K, S
        self.olcek = OLCEK[kurulum]
        self.zaman_gomme = ZamanGomme(d)
        nn.init.zeros_(self.cikis.bias)   # artık: başta tabanda
        self.register_buffer("abar", kosinus_abar(T), persistent=False)
        self._taban = {}

    def taban_matrisleri(self, n: int, cihaz):
        """(B [n,k], B⁺ [k,n]); düğüm aralığı A'daki (TABAN_K / kare) ile aynı."""
        if (n, cihaz) not in self._taban:
            k = max(4, round(TABAN_K * n / self.kare.num_embeddings))
            B, Bp = spline_taban(n, k)
            self._taban[n, cihaz] = (torch.from_numpy(B).float().to(cihaz), torch.from_numpy(Bp).float().to(cihaz))
        return self._taban[n, cihaz]

    def taban(self, yigin):
        """(bas, taban [B,n,11,2] normalize): üretilen ilk kare ve artığın tabanı."""
        hucum = yigin["hucum"]
        if self.kurulum == "A":
            B, L = hucum.shape[:2]
            return 0, torch.full((B, L, 11, 2), 0.5, device=hucum.device)
        H = yigin["savunma_gecmis"].shape[1]
        return H, normalize(SabitHiz().tahmin(yigin)[:, 0, H:].float())

    def x0_tahmini(self, yigin, c_t, t, bas, taban):
        Bm, Bp = self.taban_matrisleri(taban.shape[1], c_t.device)
        x_t = taban + self.olcek * torch.einsum("nk,bkac->bnac", Bm, c_t)
        oz = jeton_ozellikleri(yigin, self.kurulum)
        oz[:, bas:, SAV, :2] = x_t.to(oz.dtype)
        oz[:, bas:, SAV, 3] = 1.0
        oz[:, bas:, SAV, 4] = 0.0
        h = self.kodla(yigin, self.zaman_gomme(t), oz)
        with torch.autocast(h.device.type, enabled=False):
            cik = torch.einsum("kn,bnac->bkac", Bp, self.cikis(h[:, bas:]))
            if self.tahmin == "x0":
                return cik
            a = self.abar[t][:, None, None, None]
            return a.sqrt() * c_t - (1 - a).sqrt() * cik

    def yorunge(self, yigin, c0, taban) -> torch.Tensor:
        """Katsayı → [B,L,11,2] metre (B'de gözlenen geçmiş aynen başta)."""
        Bm, _ = self.taban_matrisleri(taban.shape[1], c0.device)
        x = denormalize(taban + self.olcek * torch.einsum("nk,bkac->bnac", Bm, c0))
        return x if self.kurulum == "A" else torch.cat([yigin["savunma_gecmis"].to(x.dtype), x], 1)

    def forward(self, yigin) -> torch.Tensor:
        bas, taban = self.taban(yigin)
        Bm, Bp = self.taban_matrisleri(taban.shape[1], taban.device)
        n_b = taban.shape[0]
        if self.training:
            m = yigin["mask"][:, bas:, SAV, None].to(taban.dtype)
            r0 = (normalize(yigin["hedef"][:, bas:].float()) - taban) / self.olcek * m   # eksik oyuncu: artık 0
            c0 = torch.einsum("kn,bnac->bkac", Bp, r0)
            t = torch.randint(0, self.T, (n_b,), device=c0.device)
            a = self.abar[t][:, None, None, None]
            c_t = a.sqrt() * c0 + (1 - a).sqrt() * torch.randn_like(c0)
            return self.yorunge(yigin, self.x0_tahmini(yigin, c_t, t, bas, taban), taban)[:, None]
        adimlar = torch.linspace(self.T - 1, 0, self.S).round().long().unique_consecutive().tolist()
        ornekler = []
        for _ in range(self.K):   # K ayrı örnek: bellek deterministik modelle aynı
            c = torch.randn(n_b, Bp.shape[0], 11, 2, device=taban.device)
            for i, t in enumerate(adimlar):
                tt = torch.full((n_b,), t, device=c.device, dtype=torch.long)
                c0 = self.x0_tahmini(yigin, c, tt, bas, taban)
                if i + 1 < len(adimlar):
                    a, a_on = self.abar[t], self.abar[adimlar[i + 1]]
                    eps = (c - a.sqrt() * c0) / (1 - a).sqrt()
                    c = a_on.sqrt() * c0 + (1 - a_on).sqrt() * eps
            ornekler.append(self.yorunge(yigin, c0, taban)[:, None])
        return torch.cat(ornekler, 1)
