"""Koşullu VAE hayalet modeli (plan docs/plans/2026-11-27-cvae.md).

Omurga `HayaletTransformer` (aynı jetonlar, A/B çıkışı). Sahne düzeyi tek gizil z [B,z]: doğrusal gömmeyle her
jetona eklenir. Öncül p(z | bağlam) ve sonsal q(z | bağlam, gerçek savunma) iki küçük kodlayıcı (zaman + sosyal
katman bloğu, jetonlar üzerinde ortalama → μ, log σ²). Sonsal savunmanın tüm L karesini görür (kurulum B
özelliklerine gerçek hedef konarak); yalnız eğitimde kullanılır.

Eğitim (`model.train()`): sonsaldan tek örnek → [B,1,L,11,2]; `self.ek_kayip` = β · ısınma · max(KL, kl_esik)
(KL sahne başına toplam, batch ortalaması; eşik = AgentFormer tarzı KL tabanı, serbest bit) — `egit()` kayba ekler.
Çıkarım (`eval`): öncülden K örnek → [B,K,L,11,2].
"""
import torch
from torch import nn

from .transformer import N_AJAN, OZELLIK, HayaletTransformer, Katman, jeton_ozellikleri


def kl_gauss(mu_q, lv_q, mu_p, lv_p) -> torch.Tensor:
    """KL(q‖p), köşegen Gauss'lar; son boyutta toplam → [B]."""
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1).sum(-1)


class Kodlayici(nn.Module):
    """Jeton özellikleri [B,L,23,5] → (μ, log σ²) [B,z]."""

    def __init__(self, d, baslik, ff, dropout, kare, z, blok=2):
        super().__init__()
        self.girdi = nn.Linear(OZELLIK, d)
        self.ajan = nn.Embedding(N_AJAN, d)
        self.kare = nn.Embedding(kare, d)
        self.zaman = nn.ModuleList(Katman(d, baslik, ff, dropout) for _ in range(blok))
        self.sosyal = nn.ModuleList(Katman(d, baslik, ff, dropout) for _ in range(blok))
        self.cikis = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * z))

    def forward(self, oz, izin):
        B, L, N, _ = oz.shape
        x = self.girdi(oz) + self.ajan.weight[None, None] + self.kare.weight[:L, None][None]
        d = x.shape[-1]
        for zaman, sosyal in zip(self.zaman, self.sosyal):
            x = zaman(x.transpose(1, 2).reshape(B * N, L, d)).view(B, N, L, d).transpose(1, 2)
            x = sosyal(x.reshape(B * L, N, d), izin).view(B, L, N, d)
        with torch.autocast(x.device.type, enabled=False):
            mu, lv = self.cikis(x.float().mean((1, 2))).chunk(2, -1)
        return mu, lv.clamp(-10, 10)


class HayaletCVAE(HayaletTransformer):
    def __init__(self, kurulum: str = "A", d: int = 128, baslik: int = 4, blok: int = 4, ff: int = 256,
                 dropout: float = 0.1, kare: int = 50, savunma_etkilesim: bool = True, z: int = 32,
                 beta: float = 1.0, kl_esik: float = 0.0, kl_isinma: int = 5, K: int = 20):
        super().__init__(kurulum, d, baslik, blok, ff, dropout, kare, savunma_etkilesim)
        self.ayar.update(z=z, beta=beta, kl_esik=kl_esik, kl_isinma=kl_isinma, K=K)
        self.beta, self.kl_esik, self.kl_isinma, self.K = beta, kl_esik, kl_isinma, K
        self.oncul = Kodlayici(d, baslik, ff, dropout, kare, z)
        self.sonsal = Kodlayici(d, baslik, ff, dropout, kare, z)
        self.z_gomme = nn.Linear(z, d)
        self.kl_carpan, self.ek_kayip, self.son_kl = 1.0, None, float("nan")

    def epoch_basi(self, ep: int):
        """`egit()` her epoch başında çağırır: KL ağırlığı ilk `kl_isinma` epoch'ta doğrusal artar."""
        self.kl_carpan = min(1.0, (ep + 1) / self.kl_isinma) if self.kl_isinma > 0 else 1.0

    def forward(self, yigin) -> torch.Tensor:
        izin = self.sosyal_izin(yigin)
        mu_p, lv_p = self.oncul(jeton_ozellikleri(yigin, self.kurulum), izin)
        if self.training:
            # Sonsal: savunmanın tüm kareleri girdi (B özelliği, geçmiş = gerçek hedef).
            oz_q = jeton_ozellikleri(dict(yigin, savunma_gecmis=yigin["hedef"]), "B")
            mu_q, lv_q = self.sonsal(oz_q, izin)
            z = mu_q + torch.randn_like(mu_q) * (0.5 * lv_q).exp()
            kl = kl_gauss(mu_q, lv_q, mu_p, lv_p).mean()
            self.son_kl = kl.item()
            self.ek_kayip = self.beta * self.kl_carpan * kl.clamp_min(self.kl_esik)
            return super().forward(yigin, self.z_gomme(z))
        coz = super().forward   # (liste kavrayışı içinde argümansız super() çalışmaz)
        ornekler = [coz(yigin, self.z_gomme(mu_p + torch.randn_like(mu_p) * (0.5 * lv_p).exp()))
                    for _ in range(self.K)]          # K ayrı ileri geçiş: bellek deterministik modelle aynı
        return torch.cat(ornekler, dim=1)
