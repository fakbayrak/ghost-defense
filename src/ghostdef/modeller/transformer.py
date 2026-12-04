"""Ayrışık (factorized) dikkatli deterministik hayalet Transformer.

Jeton = (ajan, kare); ajanlar 0–10 hücum, 11–21 savunma yuvası, 22 top (ortak format sırası), L kare.
Her blok: zaman katmanı (ajan başına, L kare üzerinde, çift yönlü) + sosyal katman (kare başına, 23 ajan
üzerinde); her katman Pre-LN dikkat + ileri besleme. baller2vec / AgentFormer / FootBots'un ayrışık fikri.

Jeton girdisi (5): x, y [0,1] · top z/10 · "veri var" biti · "görünür" biti (PFF ESTIMATED; yığında
`gorunur` yoksa = mask) → doğrusal gömme + ajan gömmesi (23) + kare gömmesi (L).
Savunma jetonları: A'da hiç veri yok (yalnız yuva + kare gömmesi; sorgu), B'de ilk H kare gözlenen konum.
Savunma maskesi A'da / B'nin gelecek karelerinde modele GİRMEZ (sızıntı olmasın).
Sosyal dikkatte eksik hücum oyuncusu / top anahtar olarak maskelenir; savunma jetonları hep geçerli.

`savunma_etkilesim=False` (ablasyon): savunmacı yalnız hücum + top + kendini görür; hücum ve top da
savunmayı görmez (aksi halde bilgi hücum üzerinden dolaylı akar). LSTM'in bilgi kümesine eşdeğer.

Çıkış başlığı ve arayüz `RolLSTM` ile aynı: [B,1,L,11,2] metre; B'de sabit hız tabanı + kayma.

`bicim` (A; plan docs/plans/2026-12-01-titreme-cikis-bicimi.md — kare başına bağımsız konum titriyor):
`konum` kare başına konum; `adim` ilk kare konumu + ayrı başlıktan metre cinsinden adımların kümülatif toplamı;
`puruzsuz` konum zamanda `TABAN_K` kübik B-spline tabanına izdüşürülür (düşük geçiren; doğrusal/2. derece yolu tam korur.
DCT uçlarda halka yapıp doğrusal yolda 10 m/s² ivme üretiyordu → plandan sapma).
"""
import numpy as np

import torch
import torch.nn.functional as F
from torch import nn

from ..baseline.basit import SabitHiz
from ..data.ortak_format import N_TAKIM, TOP
from ..data.pencere import denormalize, normalize
from .lstm import TOP_Z_OLCEK

N_AJAN = TOP + 1
SAV = slice(N_TAKIM, TOP)
OZELLIK = 5
BICIMLER = ("konum", "adim", "puruzsuz")
TABAN_K = 10   # 50 karede (5 s) düğüm aralığı ~0,7 s


def spline_taban(L: int, k: int = TABAN_K) -> tuple:
    """(B [L,k], B⁺ [k,L]): k adet kıskaçlı, eşit düğümlü kübik B-spline tabanı ve sözde tersi (float64 numpy)."""
    from scipy.interpolate import BSpline
    dugum = np.r_[[0.0] * 3, np.linspace(0, 1, k - 2), [1.0] * 3]
    B = BSpline.design_matrix(np.linspace(0, 1, L), dugum, 3).toarray()
    return B, np.linalg.pinv(B)


def spline_izdusum(L: int, k: int = TABAN_K) -> torch.Tensor:
    """[L,L] en küçük kareler izdüşümü B (BᵀB)⁻¹ Bᵀ."""
    B, Bp = spline_taban(L, k)
    return torch.from_numpy(B @ Bp).float()


def jeton_ozellikleri(yigin, kurulum: str) -> torch.Tensor:
    """[B,L,23,5]: x, y, z, veri var, görünür. Savunma maskesi yalnız B'nin ilk H karesinde kullanılır."""
    top, hucum, mask = yigin["top"], yigin["hucum"], yigin["mask"]
    B, L = top.shape[:2]
    dt = top.dtype
    gor = yigin.get("gorunur", mask)
    oz = torch.zeros(B, L, N_AJAN, OZELLIK, dtype=dt, device=top.device)
    m_h = mask[..., :N_TAKIM].to(dt)
    oz[:, :, :N_TAKIM, :2] = normalize(hucum) * m_h[..., None]
    oz[:, :, :N_TAKIM, 3] = m_h
    oz[:, :, :N_TAKIM, 4] = gor[..., :N_TAKIM].to(dt) * m_h
    m_t = mask[..., TOP].to(dt)
    oz[:, :, TOP, :2] = normalize(top[..., :2]) * m_t[..., None]
    oz[:, :, TOP, 2] = top[..., 2] / TOP_Z_OLCEK * m_t
    oz[:, :, TOP, 3] = m_t
    oz[:, :, TOP, 4] = gor[..., TOP].to(dt) * m_t
    if kurulum == "B":
        g = yigin["savunma_gecmis"]
        H = g.shape[1]
        m_s = mask[:, :H, SAV].to(dt)
        oz[:, :H, SAV, :2] = normalize(g) * m_s[..., None]
        oz[:, :H, SAV, 3] = m_s
        oz[:, :H, SAV, 4] = gor[:, :H, SAV].to(dt) * m_s
    return oz


class Dikkat(nn.Module):
    def __init__(self, d: int, baslik: int, dropout: float):
        super().__init__()
        self.baslik, self.dropout = baslik, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.cikis = nn.Linear(d, d)

    def forward(self, x, izin=None):
        """x [N,S,d]; izin [N,1,S,S] veya [S,S] bool (True = dikkat edilebilir)."""
        N, S, d = x.shape
        q, k, v = self.qkv(x).view(N, S, 3, self.baslik, d // self.baslik).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=izin,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.cikis(y.transpose(1, 2).reshape(N, S, d))


class Katman(nn.Module):
    """Pre-LN: x + dikkat(LN(x)); x + FF(LN(x))."""

    def __init__(self, d, baslik, ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.dikkat = Dikkat(d, baslik, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, izin=None):
        x = x + self.drop(self.dikkat(self.ln1(x), izin))
        return x + self.drop(self.ff(self.ln2(x)))


class HayaletTransformer(nn.Module):
    def __init__(self, kurulum: str = "A", d: int = 128, baslik: int = 4, blok: int = 4, ff: int = 256,
                 dropout: float = 0.1, kare: int = 50, savunma_etkilesim: bool = True, bicim: str = "konum"):
        super().__init__()
        if kurulum not in ("A", "B"):
            raise ValueError(f"kurulum 'A' veya 'B' olmalı, {kurulum!r} verildi")
        if d % baslik:
            raise ValueError("d başlık sayısına bölünmeli")
        if bicim not in BICIMLER or (bicim != "konum" and kurulum != "A"):
            raise ValueError(f"bicim {BICIMLER} içinden olmalı; B'de yalnız 'konum' ({bicim!r}, {kurulum})")
        self.kurulum, self.savunma_etkilesim = kurulum, savunma_etkilesim
        self.ayar = dict(kurulum=kurulum, d=d, baslik=baslik, blok=blok, ff=ff, dropout=dropout,
                         kare=kare, savunma_etkilesim=savunma_etkilesim)
        if bicim != "konum":   # eski kayıtlar bu anahtarsız yüklenir
            self.ayar["bicim"] = bicim
        self.bicim = bicim
        self.girdi = nn.Linear(OZELLIK, d)
        self.ajan = nn.Embedding(N_AJAN, d)
        self.kare = nn.Embedding(kare, d)
        self.zaman = nn.ModuleList(Katman(d, baslik, ff, dropout) for _ in range(blok))
        self.sosyal = nn.ModuleList(Katman(d, baslik, ff, dropout) for _ in range(blok))
        self.son_ln = nn.LayerNorm(d)
        self.cikis = nn.Linear(d, 2)
        nn.init.zeros_(self.cikis.weight)
        nn.init.constant_(self.cikis.bias, 0.5 if kurulum == "A" else 0.0)  # A: saha ortası
        izin = torch.ones(N_AJAN, N_AJAN, dtype=torch.bool)
        if not savunma_etkilesim:
            izin[:, SAV] = False                    # kimse savunmayı görmez …
            izin[SAV, SAV] = torch.eye(N_TAKIM, dtype=torch.bool)  # … savunmacı yalnız kendini
        self.register_buffer("yapisal_izin", izin, persistent=False)
        if bicim == "adim":
            self.adim = nn.Linear(d, 2)   # metre/kare; sıfır başlangıç → başta sabit konum
            nn.init.zeros_(self.adim.weight)
            nn.init.zeros_(self.adim.bias)
        if bicim == "puruzsuz":
            self.register_buffer("izdusum", spline_izdusum(kare), persistent=False)

    def sosyal_izin(self, yigin) -> torch.Tensor:
        """[B*L,1,23,23]: yapısal izin ∧ anahtar geçerli (hücum/top maskesi; savunma hep geçerli)."""
        mask = yigin["mask"]
        B, L = mask.shape[:2]
        gecerli = torch.ones(B, L, N_AJAN, dtype=torch.bool, device=mask.device)
        gecerli[..., :N_TAKIM] = mask[..., :N_TAKIM]
        gecerli[..., TOP] = mask[..., TOP]
        izin = self.yapisal_izin[None] & gecerli.reshape(B * L, 1, N_AJAN)
        # Her satırda en az kendisi: tamamen maskeli satır NaN üretmesin (çıktısı zaten kullanılmaz).
        izin = izin | torch.eye(N_AJAN, dtype=torch.bool, device=mask.device)[None]
        return izin[:, None]

    def kodla(self, yigin, ek=None, oz=None) -> torch.Tensor:
        """Savunma jetonlarının son gizli durumu [B,L,11,d], fp32 + son LN.
        `ek` [B,d]: her jetona eklenen koşul (CVAE z / difüzyon gürültü seviyesi); `oz`: hazır jeton özellikleri."""
        oz = jeton_ozellikleri(yigin, self.kurulum) if oz is None else oz   # [B,L,23,5]
        B, L, N, _ = oz.shape
        x = self.girdi(oz) + self.ajan.weight[None, None] + self.kare.weight[:L, None][None]
        if ek is not None:
            x = x + ek[:, None, None]
        d = x.shape[-1]
        izin = self.sosyal_izin(yigin)
        for zaman, sosyal in zip(self.zaman, self.sosyal):
            x = zaman(x.transpose(1, 2).reshape(B * N, L, d)).view(B, N, L, d).transpose(1, 2)
            x = sosyal(x.reshape(B * L, N, d), izin).view(B, L, N, d)
        with torch.autocast(x.device.type, enabled=False):      # başlık fp32 (bf16 eğitimde de)
            return self.son_ln(x[:, :, SAV].float())

    def forward(self, yigin, ek=None) -> torch.Tensor:
        """`ek` [B,d]: her jetona eklenen koşul (CVAE'nin z gömmesi); deterministik modelde yok."""
        h = self.kodla(yigin, ek)
        L = h.shape[1]
        with torch.autocast(h.device.type, enabled=False):
            y = self.cikis(h)                                    # [B,L,11,2] normalize
            if self.bicim == "adim":
                adim = self.adim(h[:, 1:])
                return torch.cat([denormalize(y[:, :1]), denormalize(y[:, :1]) + adim.cumsum(1)], 1)[:, None]
            if self.bicim == "puruzsuz":
                P = self.izdusum if L == len(self.izdusum) else spline_izdusum(L).to(y.device)
                y = torch.einsum("ts,bsnc->btnc", P, y)
        if self.kurulum == "A":
            return denormalize(y)[:, None]
        g = yigin["savunma_gecmis"]
        H = g.shape[1]
        gelecek = SabitHiz().tahmin(yigin)[:, 0, H:] + denormalize(y[:, H:])
        return torch.cat([g, gelecek], dim=1)[:, None]


def dondur(model: HayaletTransformer, blok: int = 2) -> list:
    """İnce ayar için girdi/ajan/kare gömmelerini ve ilk `blok` bloğu (zaman + sosyal katman) dondurur.

    Donuk parametrelerin gradyanı oluşmaz → AdamW onları (ağırlık azaltma dahil) hiç güncellemez.
    Dönüş: dondurulan parametre adları."""
    donuk = [model.girdi, model.ajan, model.kare, *model.zaman[:blok], *model.sosyal[:blok]]
    adlar = {id(p) for m in donuk for p in m.parameters()}
    for p in model.parameters():
        if id(p) in adlar:
            p.requires_grad_(False)
    return [n for n, p in model.named_parameters() if not p.requires_grad]
