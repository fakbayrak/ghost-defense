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

`ortak=True` (plan docs/plans/2026-12-10-tepki-veren-hucum.md, yalnız A): savunmanın yanında top dışı hücum oyuncuları da
üretilebilir. Üretim maskesi `uret` [B,22] (yığında `uret` yoksa: eğitimde `uret_ornekle`, çıkarımda "yalnız savunma").
Üretilen ajanın gerçek konumu hiçbir yoldan girmez (jeton sorgu, dikkat anahtarı hep geçerli, yeni "üretilen" biti);
verilen ajanlar gerçek yörüngesiyle girer. Top ve topa sahip hücumcular (`top_sahibi`) hep verilir. Çıkış: `uret`
verilmişse/eğitimde [B,K,L,22,2] (verilenler gerçek değerle), yoksa eski şekil [B,K,L,11,2].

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


def saha_kirp(y, P=None, n: int = 3):
    """y [B,L,N,2] normalize → saha sınırına [0,1] kırp; P [L,L] (B-spline izdüşümü) verilirse geri izdüşür (n kez). İzdüşüm
    sınırda hafif (mm–cm) taşabilir → son adım kırpma (sapma: çıktı sınırda mm ölçeğinde spline dışı olabilir)."""
    for _ in range(0 if P is None else n):
        y = torch.einsum("ts,bsnc->btnc", P, y.clamp(0.0, 1.0))
    return y.clamp(0.0, 1.0)


URET_ORANLAR = (0.3, 0.3, 0.2, 0.2)   # yalnız savunma · savunma + tüm hücum · yalnız hücum · savunma + rastgele hücum alt kümesi


def uret_ornekle(top_sahibi: torch.Tensor, oranlar=URET_ORANLAR) -> torch.Tensor:
    """Ortak üretim eğitim maskesi [B,22] bool (global RNG → `torch.manual_seed` ile tekrarlanır).
    Örnek başına (varsayılan oranlar): yalnız savunma %30 · savunma + tüm top dışı hücum %30 · yalnız top dışı hücum %20 ·
    savunma + top dışı hücumun rastgele alt kümesi (p 0,5) %20. Topa sahip hücumcular asla üretilmez."""
    B = top_sahibi.shape[0]
    dev = top_sahibi.device
    tur = torch.searchsorted(torch.tensor(np.cumsum(oranlar)[:3].tolist(), device=dev), torch.rand(B, device=dev), right=True)[:, None]
    aday = ~top_sahibi
    hucum = aday & ((tur == 1) | (tur == 2) | ((tur == 3) & (torch.rand(B, N_TAKIM, device=dev) < 0.5)))
    return torch.cat([hucum, (tur != 2).expand(B, N_TAKIM)], 1)


def jeton_ozellikleri(yigin, kurulum: str, uret=None) -> torch.Tensor:
    """[B,L,23,5]: x, y, z, veri var, görünür. Savunma maskesi yalnız B'nin ilk H karesinde kullanılır.
    `uret` [B,22] (ortak): [B,L,23,6]; üretilen ajanlar boş sorgu + 6. kanal "üretilen" = 1, verilen savunma gerçek yörüngesiyle."""
    top, hucum, mask = yigin["top"], yigin["hucum"], yigin["mask"]
    B, L = top.shape[:2]
    dt = top.dtype
    gor = yigin.get("gorunur", mask)
    oz = torch.zeros(B, L, N_AJAN, OZELLIK + (uret is not None), dtype=dt, device=top.device)
    m_h = mask[..., :N_TAKIM].to(dt)
    if uret is not None:
        m_h = m_h * (~uret[:, None, :N_TAKIM]).to(dt)
    oz[:, :, :N_TAKIM, :2] = normalize(hucum) * m_h[..., None]
    oz[:, :, :N_TAKIM, 3] = m_h
    oz[:, :, :N_TAKIM, 4] = gor[..., :N_TAKIM].to(dt) * m_h
    m_t = mask[..., TOP].to(dt)
    oz[:, :, TOP, :2] = normalize(top[..., :2]) * m_t[..., None]
    oz[:, :, TOP, 2] = top[..., 2] / TOP_Z_OLCEK * m_t
    oz[:, :, TOP, 3] = m_t
    oz[:, :, TOP, 4] = gor[..., TOP].to(dt) * m_t
    if uret is not None:
        m_s = mask[..., SAV].to(dt) * (~uret[:, None, N_TAKIM:]).to(dt)
        oz[:, :, SAV, :2] = normalize(yigin["hedef"]) * m_s[..., None]
        oz[:, :, SAV, 3] = m_s
        oz[:, :, SAV, 4] = gor[..., SAV].to(dt) * m_s
        oz[:, :, :TOP, 5] = uret[:, None].to(dt)
    elif kurulum == "B":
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
                 dropout: float = 0.1, kare: int = 50, savunma_etkilesim: bool = True, bicim: str = "konum",
                 ortak: bool = False, saha_izdusum: bool = False, uret_oranlar: tuple | None = None):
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
        if ortak and (kurulum != "A" or not savunma_etkilesim or bicim == "adim"):
            raise ValueError("ortak üretim yalnız A kurulumunda, savunma etkileşimiyle ve 'konum'/'puruzsuz' çıkışla")
        if saha_izdusum and kurulum != "A":
            raise ValueError("saha izdüşümü yalnız A kurulumunda")
        self.saha_izdusum = saha_izdusum
        if saha_izdusum:   # eski kayıtlar bu anahtarsız yüklenir
            self.ayar["saha_izdusum"] = True
        self.uret_oranlar = tuple(uret_oranlar) if uret_oranlar else URET_ORANLAR
        if uret_oranlar:   # eski kayıtlar bu anahtarsız yüklenir
            self.ayar["uret_oranlar"] = list(uret_oranlar)
        self.ortak = ortak
        if ortak:   # eski kayıtlar bu anahtarsız yüklenir
            self.ayar["ortak"] = True
        self.girdi = nn.Linear(OZELLIK + ortak, d)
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

    def sosyal_izin(self, yigin, uret=None) -> torch.Tensor:
        """[B*L,1,23,23]: yapısal izin ∧ anahtar geçerli (hücum/top maskesi; savunma hep geçerli).
        `uret`: üretilen hücumcu hep geçerli (gerçek maskesi sızmasın)."""
        mask = yigin["mask"]
        B, L = mask.shape[:2]
        gecerli = torch.ones(B, L, N_AJAN, dtype=torch.bool, device=mask.device)
        gecerli[..., :N_TAKIM] = mask[..., :N_TAKIM] if uret is None else mask[..., :N_TAKIM] | uret[:, None, :N_TAKIM]
        gecerli[..., TOP] = mask[..., TOP]
        izin = self.yapisal_izin[None] & gecerli.reshape(B * L, 1, N_AJAN)
        # Her satırda en az kendisi: tamamen maskeli satır NaN üretmesin (çıktısı zaten kullanılmaz).
        izin = izin | torch.eye(N_AJAN, dtype=torch.bool, device=mask.device)[None]
        return izin[:, None]

    def kodla(self, yigin, ek=None, oz=None, uret=None) -> torch.Tensor:
        """Savunma jetonlarının son gizli durumu [B,L,11,d], fp32 + son LN (`uret` verilirse 22 ajan: [B,L,22,d]).
        `ek` [B,d]: her jetona eklenen koşul (CVAE z / difüzyon gürültü seviyesi); `oz`: hazır jeton özellikleri."""
        oz = jeton_ozellikleri(yigin, self.kurulum, uret) if oz is None else oz   # [B,L,23,5]
        B, L, N, _ = oz.shape
        x = self.girdi(oz) + self.ajan.weight[None, None] + self.kare.weight[:L, None][None]
        if ek is not None:
            x = x + ek[:, None, None]
        d = x.shape[-1]
        izin = self.sosyal_izin(yigin, uret)
        for zaman, sosyal in zip(self.zaman, self.sosyal):
            x = zaman(x.transpose(1, 2).reshape(B * N, L, d)).view(B, N, L, d).transpose(1, 2)
            x = sosyal(x.reshape(B * L, N, d), izin).view(B, L, N, d)
        with torch.autocast(x.device.type, enabled=False):      # başlık fp32 (bf16 eğitimde de)
            return self.son_ln(x[:, :, SAV if uret is None else slice(0, TOP)].float())

    def uret_maskesi(self, yigin):
        """(uret [B,22], tam): yığında `uret` varsa o; eğitimde örneklenip yığına yazılır (kayıp okur); yoksa yalnız savunma."""
        if "uret" in yigin:
            return yigin["uret"], True
        if self.training:
            yigin["uret"] = uret_ornekle(yigin["top_sahibi"], self.uret_oranlar)
            return yigin["uret"], True
        u = torch.zeros(len(yigin["top"]), TOP, dtype=torch.bool, device=yigin["top"].device)
        u[:, N_TAKIM:] = True
        return u, False

    @staticmethod
    def birlestir(yigin, tahmin, uret, tam) -> torch.Tensor:
        """tahmin [B,L,22,2] metre → [B,1,L,22,2] (verilen ajanlar gerçek) ya da tam=False: savunma [B,1,L,11,2]."""
        gercek = torch.cat([yigin["hucum"], yigin["hedef"]], 2)
        cik = torch.where(uret[:, None, :, None], tahmin.to(gercek.dtype), gercek)
        return (cik if tam else cik[:, :, N_TAKIM:])[:, None]

    def ortak_forward(self, yigin, ek=None) -> torch.Tensor:
        uret, tam = self.uret_maskesi(yigin)
        h = self.kodla(yigin, ek, uret=uret)
        L = h.shape[1]
        with torch.autocast(h.device.type, enabled=False):
            y = self.cikis(h)
            if self.bicim == "puruzsuz":
                P = self.izdusum if L == len(self.izdusum) else spline_izdusum(L).to(y.device)
                y = torch.einsum("ts,bsnc->btnc", P, y)
            if self.saha_izdusum:   # yalnız çıktıya bir kez; verilen ajanlar birlestir'de gerçek değerine döner
                y = saha_kirp(y, P if self.bicim == "puruzsuz" else None)
        return self.birlestir(yigin, denormalize(y), uret, tam)

    def forward(self, yigin, ek=None) -> torch.Tensor:
        """`ek` [B,d]: her jetona eklenen koşul (CVAE'nin z gömmesi); deterministik modelde yok."""
        if self.ortak:
            return self.ortak_forward(yigin, ek)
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
            if self.saha_izdusum:
                y = saha_kirp(y, P if self.bicim == "puruzsuz" else None)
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
