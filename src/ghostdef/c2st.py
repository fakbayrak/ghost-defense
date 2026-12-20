"""C2ST — Classifier Two-Sample Test (gerçek mi, hayalet mi?) modülü.

Plan: docs/plans/2026-12-19-c2st.md.
Son 3 saniyelik savunma yörüngesi (10 Hz, metre) ve hücum+top bağlamı üzerinden:
  1. Özellik tabanlı HGB (tümü + kinematiksiz şekil/bağlam) ve permütasyon önemi
  2. Normalize ham dizi 1D-CNN (PyTorch)
  3. 2 yönlü maç-yarısı (period 1 ↔ 2) bölmesi (sıfır pencere çakışması)
  4. Segment bazlı Gerçek vs. Gerçek akıl sağlığı kontrolü

İdeal (ayırt edilemez) skor ROC-AUC = 0,50.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score

from .data.ortak_format import N_TAKIM, SAHA_X, SAHA_Y, TOP
from .data.pencere import SAV, normalize, pencere_indeksleri
from .gercekcilik import CARPISMA_M, DT, HIZ_ESIK, IVME_ESIK

KINEMATIK_ADLAR = [
    "hiz_ort", "hiz_std", "hiz_p95", "hiz_asim",
    "ivme_ort", "ivme_std", "ivme_p95", "ivme_asim",
    "mesafe_ort", "mesafe_std",
    "kaleci_hiz_ort", "kaleci_hiz_p95",
]

SEKIL_BAGLAM_ADLAR = [
    "genislik_ort", "genislik_std", "genislik_min", "genislik_max",
    "derinlik_ort", "derinlik_std", "derinlik_min", "derinlik_max",
    "alan_ort", "alan_std",
    "sav_merkez_x_ort", "sav_merkez_x_std", "sav_merkez_y_ort", "sav_merkez_y_std",
    "sav_son_hat_ort", "sav_son_hat_std",
    "sav_on_hat_ort", "sav_on_hat_std",
    "carpisma_orani",
    "en_yakin_sav_ort", "en_yakin_sav_p10",
    "saha_disi_orani",
    "merkez_fark_x_ort", "merkez_fark_x_std", "merkez_fark_y_ort", "merkez_fark_y_std",
    "markaj_ort", "markaj_p10", "markaj_p90",
    "sav_top_ort", "sav_top_min", "sav_top_std",
    "kaleci_x_ort", "kaleci_y_ort",
]

OZELLIK_ADLARI = KINEMATIK_ADLAR + SEKIL_BAGLAM_ADLAR
SEKIL_INDEKSLERI = np.arange(len(KINEMATIK_ADLAR), len(OZELLIK_ADLARI), dtype=np.int64)


def _numpy(a, dtype=np.float64) -> np.ndarray:
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=dtype)


def _mask_ozet(x: np.ndarray, m: np.ndarray, stats: tuple[str, ...]) -> list[np.ndarray]:
    """[B, ...] şekilli dizi ve aynı şekilli bool maske üzerinde satır bazlı özetler."""
    B = x.shape[0]
    xf = x.reshape(B, -1)
    mf = m.reshape(B, -1)
    say = mf.sum(axis=1)
    gec = say > 0
    x_sifir = np.where(mf, xf, 0.0)
    bol = np.maximum(say, 1)

    ort = np.where(gec, x_sifir.sum(axis=1) / bol, 0.0)
    fark = np.where(mf, xf - ort[:, None], 0.0)
    std = np.where(gec, np.sqrt((fark ** 2).sum(axis=1) / bol), 0.0)

    cikis = []
    eksik_min = eksik_max = None
    for st in stats:
        if st == "ort":
            cikis.append(ort)
        elif st == "std":
            cikis.append(std)
        elif st == "min":
            if eksik_min is None:
                eksik_min = np.where(gec, np.where(mf, xf, np.inf).min(axis=1), 0.0)
            cikis.append(eksik_min)
        elif st == "max":
            if eksik_max is None:
                eksik_max = np.where(gec, np.where(mf, xf, -np.inf).max(axis=1), 0.0)
            cikis.append(eksik_max)
        elif st.startswith("p"):
            q = float(st[1:])
            if mf.all():
                cikis.append(np.percentile(xf, q, axis=1))
            else:
                out = np.zeros(B, dtype=np.float64)
                for i in np.flatnonzero(gec):
                    out[i] = np.percentile(xf[i, mf[i]], q)
                cikis.append(out)
        else:
            raise ValueError(f"Bilinmeyen özet istatistiği: {st!r}")
    return cikis


def _mask_oran(kosul: np.ndarray, m: np.ndarray) -> np.ndarray:
    B = kosul.shape[0]
    kf = (kosul & m).reshape(B, -1).sum(axis=1)
    mf = m.reshape(B, -1).sum(axis=1)
    return np.where(mf > 0, kf / np.maximum(mf, 1), 0.0)


def _norm(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v ** 2).sum(axis=-1))


def pencere_ozellikleri(savunma, hucum, top, mask) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Son 3 saniyelik pencerelerden (B, T, ...) kinematik + şekil/bağlam özellikleri çıkarır.

    Girdiler (metre, 10 Hz):
      savunma: [B, T, 11, 2], hucum: [B, T, 11, 2], top: [B, T, 3] (yalnız xy kullanılır),
      mask: [B, T, 23] bool (0–10 hücum, 11–21 savunma, 22 top).
    Dönüş: (X [B, F] float32, özellik adları, şekil+bağlam sütun indeksleri).
    """
    sav = np.nan_to_num(_numpy(savunma, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    huc = np.nan_to_num(_numpy(hucum, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    top_xy = np.nan_to_num(_numpy(top, np.float64)[..., :2], nan=0.0, posinf=0.0, neginf=0.0)
    msk = _numpy(mask, bool)

    m_h = msk[..., :N_TAKIM]     # [B, T, 11]
    m_s = msk[..., SAV]          # [B, T, 11]
    m_t = msk[..., TOP]          # [B, T]

    s_saha, m_saha = sav[:, :, 1:, :], m_s[:, :, 1:]   # [B, T, 10, 2], [B, T, 10]
    h_saha, m_hsaha = huc[:, :, 1:, :], m_h[:, :, 1:]  # [B, T, 10, 2], [B, T, 10]
    s_gk, m_gk = sav[:, :, 0, :], m_s[:, :, 0]         # [B, T, 2], [B, T]

    B, T, _, _ = sav.shape
    oz: list[np.ndarray] = []

    # ---- Kinematik (12 özellik) ----
    m_v = m_saha[:, 1:] & m_saha[:, :-1]
    v = _norm(s_saha[:, 1:] - s_saha[:, :-1]) / DT
    oz.extend(_mask_ozet(v, m_v, ("ort", "std", "p95")))
    oz.append(_mask_oran(v > HIZ_ESIK, m_v))

    m_a = m_saha[:, 2:] & m_saha[:, 1:-1] & m_saha[:, :-2]
    a = _norm(s_saha[:, 2:] - 2.0 * s_saha[:, 1:-1] + s_saha[:, :-2]) / (DT ** 2)
    oz.extend(_mask_ozet(a, m_a, ("ort", "std", "p95")))
    oz.append(_mask_oran(a > IVME_ESIK, m_a))

    adim_m = np.where(m_v, v * DT, 0.0)
    oyuncu_mesafe = adim_m.sum(axis=1)                 # [B, 10]
    oz.extend(_mask_ozet(oyuncu_mesafe, m_v.any(axis=1), ("ort", "std")))

    m_gkv = m_gk[:, 1:] & m_gk[:, :-1]
    v_gk = _norm(s_gk[:, 1:] - s_gk[:, :-1]) / DT
    oz.extend(_mask_ozet(v_gk, m_gkv, ("ort", "p95")))

    # ---- Şekil + bağlam (34 özellik) ----
    gec2 = m_saha.sum(axis=2) >= 2                     # [B, T]
    s_max = np.where(m_saha[..., None], s_saha, -np.inf).max(axis=2)
    s_min = np.where(m_saha[..., None], s_saha, np.inf).min(axis=2)
    derinlik = np.where(gec2, s_max[..., 0] - s_min[..., 0], 0.0)
    genislik = np.where(gec2, s_max[..., 1] - s_min[..., 1], 0.0)
    alan = np.where(gec2, genislik * derinlik, 0.0)

    oz.extend(_mask_ozet(genislik, gec2, ("ort", "std", "min", "max")))
    oz.extend(_mask_ozet(derinlik, gec2, ("ort", "std", "min", "max")))
    oz.extend(_mask_ozet(alan, gec2, ("ort", "std")))

    # Savunma ağırlık merkezi, son hat (min x) ve ön hat (max x) — saha oyuncuları (yuva 1–10)
    n_saha = m_saha.sum(axis=2)
    gec1_s = n_saha >= 1
    s_merkez = np.where(m_saha[..., None], s_saha, 0.0).sum(axis=2) / np.maximum(n_saha[..., None], 1)
    oz.extend(_mask_ozet(s_merkez[..., 0], gec1_s, ("ort", "std")))
    oz.extend(_mask_ozet(s_merkez[..., 1], gec1_s, ("ort", "std")))

    son_hat = np.where(gec1_s, s_min[..., 0], 0.0)
    on_hat = np.where(gec1_s, s_max[..., 0], 0.0)
    oz.extend(_mask_ozet(son_hat, gec1_s, ("ort", "std")))
    oz.extend(_mask_ozet(on_hat, gec1_s, ("ort", "std")))

    # Çarpışma oranı ve en yakın savunmacı–savunmacı mesafesi (tüm savunma yuvaları 0–10)
    d_ss = _norm(sav[:, :, :, None, :] - sav[:, :, None, :, :])          # [B, T, 11, 11]
    ust = np.triu(np.ones((N_TAKIM, N_TAKIM), dtype=bool), k=1)
    cift_ss = m_s[..., :, None] & m_s[..., None, :] & ust                # [B, T, 11, 11]
    oz.append(_mask_oran(d_ss < CARPISMA_M, cift_ss))

    diger = m_s[..., :, None] & m_s[..., None, :] & ~np.eye(N_TAKIM, dtype=bool)
    d_ss_masked = np.where(diger, d_ss, np.inf)
    en_yakin_ss = d_ss_masked.min(axis=-1)                               # [B, T, 11]
    m_ey_ss = diger.any(axis=-1)                                         # [B, T, 11]
    oz.extend(_mask_ozet(np.where(m_ey_ss, en_yakin_ss, 0.0), m_ey_ss, ("ort", "p10")))

    # Saha dışı oranı (tüm savunma yuvaları 0–10)
    disari = (sav[..., 0] < 0) | (sav[..., 0] > SAHA_X) | (sav[..., 1] < 0) | (sav[..., 1] > SAHA_Y)
    oz.append(_mask_oran(disari, m_s))

    # Bağlam: savunma–hücum ağırlık merkezi farkı (saha oyuncuları 1–10)
    n_hsaha = m_hsaha.sum(axis=2)
    gec1_h = n_hsaha >= 1
    gec_sh = gec1_s & gec1_h
    h_merkez = np.where(m_hsaha[..., None], h_saha, 0.0).sum(axis=2) / np.maximum(n_hsaha[..., None], 1)
    fark_sh = s_merkez - h_merkez                                        # [B, T, 2]
    oz.extend(_mask_ozet(fark_sh[..., 0], gec_sh, ("ort", "std")))
    oz.extend(_mask_ozet(fark_sh[..., 1], gec_sh, ("ort", "std")))

    # Bağlam: en yakın savunmacı–hücumcu markaj mesafesi (saha oyuncuları 1–10)
    d_sh = _norm(s_saha[:, :, :, None, :] - h_saha[:, :, None, :, :])    # [B, T, 10, 10]
    m_sh = m_saha[..., :, None] & m_hsaha[..., None, :]
    en_yakin_markaj = np.where(m_sh, d_sh, np.inf).min(axis=-1)          # [B, T, 10]
    m_markaj = m_sh.any(axis=-1)
    oz.extend(_mask_ozet(np.where(m_markaj, en_yakin_markaj, 0.0), m_markaj, ("ort", "p10", "p90")))

    # Bağlam: en yakın savunmacı–top mesafesi (tüm savunma yuvaları 0–10)
    d_st = _norm(sav - top_xy[:, :, None, :])                            # [B, T, 11]
    m_st = m_s & m_t[:, :, None]
    en_yakin_top = np.where(m_st, d_st, np.inf).min(axis=-1)             # [B, T]
    m_ey_top = m_st.any(axis=-1)
    oz.extend(_mask_ozet(np.where(m_ey_top, en_yakin_top, 0.0), m_ey_top, ("ort", "min", "std")))

    # Bağlam: kaleci konumu (ort)
    oz.extend(_mask_ozet(s_gk[..., 0], m_gk, ("ort",)))
    oz.extend(_mask_ozet(s_gk[..., 1], m_gk, ("ort",)))

    X = np.stack(oz, axis=1)
    assert X.shape == (B, len(OZELLIK_ADLARI)), (X.shape, len(OZELLIK_ADLARI))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return X, list(OZELLIK_ADLARI), SEKIL_INDEKSLERI.copy()


def pencere_devresi(mac: str, klasor: Path | str, uzunluk: int = 50, adim: int = 10) -> np.ndarray:
    """Her pencerenin hangi devre/yarıda (1 veya 2) olduğunu döndürür.

    `npz['period']` {1, 2} içeriyorsa doğrudan kullanılır; aksi halde segment sınırını
    bozmadan zaman/segment ortasından iki yarıya bölünür.
    """
    d = np.load(Path(klasor) / f"{mac}.npz")
    seg_all = np.asarray(d["segment_id"])
    idx = pencere_indeksleri(seg_all, uzunluk, adim)
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    if "period" in d:
        p = np.asarray(d["period"])[idx].astype(np.int64)
        uniq = set(np.unique(p).tolist())
        if uniq == {1, 2}:
            return p
    # Yedek: segment sınırını bozmadan ortadan böl
    seg = seg_all[idx]
    benzersiz = np.unique(seg)
    if len(benzersiz) < 2:
        raise ValueError(f"{mac}: iki yarıya bölmek için en az 2 segment gerekli")
    orta = benzersiz[len(benzersiz) // 2]
    return np.where(seg < orta, 1, 2).astype(np.int64)


def _hgb_c2st_etiketli(X: np.ndarray, y: np.ndarray, yari: np.ndarray,
                       tohum: int = 0, onem_hesapla: bool = True) -> dict:
    """Tek örnek dizisi (X, y) üzerinde 2 yönlü maç-yarısı (1↔2) HGB C2ST."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.int64)
    yari = np.asarray(yari, dtype=np.int64)

    aucs, accs, onemler = [], [], []
    for tr_y, te_y in ((1, 2), (2, 1)):
        tr, te = yari == tr_y, yari == te_y
        assert tr.any() and te.any(), f"Boş yarı: tr={tr.sum()}, te={te.sum()}"
        clf = HistGradientBoostingClassifier(
            max_iter=100, max_depth=4, learning_rate=0.1,
            l2_regularization=1.0, random_state=tohum,
        )
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], prob)))
        accs.append(float(accuracy_score(y[te], prob >= 0.5)))
        if onem_hesapla:
            perm = permutation_importance(
                clf, X[te], y[te], n_repeats=5, scoring="roc_auc", random_state=tohum
            )
            onemler.append(perm.importances_mean)

    return {
        "auc": float(np.mean(aucs)),
        "acc": float(np.mean(accs)),
        "onem": np.mean(onemler, axis=0) if onem_hesapla else None,
    }


def hgb_c2st(X_gercek: np.ndarray, X_sahte: np.ndarray, yari: np.ndarray,
             tohum: int = 0, onem_hesapla: bool = True) -> dict:
    """Eşleştirilmiş gerçek/sahte özellik matrisleriyle 2 yönlü HGB C2ST."""
    assert len(X_gercek) == len(X_sahte) == len(yari)
    X = np.concatenate([X_gercek, X_sahte], axis=0)
    y = np.concatenate([np.zeros(len(X_gercek), dtype=np.int64),
                        np.ones(len(X_sahte), dtype=np.int64)])
    yr = np.concatenate([yari, yari])
    return _hgb_c2st_etiketli(X, y, yr, tohum=tohum, onem_hesapla=onem_hesapla)


class C2ST1DCNN(nn.Module):
    """Düşük kapasiteli düzenli 1D-CNN ayırt edici: [B, 46, T] → logit [B]."""

    def __init__(self, kanal: int = 46, gizli: int = 32, dropout: float = 0.3):
        super().__init__()
        self.govde = nn.Sequential(
            nn.Conv1d(kanal, gizli, kernel_size=5, padding=2),
            nn.BatchNorm1d(gizli),
            nn.GELU(),
            nn.Conv1d(gizli, gizli, kernel_size=5, padding=2),
            nn.BatchNorm1d(gizli),
            nn.GELU(),
        )
        self.drop = nn.Dropout(dropout)
        self.bas = nn.Linear(gizli * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.govde(x)                                        # [B, C, T]
        oz = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)  # [B, 2C]
        return self.bas(self.drop(oz)).squeeze(-1)


def cnn_girdi(savunma, hucum, top, mask) -> torch.Tensor:
    """Normalize ham konum dizisi [B, 46, T] (savunma, hücum, top xy; maskesizler 0)."""
    sav = torch.as_tensor(savunma, dtype=torch.float32)
    huc = torch.as_tensor(hucum, dtype=torch.float32)
    top_xy = torch.as_tensor(top, dtype=torch.float32)[..., :2]
    msk = torch.as_tensor(mask, dtype=torch.bool)

    sav = torch.nan_to_num(sav, nan=0.0, posinf=0.0, neginf=0.0)
    huc = torch.nan_to_num(huc, nan=0.0, posinf=0.0, neginf=0.0)
    top_xy = torch.nan_to_num(top_xy, nan=0.0, posinf=0.0, neginf=0.0)

    sav = normalize(sav) * msk[..., SAV].unsqueeze(-1)
    huc = normalize(huc) * msk[..., :N_TAKIM].unsqueeze(-1)
    top_n = normalize(top_xy) * msk[..., TOP].unsqueeze(-1)

    B, T = sav.shape[:2]
    tum = torch.cat([sav.reshape(B, T, -1), huc.reshape(B, T, -1), top_n], dim=-1)
    return tum.permute(0, 2, 1).contiguous()   # [B, 46, T]


def _kronolojik_bol(n: int, oran: float = 0.8, bosluk: int = 4) -> tuple[slice, slice]:
    """Eğitim yarısında kronolojik ilk %80 eğitim, arada `bosluk` pencere, son %20 iç doğrulama."""
    if n < 3:
        raise ValueError(f"İç doğrulama için en az 3 pencere gerekli, {n} verildi")
    n_tr = max(1, int(round(n * oran)))
    if n_tr >= n:
        n_tr = n - 1
    if n_tr + bosluk >= n:
        bosluk = max(0, n - n_tr - 1)
    return slice(0, n_tr), slice(n_tr + bosluk, n)


def _cnn_bir_yon(X_tr: torch.Tensor, y_tr: torch.Tensor,
                 X_va: torch.Tensor, y_va: torch.Tensor,
                 X_te: torch.Tensor, y_te: torch.Tensor,
                 cihaz, tohum: int, max_epoch: int = 30, sabir: int = 6,
                 batch: int = 64) -> tuple[float, float]:
    torch.manual_seed(tohum)
    if torch.cuda.is_available() and str(cihaz).startswith("cuda"):
        torch.cuda.manual_seed_all(tohum)
    model = C2ST1DCNN(kanal=X_tr.shape[1]).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    kriter = nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=cihaz).manual_seed(tohum)

    n_tr = len(X_tr)
    en_iyi_kayip, en_iyi_durum, en_iyi_ep = float("inf"), None, -1

    for ep in range(max_epoch):
        model.train()
        sira = torch.randperm(n_tr, generator=gen, device=cihaz)
        for i in range(0, n_tr, batch):
            idx = sira[i:i + batch]
            if len(idx) == 1 and n_tr > 1:   # BatchNorm1d tek örnekle eğitimde hata verir
                continue
            opt.zero_grad(set_to_none=True)
            kayip = kriter(model(X_tr[idx]), y_tr[idx])
            kayip.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_top, va_n = 0.0, 0
            for i in range(0, len(X_va), batch):
                l = kriter(model(X_va[i:i + batch]), y_va[i:i + batch])
                k = len(X_va[i:i + batch])
                va_top += float(l.item()) * k
                va_n += k
            va_kayip = va_top / max(va_n, 1)

        if va_kayip < en_iyi_kayip:
            en_iyi_kayip, en_iyi_ep = va_kayip, ep
            en_iyi_durum = copy.deepcopy(model.state_dict())
        elif ep - en_iyi_ep >= sabir:
            break

    if en_iyi_durum is not None:
        model.load_state_dict(en_iyi_durum)
    model.eval()
    olasiliklar = []
    with torch.no_grad():
        for i in range(0, len(X_te), batch):
            olasiliklar.append(torch.sigmoid(model(X_te[i:i + batch])).cpu().numpy())
    prob = np.concatenate(olasiliklar)
    yt = y_te.cpu().numpy()
    return float(roc_auc_score(yt, prob)), float(accuracy_score(yt, prob >= 0.5))


def _cnn_c2st_etiketli(X: torch.Tensor, y: np.ndarray, yari: np.ndarray,
                       cihaz="cuda", tohum: int = 0) -> dict:
    """Tek örnek yığını üzerinde 2 yönlü maç-yarısı (1↔2) 1D-CNN C2ST."""
    dev = torch.device(cihaz if (cihaz != "cuda" or torch.cuda.is_available()) else "cpu")
    X_d = X.to(dev)
    y_d = torch.as_tensor(y, dtype=torch.float32, device=dev)
    yari = np.asarray(yari, dtype=np.int64)

    aucs, accs = [], []
    for tr_y, te_y in ((1, 2), (2, 1)):
        i_tr = np.flatnonzero(yari == tr_y)
        i_te = np.flatnonzero(yari == te_y)
        s_tr, s_va = _kronolojik_bol(len(i_tr))
        tr_idx = torch.as_tensor(i_tr[s_tr], dtype=torch.long, device=dev)
        va_idx = torch.as_tensor(i_tr[s_va], dtype=torch.long, device=dev)
        te_idx = torch.as_tensor(i_te, dtype=torch.long, device=dev)
        auc, acc = _cnn_bir_yon(
            X_d[tr_idx], y_d[tr_idx], X_d[va_idx], y_d[va_idx], X_d[te_idx], y_d[te_idx],
            dev, tohum=tohum,
        )
        aucs.append(auc)
        accs.append(acc)
    return {"auc": float(np.mean(aucs)), "acc": float(np.mean(accs))}


def cnn_c2st(sav_g, sav_s, hucum, top, mask, yari, cihaz="cuda", tohum: int = 0) -> dict:
    """Eşleştirilmiş gerçek/sahte pencerelerle 2 yönlü 1D-CNN C2ST.

    Kronolojik ilk %80 / 4 pencere boşluk / son %20 iç doğrulama bölmesi pencere
    bazında yapılır; böylece aynı pencerenin gerçeği ve sahtesi farklı bölmeye düşmez.
    """
    dev = torch.device(cihaz if (cihaz != "cuda" or torch.cuda.is_available()) else "cpu")
    X_g = cnn_girdi(sav_g, hucum, top, mask).to(dev)
    X_s = cnn_girdi(sav_s, hucum, top, mask).to(dev)
    yari = np.asarray(yari, dtype=np.int64)
    assert len(X_g) == len(X_s) == len(yari)

    def _birles(idx_np):
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
        x = torch.cat([X_g[idx], X_s[idx]], dim=0)
        y = torch.cat([
            torch.zeros(len(idx), dtype=torch.float32, device=dev),
            torch.ones(len(idx), dtype=torch.float32, device=dev),
        ])
        return x, y

    aucs, accs = [], []
    for tr_y, te_y in ((1, 2), (2, 1)):
        i_tr = np.flatnonzero(yari == tr_y)
        i_te = np.flatnonzero(yari == te_y)
        s_tr, s_va = _kronolojik_bol(len(i_tr))
        X_tr, y_tr = _birles(i_tr[s_tr])
        X_va, y_va = _birles(i_tr[s_va])
        X_te, y_te = _birles(i_te)
        auc, acc = _cnn_bir_yon(X_tr, y_tr, X_va, y_va, X_te, y_te, dev, tohum=tohum)
        aucs.append(auc)
        accs.append(acc)
    return {"auc": float(np.mean(aucs)), "acc": float(np.mean(accs))}


def gercek_vs_gercek(sav_g, hucum, top, mask, seg_id, yari, cihaz="cuda", tohum: int = 0) -> dict:
    """Akıl sağlığı kontrolü: her yarının kendi benzersiz segmentlerini %50/%50 bölerek AUC ≈ 0,50 doğrular."""
    seg_id = np.asarray(seg_id, dtype=np.int64)
    yari = np.asarray(yari, dtype=np.int64)
    rng = np.random.default_rng(tohum)

    y = np.zeros(len(seg_id), dtype=np.int64)
    for yr in (1, 2):
        idx_y = np.flatnonzero(yari == yr)
        segler = np.unique(seg_id[idx_y])
        assert len(segler) >= 2, f"Yarı {yr}'de %50/%50 segment bölmesi için en az 2 segment gerekli"
        perm = rng.permutation(segler)
        sahte_seg = set(perm[len(perm) // 2:].tolist())
        y[idx_y] = np.isin(seg_id[idx_y], list(sahte_seg)).astype(np.int64)

    X, _, sekil_idx = pencere_ozellikleri(sav_g, hucum, top, mask)
    h_tum = _hgb_c2st_etiketli(X, y, yari, tohum=tohum, onem_hesapla=False)
    h_sek = _hgb_c2st_etiketli(X[:, sekil_idx], y, yari, tohum=tohum, onem_hesapla=False)
    X_cnn = cnn_girdi(sav_g, hucum, top, mask)
    c = _cnn_c2st_etiketli(X_cnn, y, yari, cihaz=cihaz, tohum=tohum)

    return {
        "hgb_tum_auc": h_tum["auc"],
        "hgb_tum_acc": h_tum["acc"],
        "hgb_sekil_auc": h_sek["auc"],
        "hgb_sekil_acc": h_sek["acc"],
        "cnn_auc": c["auc"],
        "cnn_acc": c["acc"],
    }
