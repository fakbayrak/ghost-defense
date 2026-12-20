"""SoccerNet-GSR (Game State Reconstruction) → HamMac: etiket JSON'u ve sn-gamestate tahmin CSV'si aynı ara biçime.

- Etiket: `SNGS-0xx/Labels-GameState.json` (zip içinde). Nesne = `bbox_pitch.x/y_bottom_middle` (metre, orijin saha ORTASI).
  Kategoriler: 1 oyuncu, 2 kaleci, 3 hakem, 4 top, 5 saha çizgisi (konum değil), 6 kamera, 7 diğer. Yalnız kadrajdakiler etiketli.
- Tahmin: `0xx.csv` + `0xx_image.csv` (image_id ↔ frame). Tahminde top yok; kategori hep 1, rol `role` sütununda.
- Koordinat: GSR x sağa, y AŞAĞI (üst çizgi y=-34; bbox görüntü y'siyle korelasyon +0,94) → x' = x + 52,5, y' = 34 − y
  (metre, sol alt, y yukarı = ortak format). Saha yönü (hücum soldan sağa) burada ÇEVRİLMEZ (V3).
- Takım: left → 0, right → 1 (izin çoğunluk değeri); kimlik = ham track_id (tahminde kopuk; çözülmez, V3).
- Görünürlük: o karede etiket/tespit satırı var = görünür. Hakem ve diğer ayıklanır. 25 Hz → 10 Hz `yeniden_ornekle` ile.
"""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .ortak_format import SAHA_X, SAHA_Y, HamMac, yeniden_ornekle

KOK = Path(__file__).resolve().parents[3] / "data" / "raw" / "gsr"
FPS = 25.0
TAKIM = {"left": 0, "right": 1}
ROL = {"player": "oyuncu", "goalkeeper": "kaleci", "ball": "top"}  # hakem/other bilerek yok


def metreye(x, y):
    """GSR (orijin orta, y aşağı) → ortak format (sol alt, y yukarı), metre."""
    return np.asarray(x, dtype=float) + SAHA_X / 2, SAHA_Y / 2 - np.asarray(y, dtype=float)


def _tablo(kare, track_id, takim, rol, x, y) -> pd.DataFrame:
    x, y = metreye(x, y)
    return pd.DataFrame(dict(kare=kare, track_id=track_id, takim=takim, rol=rol, x=x, y=y))


def etiket_tablosu(json_metin: str | bytes) -> tuple[pd.DataFrame, int]:
    """Etiket JSON'u → (nesne tablosu [kare, track_id, takim, rol, x, y], toplam kare sayısı)."""
    d = json.loads(json_metin)
    kare_no = {im["image_id"]: i for i, im in enumerate(d["images"])}
    sat = []
    for a in d["annotations"]:
        a_rol = ROL.get((a.get("attributes") or {}).get("role"))
        if a_rol is None or not a.get("bbox_pitch"):  # konumsuz anotasyon atlanır (sayısı veri notlarında)
            continue
        b = a["bbox_pitch"]
        sat.append((kare_no[a["image_id"]], a["track_id"], TAKIM.get(a["attributes"]["team"], -1), a_rol,
                    b["x_bottom_middle"], b["y_bottom_middle"]))
    return _tablo(*zip(*sat)) if sat else _tablo([], [], [], [], [], []), len(d["images"])


def tahmin_tablosu(nesne: pd.DataFrame, kareler: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """sn-gamestate `0xx.csv` + `0xx_image.csv` → (nesne tablosu, toplam kare sayısı). Top yok."""
    n = nesne.assign(rol=nesne["role"].map(ROL))
    n = n[n["rol"].notna() & (n["rol"] != "top") & n["pitch_x_bottom_middle"].notna()]
    kare = n["image_id"].map(dict(zip(kareler["id"], kareler["frame"]))).to_numpy()
    if np.isnan(kare.astype(float)).any():
        raise ValueError("image_id _image.csv'de yok")
    return _tablo(kare.astype(int), n["track_id"].to_numpy(), n["team"].map(TAKIM).fillna(-1).astype(int).to_numpy(),
                  n["rol"].to_numpy(), n["pitch_x_bottom_middle"], n["pitch_y_bottom_middle"]), len(kareler)


def ham_mac(tablo: pd.DataFrame, n_kare: int, klip_id: str, hz: float | None = 10.0) -> HamMac:
    """Nesne tablosu → HamMac (hz=None: ham 25 Hz). Oyuncu ekseni = benzersiz track_id (kaleci/oyuncu)."""
    top = tablo[tablo["rol"] == "top"].drop_duplicates("kare")
    ot = tablo[tablo["rol"] != "top"]
    ids = np.sort(ot["track_id"].unique())
    pi = {t: i for i, t in enumerate(ids)}
    xy = np.full((n_kare, len(ids), 2), np.nan, dtype=np.float32)
    xy[ot["kare"], ot["track_id"].map(pi)] = ot[["x", "y"]].to_numpy()
    g = ot.groupby("track_id")
    takim = g["takim"].agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1).reindex(ids).to_numpy()
    rol = g["rol"].agg(lambda s: "kaleci" if (s == "kaleci").mean() > 0.5 else "oyuncu").reindex(ids).tolist()
    tp = np.full((n_kare, 3), np.nan, dtype=np.float32)  # z yok
    tp[top["kare"], 0], tp[top["kare"], 1] = top["x"], top["y"]
    ham = HamMac(klip_id, FPS, np.arange(n_kare) / FPS, np.ones(n_kare, np.int8), xy, tp,
                 np.ones(n_kare, bool), np.full(n_kare, -1, np.int8), [int(i) for i in ids],
                 takim.astype(np.int8), rol, gorunur=~np.isnan(xy[..., 0]), top_gorunur=~np.isnan(tp[:, 0]))
    return ham if hz is None else yeniden_ornekle(ham, hz)


def klip_etiket(klip: str, zip_yol: Path | None = None, hz: float | None = 10.0) -> HamMac:
    """`klip` = '021' gibi; varsayılan zip `data/raw/gsr/valid_etiket.zip`."""
    with zipfile.ZipFile(zip_yol or KOK / "valid_etiket.zip") as z:
        t, n = etiket_tablosu(z.read(f"SNGS-{klip}/Labels-GameState.json"))
    return ham_mac(t, n, f"gsr_{klip}_etiket", hz)


def tahmin_klipleri(zip_yol: Path) -> dict:
    """sn-gamestate çıktı zip'indeki klipler → {klip: zip içi önek} (`valid_3klip/021.csv` → '021': 'valid_3klip/')."""
    with zipfile.ZipFile(zip_yol) as z:
        ad = set(z.namelist())
    bul = re.compile(r"^(.*?)(\d+)\.csv$")
    return {m[2]: m[1] for a in sorted(ad) if (m := bul.match(a)) and f"{m[1]}{m[2]}_image.csv" in ad}


def klip_tahmin(klip: str, zip_yol: Path, hz: float | None = 10.0) -> HamMac:
    """sn-gamestate çıktı zip'inden (`<önek>{klip}.csv`, `{klip}_image.csv`) oku."""
    t, nk = tahmin_tablosu_zip(klip, zip_yol)
    return ham_mac(t, nk, f"gsr_{klip}_tahmin", hz)


def tahmin_ham_zip(klip: str, zip_yol: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """sn-gamestate ham çıktısı (`0xx.csv`, `0xx_image.csv`) olduğu gibi (V5: top ve kamera parametreleri için)."""
    onek = tahmin_klipleri(zip_yol)[klip]
    with zipfile.ZipFile(zip_yol) as z:
        return tuple(pd.read_csv(z.open(f"{onek}{klip}{s}.csv")) for s in ("", "_image"))


def tahmin_tablosu_zip(klip: str, zip_yol: Path) -> tuple[pd.DataFrame, int]:
    return tahmin_tablosu(*tahmin_ham_zip(klip, zip_yol))


def eslesme(etiket: pd.DataFrame, tahmin: pd.DataFrame, esik: float = 5.0) -> pd.DataFrame:
    """Aynı karede aynı (takım, rol) grubunda Hungarian eşleme → [kare, id_et, id_tah, mesafe]; eşik üstü sayılmaz."""
    et = etiket[etiket["rol"] != "top"]
    tg = {k: g for k, g in tahmin.groupby(["kare", "takim", "rol"])}
    sat = []
    for k, g in et.groupby(["kare", "takim", "rol"]):
        if k not in tg:
            continue
        m = np.linalg.norm(g[["x", "y"]].to_numpy()[:, None] - tg[k][["x", "y"]].to_numpy()[None], axis=-1)
        i, j = linear_sum_assignment(m)
        ok = m[i, j] <= esik
        sat.append(pd.DataFrame(dict(kare=k[0], id_et=g.track_id.to_numpy()[i[ok]],
                                     id_tah=tg[k].track_id.to_numpy()[j[ok]], mesafe=m[i, j][ok])))
    return pd.concat(sat, ignore_index=True) if sat else pd.DataFrame(dict(kare=[], id_et=[], id_tah=[], mesafe=[]))


def konum_hatasi(etiket: pd.DataFrame, tahmin: pd.DataFrame, esik: float = 5.0) -> tuple[np.ndarray, int, int]:
    """Aynı karede aynı (takım, rol) grubunda Hungarian eşleme. → (eşleşenlerin hataları m, eşleşen sayısı, etiket nesne sayısı).

    Top ve takımı bilinmeyen (-1) tahminler dahil değil (top tahminde yok); eşik üstü eşleşme sayılmaz.
    """
    e = eslesme(etiket, tahmin, esik)
    return e["mesafe"].to_numpy(), len(e), int((etiket["rol"] != "top").sum())
