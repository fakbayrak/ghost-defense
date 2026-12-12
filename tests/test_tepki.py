"""scripts/tepki_degerlendir.py: E4 kaydırma/seçim ve üretilen-hücum çarpışma oranı (plan 2026-12-10-tepki-veren-hucum.md)."""
import importlib.util
from pathlib import Path

import torch

_yol = Path(__file__).resolve().parents[1] / "scripts" / "tepki_degerlendir.py"
_spec = importlib.util.spec_from_file_location("tepki_degerlendir", _yol)
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)


def _yigin(top_xy=(80.0, 30.0)):
    L = 5
    hedef = torch.zeros(1, L, 11, 2)
    hedef[..., 0] = torch.tensor([100., 95, 96, 97, 98, 60, 61, 62, 63, 64, 65])   # slot 0 kaleci (en geride)
    hedef[..., 1] = torch.tensor([34., 10, 20, 30, 50, 5, 6, 7, 8, 9, 10])
    top = torch.zeros(1, L, 3)
    top[..., 0], top[..., 1] = top_xy
    return {"hedef": hedef, "top": top, "mask": torch.ones(1, L, 23, dtype=torch.bool), "top_sahibi": torch.zeros(1, 11, dtype=torch.bool)}


def test_bosluk_secim_ve_kaydirma():
    b = td.bosluk_kaydir(_yigin())
    assert b["sec"].tolist() == [True]
    # son hat = yuva 1–4 (x 95–98; kaleci hariç); top (80,30): en yakın yuva 3 (y 30), en uzak yuva 4 (y 50)
    assert torch.allclose(b["nokta_test"][0], torch.tensor([97.0, 30.0]))
    assert torch.allclose(b["nokta_kontrol"][0], torch.tensor([98.0, 50.0]))
    assert torch.allclose(b["hedef_test"][0, :, 3, 1], torch.full((5,), 38.0))      # y_def >= y_top → +8
    assert torch.allclose(b["hedef_kontrol"][0, :, 4, 1], torch.full((5,), 58.0))   # y 50 >= 30 → +8
    assert torch.equal(b["hedef_test"][0, :, 2], _yigin()["hedef"][0, :, 2])        # diğer savunmacılar değişmez


def test_bosluk_elemeleri():
    assert not td.bosluk_kaydir(_yigin((40.0, 30.0)))["sec"][0]            # top kendi yarısında
    y = _yigin()
    y["hedef"][..., 1] = torch.tensor([34., 10, 20, 30, 64, 5, 6, 7, 8, 9, 10])   # yuva 4 en uzak, 64+8 > 68 → saha dışı
    b = td.bosluk_kaydir(y)
    assert not b["sec"][0] and b["n_saha_disi"] == 1


def test_carpisma_uretilen():
    t = torch.zeros(1, 1, 2, 3, 2)
    t[..., 1, 0] = 0.5     # 0–1 çifti 0,5 m (çarpışma); 2 uzakta
    t[..., 2, 0] = 50.0
    valid = torch.ones(1, 2, 3, dtype=torch.bool)
    assert td.carpisma_uretilen(t, valid, torch.tensor([[True, False, False]])) == 1 / 2   # çiftler (0,1) ve (0,2)
    assert td.carpisma_uretilen(t, valid, torch.tensor([[False, False, True]])) == 0       # (0,2),(1,2) uzak; (0,1) ikisi de verilen
