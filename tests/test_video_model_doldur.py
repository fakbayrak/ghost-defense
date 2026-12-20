import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import video_model_doldur as vm  # noqa: E402
from ghostdef.modeller.difuzyon import HayaletDifuzyon  # noqa: E402


def test_uret_maskesi():
    mask = torch.ones(1, 4, 11, dtype=torch.bool)
    bil = mask.clone()
    bil[:, 2:, 1] = False           # kısmen bilinen → üretilir
    bil[:, :, 2] = False            # hiç bilinmeyen → üretilir
    bil[:, :, 3] = False            # topa sahip → hep verilir
    mask[:, :, 4:] = False          # boş yuvalar → verilir
    ts = torch.zeros(1, 11, dtype=torch.bool)
    ts[0, 3] = True
    u = vm.uret_maskesi(bil, mask, ts)
    assert u[0, :4].tolist() == [False, True, True, False] and not u[0, 4:11].any() and u[0, 11:].all()


def test_gozlenen_yuva_kareleri_birebir_korunur():
    torch.manual_seed(0)
    m = HayaletDifuzyon("A", d=16, baslik=2, blok=1, ff=16, ortak=True, T=10, K=2, S=2, saha_izdusum=True).eval()
    B, L = 2, 50
    y = {"hucum": torch.rand(B, L, 11, 2) * 50 + 20, "hedef": torch.rand(B, L, 11, 2) * 50 + 20,
         "top": torch.cat([torch.rand(B, L, 2) * 50 + 20, torch.zeros(B, L, 1)], -1),
         "mask": torch.ones(B, L, 23, dtype=torch.bool), "gorunur": torch.ones(B, L, 23, dtype=torch.bool),
         "top_sahibi": torch.zeros(B, 11, dtype=torch.bool)}
    y["top_sahibi"][:, 0] = True
    y["gorunur"][:, 20:35, 5] = False        # yuva 5: ortada boşluk (kare bazlı karışık)
    y["gorunur"][:, :, 7] = False            # yuva 7: hiç görülmüyor
    out, u = vm.hucum_uret(m, y, 2, 0, "cpu")
    assert out.shape == (B, 2, L, 11, 2) and u[:, [5, 7]].all() and not u[:, [0, 1, 2]].any()
    bil = y["gorunur"][..., :11]
    assert torch.allclose(out, y["hucum"][:, None], atol=1e-3) is False       # üretilenler değişti
    assert (out - y["hucum"][:, None]).norm(dim=-1).masked_select(bil[:, None].expand_as(out[..., 0])).max() < 1e-4
    assert not torch.isnan(out).any()
