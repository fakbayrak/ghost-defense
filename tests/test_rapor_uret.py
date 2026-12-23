"""rapor_uret: LaTeX -> OMML, md blok ayrıştırma, roma rakamı, satır içi biçim (Word gerekmez)."""
import sys
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rapor_uret as R  # noqa: E402

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _gecerli(xml: str) -> etree._Element:
    return etree.fromstring(xml.replace("<m:oMath>", f"<m:oMath {M}>", 1))


def test_denklem_omml():
    for tex in (r"c_t = \sqrt{\bar\alpha_t}\, c_0 + \sqrt{1-\bar\alpha_t}\, \epsilon",
                r"\text{ADE} = \frac{\sum_{n,\tau} m_{n,\tau}\,\lVert \hat x_{n,\tau}-x_{n,\tau}\rVert_2}{\sum_{n,\tau} m_{n,\tau}}",
                r"\mathcal{L}_{\text{dif}} = \mathbb{E}_{t,\epsilon}\Big[ \tfrac{1}{|M|}\textstyle\sum_{(n,\tau)\in M} x \Big]"):
        e = _gecerli(R.latex_omml(tex))
        assert e.tag.endswith("oMath")
    assert not R.UYARILAR


def test_bloklar_ve_satir_ici():
    md = "# 4. B\n\nMetin **kalın $W_1$** ve `kod`.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n$$ x = 1 \\tag{3.1} $$\n\n![Şekil 4.1 Açıklama.](a.png)\n"
    b = R.bloklar(md)
    assert [x[0] for x in b] == ["h", "p", "tbl", "eq", "img"]
    assert b[2][1] == [["a", "b"], ["1", "2"]] and b[3][2] == "3.1"
    etree.fromstring(f"<w:p {M}>{R.satir_ici(b[1][1])}</w:p>")


def test_roma_ve_siralama():
    assert [R.roma(n) for n in (4, 8, 9, 11)] == ["iv", "viii", "ix", "xi"]
    assert sorted(["Çelik", "Cem", "Dal", "Zeki"], key=R.turk_anahtar) == ["Cem", "Çelik", "Dal", "Zeki"]
