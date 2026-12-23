"""docs/rapor/*.md -> docs/rapor/Bitirme_Raporu_Faruk_Akbayrak.docx (AKÜ bitirme projesi şablonu).

Metnin tek kaynağı md dosyalarıdır. Belge şablondan (docs/rapor/sablon.docx) açılır; kendi stilleri
(Balk1-6, NormalWeb, T1-T5, ekillerTablosu) ve bölüm/altbilgi ayarları korunur, örnek içerik ve bilgi notları silinir.

Kullanım:  python scripts/rapor_uret.py [--word-yok] [--cikti YOL] [--pdf YOL]
Word kuruluysa (COM, PowerShell) alanlar (içindekiler, şekil/çizelge dizinleri) güncellenir, sayfa sayısı
"ix + N sayfa" satırlarına yazılır ve PDF üretilir; yoksa belge Word'de Ctrl+A, F9 ile güncellenmelidir.
Bağımlılık: python-docx (yalnız bu araç için; pyproject'e eklenmemiştir).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Emu, Pt

KOK = Path(__file__).resolve().parents[1]
RAPOR = KOK / "docs" / "rapor"
SABLON = RAPOR / "sablon.docx"
CIKTI = RAPOR / "Bitirme_Raporu_Faruk_Akbayrak.docx"
BOLUMLER = ["01_giris.md", "02_literatur.md", "03_materyal_metot.md", "04_bulgular.md", "05_tartisma_sonuc.md"]
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"')
GENISLIK = 8502  # twip: A4, 3 cm kenar boşlukları → 15 cm
UYARILAR: list[str] = []


def uyar(m: str) -> None:
    UYARILAR.append(m)
    print("UYARI:", m, file=sys.stderr)


# ---------------------------------------------------------------- LaTeX -> OMML
YUNAN = {"alpha": "α", "beta": "β", "lambda": "λ", "sigma": "σ", "tau": "τ", "epsilon": "ε", "mu": "μ"}
OZEL = {"lVert": "‖", "rVert": "‖", "|": "‖", ",": "\u2009", " ": " ", "qquad": "\u2003\u2003", "quad": "\u2003",
        "{": "{", "}": "}", "in": "∈", "le": "≤", "sim": "∼", "cdot": "·", "times": "×", "approx": "≈", "pm": "±"}
ATLA = {"big", "Big", "bigg", "Bigg", "textstyle", "displaystyle"}


def _lex(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if m:
                out.append("\\" + m.group(1)); i += len(m.group(0))
            else:
                out.append("\\" + s[i + 1]); i += 2
        else:
            out.append(c); i += 1
    return out


class _Ayrac:
    def __init__(self, toks: list[str]):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def seq(self) -> list:
        out = []
        while self.peek() not in (None, "}"):
            a = self.atom()
            if isinstance(a, tuple) and a[0] == "nary":  # nary gövdeyi grubun kalanı kadar alır
                a = a[:4] + (self.seq(),)
                out.append(a)
                break
            out.append(a)
        return out

    def arg(self):
        a = self.atom()
        return a[1] if isinstance(a, tuple) and a[0] == "grp" else [a]

    def atom(self):
        t = self.t[self.i]; self.i += 1
        if t == "{":
            g = self.seq()
            if self.peek() == "}":
                self.i += 1
            return ("grp", g)
        base = self._temel(t)
        sub = sup = None
        while self.peek() in ("^", "_"):
            k = self.t[self.i]; self.i += 1
            v = self.arg()
            if k == "^":
                sup = v
            else:
                sub = v
        if base[0] == "nary":
            return ("nary", base[1], sub, sup, [])
        if sub is None and sup is None:
            return base
        return ("ss", base, sub, sup)

    def _temel(self, t: str):
        if not t.startswith("\\"):
            return ("r", t)
        n = t[1:]
        if n in ("frac", "tfrac"):
            return ("frac", self.arg(), self.arg())
        if n == "sqrt":
            return ("sqrt", self.arg())
        if n == "hat":
            return ("acc", "\u0302", self.arg())
        if n == "bar":
            return ("bar", self.arg())
        if n in ("mathcal", "mathbb"):
            return ("sty", "script" if n == "mathcal" else "double-struck", self._metin(self.arg()))
        if n == "text":
            return ("nor", self._metin(self.arg()))
        if n in ("min", "max"):
            return ("nor", n)
        if n == "sum":
            return ("nary", "∑")
        if n in ATLA:
            return ("r", "")
        if n in YUNAN:
            return ("r", YUNAN[n])
        if n in OZEL:
            return ("r", OZEL[n])
        uyar(f"bilinmeyen LaTeX komutu: {t}")
        return ("nor", n)

    @staticmethod
    def _metin(nodes) -> str:
        return "".join(x[1] for x in nodes if isinstance(x, tuple) and x[0] == "r")


_MSZ = 24


def _mr(text: str, mrpr: str = "") -> str:
    if not text:
        return ""
    w = f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="{_MSZ}"/><w:szCs w:val="{_MSZ}"/></w:rPr>'
    return f"<m:r>{('<m:rPr>' + mrpr + '</m:rPr>') if mrpr else ''}{w}<m:t xml:space=\"preserve\">{escape(text)}</m:t></m:r>"


def _omml(nodes: list) -> str:
    out, buf = [], ""
    for n in nodes:  # ardışık düz karakterleri tek m:r'de topla
        if n[0] == "r":
            buf += n[1]
            continue
        out.append(_mr(buf)); buf = ""
        out.append(_omml_tek(n))
    out.append(_mr(buf))
    return "".join(out)


def _omml_tek(n) -> str:
    k = n[0]
    if k == "grp":
        return _omml(n[1])
    if k == "nor":
        return _mr(n[1], "<m:nor/>")
    if k == "sty":
        return _mr(n[2], f'<m:scr m:val="{n[1]}"/><m:sty m:val="p"/>')
    if k == "frac":
        return f"<m:f><m:fPr><m:ctrlPr/></m:fPr><m:num>{_omml(n[1])}</m:num><m:den>{_omml(n[2])}</m:den></m:f>"
    if k == "sqrt":
        return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{_omml(n[1])}</m:e></m:rad>'
    if k == "acc":
        return f'<m:acc><m:accPr><m:chr m:val="{n[1]}"/></m:accPr><m:e>{_omml(n[2])}</m:e></m:acc>'
    if k == "bar":
        return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{_omml(n[1])}</m:e></m:bar>'
    if k == "ss":
        _, b, sub, sup = n
        e = _omml([b])
        if sub is not None and sup is not None:
            return f"<m:sSubSup><m:e>{e}</m:e><m:sub>{_omml(sub)}</m:sub><m:sup>{_omml(sup)}</m:sup></m:sSubSup>"
        if sub is not None:
            return f"<m:sSub><m:e>{e}</m:e><m:sub>{_omml(sub)}</m:sub></m:sSub>"
        return f"<m:sSup><m:e>{e}</m:e><m:sup>{_omml(sup)}</m:sup></m:sSup>"
    if k == "nary":
        _, ch, sub, sup, e = n
        gizle = ("" if sub is not None else '<m:subHide m:val="1"/>') + ("" if sup is not None else '<m:supHide m:val="1"/>')
        return (f'<m:nary><m:naryPr><m:chr m:val="{ch}"/><m:limLoc m:val="undOvr"/>{gizle}</m:naryPr>'
                f"<m:sub>{_omml(sub) if sub else ''}</m:sub><m:sup>{_omml(sup) if sup else ''}</m:sup><m:e>{_omml(e)}</m:e></m:nary>")
    return ""


def latex_omml(latex: str, sz: int = 24) -> str:
    """LaTeX alt kümesi -> <m:oMath>…</m:oMath> (dize)."""
    global _MSZ
    _MSZ = sz
    p = _Ayrac(_lex(latex))
    nodes = p.seq()
    if p.i < len(p.t):
        uyar(f"LaTeX ayrıştırması tamamlanmadı: {latex[:60]}")
    return f"<m:oMath>{_omml(nodes)}</m:oMath>"


# ---------------------------------------------------------------- satır içi biçim
def rpr(b=False, i=False, sz=24, kod=False, ust=False, alt=False, alt_ind=False) -> str:
    """alt=True: Balk6 stilinin (Cambria, italik, mavi) üzerine Times New Roman, düz, siyah yazar."""
    if kod:
        f = '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
    else:
        f = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>' if alt else ""
    it = "<w:i/><w:iCs/>" if i else ('<w:i w:val="0"/><w:iCs w:val="0"/>' if alt else "")
    bo = "<w:b/><w:bCs/>" if b else ""
    ren = '<w:color w:val="auto"/>' if alt else ""
    sup = '<w:vertAlign w:val="superscript"/>' if ust else ('<w:vertAlign w:val="subscript"/>' if alt_ind else "")
    return f'<w:rPr>{f}{bo}{it}{ren}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>{sup}</w:rPr>'


def run(t: str, **k) -> str:
    return f'<w:r>{rpr(**k)}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>' if t else ""


_INL = re.compile(r"(`[^`]+`)|(\$[^$\n]+\$)|(\*\*.+?\*\*)|(\*[^\s*](?:[^*]*?[^\s*])?\*)|(<https?://[^\s>]+>)")  # son grup: md otomatik bağlantı -> tıklanabilir HYPERLINK


def hucre_icerik(hucre: str, baslik: bool, sz: int) -> str:
    """Yalnız formülden oluşan hücreyi sola yaslı OMML paragrafı yapar (aksi halde Word ortalar)."""
    m = re.fullmatch(r"\$([^$\n]+)\$", hucre)
    if not m:
        return satir_ici(hucre, b=baslik, sz=sz)
    return ('<m:oMathPara><m:oMathParaPr><m:jc m:val="left"/></m:oMathParaPr>' + latex_omml(m.group(1), sz) + "</m:oMathPara>")


def satir_ici(metin: str, b=False, i=False, sz=24, alt=False) -> str:
    out, pos = [], 0
    for m in _INL.finditer(metin):
        out.append(run(metin[pos:m.start()], b=b, i=i, sz=sz, alt=alt))
        s = m.group(0)
        if m.group(1):
            out.append(run(s[1:-1], b=b, i=i, sz=max(sz - 2, 18), kod=True))
        elif m.group(2):
            ind = re.fullmatch(r"\$_\{?(\w+)\}?\$", s)  # "minSADE$_K$": öncesi metin olan tek başına alt simge
            out.append(run(ind.group(1), b=b, i=True, sz=sz, alt=alt, alt_ind=True) if ind else latex_omml(s[1:-1], sz))
        elif m.group(3):
            out.append(satir_ici(s[2:-2], True, i, sz, alt))
        elif m.group(5):
            url = s[1:-1]
            out.append(alan(f'HYPERLINK "{url}"', f'<w:r><w:rPr><w:color w:val="0563C1"/><w:u w:val="single"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr><w:t xml:space="preserve">{escape(url)}</w:t></w:r>'))
        else:
            out.append(satir_ici(s[1:-1], b, True, sz, alt))
        pos = m.end()
    out.append(run(metin[pos:], b=b, i=i, sz=sz, alt=alt))
    return "".join(out)


def alan(komut: str, sonuc_xml: str, rp: str = "", bitis: bool = True) -> str:
    """Karmaşık alan (fldChar) -> run dizisi. rp: alan komutu run'larının biçimi (sonuç bu biçimi devralır)."""
    return (f'<w:r>{rp}<w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r>{rp}<w:instrText xml:space="preserve"> {escape(komut)} </w:instrText></w:r>'
            f'<w:r>{rp}<w:fldChar w:fldCharType="separate"/></w:r>' + sonuc_xml
            + (f'<w:r>{rp}<w:fldChar w:fldCharType="end"/></w:r>' if bitis else ""))


def toc_alani(r, komut: str, stil: str, ppr: str, yer: str) -> None:
    """TOC alanı iki paragrafta: sonuç + alan sonunu taşıyan 1 pt'lik paragraf (Word güncellemede ayrı boş satır bırakmasın)."""
    r.par(alan(komut, yer, bitis=False), stil, ppr)
    r.par('<w:r><w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>', stil,
          # Gizli paragraf işareti: paragraf sonrakiyle birleşir; dizin sayfayı tam doldurursa tek başına yeni sayfaya düşüp boş sayfa bırakmaz.
          '<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/><w:ind w:left="0" w:firstLine="0"/>'
          '<w:rPr><w:vanish/><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>')


# ---------------------------------------------------------------- md okuma
def md_oku(yol: Path) -> str:
    t = re.sub(r"<!--.*?-->", "", yol.read_text(encoding="utf-8"), flags=re.S)
    t = re.sub(r"(?<=\S)  +(?=\S)", " ", t)  # yorum silinince kalan çift boşluk
    return re.sub(r"[ \t]+$", "", t, flags=re.M)


def bloklar(t: str) -> list[tuple]:
    """md -> [(tur, ...)]: h(seviye,metin) p(metin) li(liste) tbl(satirlar) img(alt,yol) eq(latex,etiket)."""
    L, out, i = t.split("\n"), [], 0
    while i < len(L):
        s = L[i].rstrip()
        if not s.strip():
            i += 1; continue
        if s.startswith("$$"):
            tam = s
            while tam.count("$$") < 2 and i + 1 < len(L):
                i += 1; tam += " " + L[i].strip()
            g = tam.strip()[2:-2].strip()
            m = re.search(r"\\tag\{([^}]*)\}", g)
            out.append(("eq", re.sub(r"\\tag\{[^}]*\}", "", g).strip(), m.group(1) if m else ""))
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            out.append(("h", len(m.group(1)), m.group(2).strip())); i += 1; continue
        m = re.match(r"^!\[(.*)\]\((.*)\)\s*$", s)
        if m:
            out.append(("img", m.group(1), m.group(2))); i += 1; continue
        if s.lstrip().startswith("|"):
            rows = []
            while i < len(L) and L[i].lstrip().startswith("|"):
                rows.append([c.strip() for c in L[i].strip().strip("|").split("|")]); i += 1
            rows = [r for r in rows if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
            out.append(("tbl", rows)); continue
        if re.match(r"^\s*([-*]|\d+\.)\s+", s):
            items = []
            while i < len(L) and L[i].strip():
                mm = re.match(r"^\s*([-*]|\d+\.)\s+(.*)$", L[i])
                if mm:
                    items.append([mm.group(1), mm.group(2).strip()])
                elif items:
                    items[-1][1] += " " + L[i].strip()
                else:
                    break
                i += 1
            out.append(("li", items)); continue
        par = [s.strip()]
        i += 1
        while i < len(L) and L[i].strip() and not re.match(r"^(#{1,4}\s|!\[|\$\$|\|)", L[i].lstrip()):
            par.append(L[i].strip()); i += 1
        out.append(("p", " ".join(par)))
    return out


# ---------------------------------------------------------------- belge yapıcı
class Rapor:
    def __init__(self, sayfa_rm: str = "[ix]", sayfa_n: str = "[N]"):
        self.d = docx.Document(str(SABLON))
        self.body = self.d.element.body
        self.rm, self.n = sayfa_rm, sayfa_n
        self.say = {"Şekil": {}, "Çizelge": {}}  # bölüm -> sayaç (md etiketini doğrulamak için)
        self.stats = {"Balk2": 0, "Balk3": 0, "Balk4": 0, "tablo": 0, "sekil": 0, "denklem": 0, "p": 0}

    # -- düşük düzey
    def ekle(self, xml: str):
        kok = re.match(r"<(w:\w+)", xml).group(1)
        el = parse_xml(xml.replace(f"<{kok}", f"<{kok} {NS}", 1))
        self.body.find(qn("w:sectPr")).addprevious(el)
        return el

    def par(self, icerik: str, stil: str | None = None, ppr: str = "") -> object:
        st = f'<w:pStyle w:val="{stil}"/>' if stil else ""
        return self.ekle(f"<w:p><w:pPr>{st}{ppr}</w:pPr>{icerik}</w:p>")

    def baslik(self, stil: str, metin: str, yeni_sayfa: bool = False):
        pb = "<w:pageBreakBefore/>" if yeni_sayfa else ""
        sp = '<w:spacing w:before="%d" w:after="120" w:line="360" w:lineRule="auto"/>' % (240 if stil in ("Balk3", "Balk4") else 0)
        kn = "<w:keepNext/>" if stil in ("Balk1", "Balk2", "Balk3") else ""
        self.par(f'<w:r><w:t xml:space="preserve">{escape(metin)}</w:t></w:r>', stil, f"{kn}{pb}{sp}")
        if stil in self.stats:
            self.stats[stil] += 1

    def govde(self, metin: str):
        self.par(satir_ici(metin), None, '<w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>')
        self.stats["p"] += 1

    def liste(self, items):
        for isaret, m in items:
            ist = "•" if isaret in "-*" else isaret
            self.par(run(ist + "\t") + satir_ici(m), None,
                     '<w:tabs><w:tab w:val="left" w:pos="567"/></w:tabs><w:spacing w:after="60" w:line="360" w:lineRule="auto"/>'
                     '<w:ind w:left="567" w:hanging="340"/><w:jc w:val="both"/>')

    def denklem(self, latex: str, etiket: str):
        self.par('<w:r><w:tab/></w:r>' + latex_omml(latex) + '<w:r><w:tab/></w:r>' + (run(f"({etiket})") if etiket else ""), None,
                 f'<w:tabs><w:tab w:val="center" w:pos="{GENISLIK // 2}"/><w:tab w:val="right" w:pos="{GENISLIK}"/></w:tabs>'
                 '<w:spacing w:before="60" w:after="120" w:line="360" w:lineRule="auto"/>')
        self.stats["denklem"] += 1

    def altyazi(self, tur: str, etiket_no: str, metin: str, ust_bag: bool):
        """Balk6 altyazı: kalın 'Şekil 4.' + SEQ alanı + açıklama (Word 'Tablo/Şekil dizini' \\c ile toplar)."""
        bolum, sira = etiket_no.split(".")
        self.say[tur][bolum] = self.say[tur].get(bolum, 0) + 1
        if self.say[tur][bolum] != int(sira):
            uyar(f"{tur} {etiket_no}: md numarası sırayla uyuşmuyor (beklenen {bolum}.{self.say[tur][bolum]})")
        r = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
        sz = '<w:sz w:val="22"/><w:szCs w:val="22"/>'
        kalin = f'<w:rPr>{r}<w:b/><w:bCs/><w:i w:val="0"/><w:color w:val="auto"/>{sz}</w:rPr>'
        duz = f'<w:rPr>{r}<w:i w:val="0"/><w:iCs w:val="0"/><w:color w:val="auto"/>{sz}</w:rPr>'
        no = f'<w:r>{kalin}<w:t>{sira}</w:t></w:r>'
        ic = (f'<w:r>{kalin}<w:t xml:space="preserve">{tur} {bolum}.</w:t></w:r>' + alan(f"SEQ {tur} \\* ARABIC \\r {int(sira)}", no, kalin)
              + f'<w:r>{duz}<w:t xml:space="preserve"> </w:t></w:r>' + satir_ici(metin, sz=22, alt=True))
        kn = "<w:keepNext/>" if ust_bag else ""
        self.par(ic, "Balk6", f'{kn}<w:spacing w:before="{60 if ust_bag else 0}" w:after="{120 if ust_bag else 200}"/>'
                 f'<w:ind w:left="1106" w:hanging="1106"/><w:jc w:val="both"/><w:rPr>{r}{sz}</w:rPr>')

    def resim(self, alt: str, yol: str):
        if alt.startswith("Logo:"):  # numarasız, altyazısız küçük logo (veri sağlayıcı şartı, ör. StatsBomb)
            dosya = (RAPOR / yol).resolve()
            if not dosya.exists():
                uyar(f"logo dosyası yok: {yol}")
                return
            p = self.d.add_paragraph()
            p._p.insert(0, parse_xml(f'<w:pPr {NS}><w:spacing w:before="60" w:after="120"/><w:jc w:val="center"/></w:pPr>'))
            sh = p.add_run().add_picture(str(dosya), width=Emu(int(4.0 * 360000)))
            sh._inline.docPr.set("descr", alt[5:].strip())
            return
        m = re.match(r"^(Şekil|Çizelge)\s+((?:Ek\s+)?\d+\.\d+)\s+(.*)$", alt)
        if not m:
            uyar(f"şekil altyazısı beklenen biçimde değil: {alt[:50]}")
            return
        dosya = (RAPOR / yol).resolve()
        p = self.d.add_paragraph()
        pe = p._p
        pe.insert(0, parse_xml(f'<w:pPr {NS}><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/></w:pPr>'))
        if dosya.exists():
            from PIL import Image
            with Image.open(dosya) as im:
                w, h = im.size
            en = min(15.0, 9.5 * w / h)  # cm: sayfa genişliği ve yükseklik (9,5 cm) sınırı
            sh = p.add_run().add_picture(str(dosya), width=Emu(int(en * 360000)))
            sh._inline.docPr.set("descr", m.group(3))
        else:
            uyar(f"şekil dosyası yok: {yol}")
            p.add_run(f"[Şekil dosyası bulunamadı: {yol}]")
        self.altyazi("Şekil", m.group(2), m.group(3), False)
        self.stats["sekil"] += 1

    def tablo(self, satirlar: list[list[str]], altyazi: tuple | None, sz: int = 20, genislik: list[int] | None = None):
        n = max(len(r) for r in satirlar)
        satirlar = [r + [""] * (n - len(r)) for r in satirlar]
        if genislik is None:
            w = [max(min(len(re.sub(r"[$*`]", "", r[c])), 36) for r in satirlar) + 5 for c in range(n)]
            top = sum(w)
            # en uzun sözcük sütuna sığmalı (başlıkta sözcük ortadan bölünmesin): ~sz*5 twip/karakter
            alt_sinir = [max(max((len(x) for x in re.sub(r"[$*`]", "", r[c]).split()), default=1) for r in satirlar) * (sz * 5 + 5) + 140
                         for c in range(n)]
            genislik = [max(int(GENISLIK * x / top), alt_sinir[c], 650) for c, x in enumerate(w)]
            fazla = sum(genislik) - GENISLIK
            while fazla > 0:  # taşan genişliği en geniş sütunlardan al
                c = max(range(n), key=lambda k: genislik[k] - alt_sinir[k])
                al = min(fazla, max(genislik[c] - alt_sinir[c], 0) or fazla)
                genislik[c] -= al; fazla -= al
            genislik[-1] += GENISLIK - sum(genislik)
        sayi = re.compile(r"^[−+\-]?[\d.,]+(\s*±\s*[\d.,]+)?(\s*%|\s*×)?$|^—$")
        orta = [all(sayi.match(r[c]) for r in satirlar[1:] if r[c]) and any(r[c] for r in satirlar[1:]) for c in range(n)]
        cizgi = lambda k: f'<w:{k} w:val="single" w:sz="8" w:space="0" w:color="auto"/>'  # noqa: E731
        if altyazi:
            self.altyazi("Çizelge", altyazi[0], altyazi[1], True)
        x = [f'<w:tbl><w:tblPr><w:tblW w:w="{GENISLIK}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
             '<w:tblCellMar><w:top w:w="20" w:type="dxa"/><w:left w:w="60" w:type="dxa"/><w:bottom w:w="20" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar>'
             '<w:tblLook w:val="04A0"/></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{g}"/>' for g in genislik) + "</w:tblGrid>"]
        kisa = len(satirlar) <= 14  # kısa tablolar bütün kalır; uzunlarda yalnız başlık + ilk satır
        for ri, r in enumerate(satirlar):
            son = ri == len(satirlar) - 1
            kn = 1 if (kisa and not son) or (not kisa and ri < 2) else 0
            x.append("<w:tr><w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if ri == 0 else "") + "</w:trPr>")
            for c, hucre in enumerate(r):
                kb = (cizgi("top") if ri == 0 else "") + (cizgi("bottom") if ri == 0 or son else "")
                jc = "center" if orta[c] else "left"
                x.append(f'<w:tc><w:tcPr><w:tcW w:w="{genislik[c]}" w:type="dxa"/><w:tcBorders>{kb}</w:tcBorders><w:vAlign w:val="center"/></w:tcPr>'
                         f'<w:p><w:pPr><w:keepNext w:val="{kn}"/><w:spacing w:before="20" w:after="20"/><w:jc w:val="{jc}"/></w:pPr>'
                         f"{hucre_icerik(hucre, ri == 0, sz)}</w:p></w:tc>")
            x.append("</w:tr>")
        x.append("</w:tbl>")
        self.ekle("".join(x))
        self.par("", None, '<w:spacing w:after="120"/><w:rPr><w:sz w:val="12"/></w:rPr>')
        self.stats["tablo"] += 1


# ---------------------------------------------------------------- bölümler
def bolum_isle(r: Rapor, dosya: Path, sayfa_kes: bool = True) -> None:
    bl = bloklar(md_oku(dosya))
    k = 0
    while k < len(bl):
        b = bl[k]
        if b[0] == "h":
            stil = {1: "Balk2", 2: "Balk3", 3: "Balk4", 4: "Balk5"}[b[1]]
            r.baslik(stil, b[2], yeni_sayfa=(b[1] == 1 and sayfa_kes))
        elif b[0] == "p":
            m = re.match(r"^Çizelge\s+((?:Ek\s+)?\d+\.\d+)\s+(.*)$", b[1])
            if m and k + 1 < len(bl) and bl[k + 1][0] == "tbl":
                r.tablo(bl[k + 1][1], (m.group(1), m.group(2)))
                k += 1
            else:
                r.govde(b[1])
        elif b[0] == "tbl":
            r.tablo(b[1], None)
        elif b[0] == "img":
            r.resim(b[1], b[2])
        elif b[0] == "eq":
            r.denklem(b[1], b[2])
        elif b[0] == "li":
            r.liste(b[1])
        k += 1


def turk_anahtar(s: str) -> str:
    tr = str.maketrans({"Ç": "c~", "ç": "c~", "Ğ": "g~", "ğ": "g~", "İ": "i", "I": "h~", "ı": "h~", "Ö": "o~", "ö": "o~",
                        "Ş": "s~", "ş": "s~", "Ü": "u~", "ü": "u~"})
    return re.sub(r"[^a-z0-9~ ]", "", s.translate(tr).lower())


def kaynaklar(r: Rapor) -> None:
    t = md_oku(RAPOR / "kaynak_listesi.md")
    girdiler, gorulen = [], set()
    for blok in re.split(r"\n\s*\n", t):
        blok = blok.strip()
        if not blok or blok.startswith("#"):
            continue
        blok = " ".join(blok.split())
        if blok in gorulen:
            uyar(f"kaynak listesinde yinelenen girdi atlandı: {blok[:50]}")
            continue
        gorulen.add(blok)
        girdiler.append(blok)
    girdiler.sort(key=lambda s: turk_anahtar(s))
    r.baslik("Balk2", "6. KAYNAKLAR", yeni_sayfa=True)
    for g in girdiler:
        r.par(satir_ici(g), None, '<w:spacing w:before="120" w:line="360" w:lineRule="auto"/><w:ind w:left="709" w:hanging="709"/><w:jc w:val="both"/>')
    r.stats["kaynak"] = len(girdiler)


# ---------------------------------------------------------------- ön kısım
def on_kisim_ayir(t: str) -> dict[str, str]:
    parcalar = re.split(r"^## ", t, flags=re.M)[1:]
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1] for p in parcalar}


def kapak_doldur(el, metin: str) -> None:
    """Paragrafın ilk metinli run'ının biçimini koruyup içeriği `metin` yapar; çizim/yorum run'larını siler."""
    ref = None
    for run_ in el.findall(qn("w:r")):
        if run_.find(qn("w:t")) is not None and run_.find(qn("w:rPr")) is not None:
            ref = run_; break
    ppr = el.find(qn("w:pPr"))
    rp = copy.deepcopy(ref.find(qn("w:rPr"))) if ref is not None else None
    for c in list(el):
        if c is not ppr:
            el.remove(c)
    yeni = parse_xml(f'<w:r {NS}><w:t xml:space="preserve">{escape(metin)}</w:t></w:r>')
    if rp is not None:
        yeni.insert(0, rp)
    el.append(yeni)


TOF_PPR = '<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="8494"/></w:tabs><w:spacing w:after="0"/><w:ind w:left="907" w:hanging="907"/>'


def on_kisim_tam(r: Rapor, sk: dict) -> None:
    """kapak + özet + abstract + içindekiler + simgeler + dizinler (tek bölüm, roma numaralı)."""
    t = md_oku(RAPOR / "00_on_kisim.md")
    bol = on_kisim_ayir(t)
    kap = [s.strip() for s in bol["KAPAK ve İÇ KAPAK"].strip().split("\n") if s.strip()]
    univ, bolum, tez, baslik, ad, no, dan, unv, tarih = kap
    assert dan == "Danışman", kap
    P = {i: copy.deepcopy(e) for i, e in sk["kapak"].items()}
    for i, m in ((8, univ), (9, bolum), (13, tez), (17, baslik), (20, ad), (23, "Danışman"), (24, unv), (29, tarih)):
        kapak_doldur(P[i], m)
    no_p = copy.deepcopy(P[20]); kapak_doldur(no_p, no)
    for b_ in list(no_p.iter(qn("w:b"))) + list(no_p.iter(qn("w:bCs"))):
        b_.getparent().remove(b_)
    sec = r.body.find(qn("w:sectPr"))
    for i in range(7, 30):
        if i in (11, 15):  # başlık 3 satıra çıktığı için iki boş satır atlanır (kapak tek sayfada kalsın)
            continue
        sec.addprevious(P[i])
        if i == 20:
            sec.addprevious(no_p)
    sec.addprevious(copy.deepcopy(sk["sect0"]))

    for anahtar, yeni in (("ÖZET", False), ("ABSTRACT", True)):
        r.baslik("Balk1", anahtar, yeni_sayfa=yeni)
        pr = [p.strip() for p in re.split(r"\n\s*\n", bol[anahtar].strip())]
        assert len(pr) == 8, (anahtar, len(pr))
        ort = '<w:spacing w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>'
        r.par(run(pr[0].strip("*")), None, ort)
        r.par(run(pr[1].strip("*"), b=True), None, ort)
        r.par(run(pr[2]), None, ort)
        for parca in pr[3].split(", "):
            r.par(run(parca), None, ort)
        dm = re.match(r"^(Danışman|Supervisor):\s*(.*)$", pr[4])
        r.par(run(dm.group(1) + ":", b=True) + run(" " + dm.group(2)), None, ort)
        r.par(satir_ici(pr[6]), None, '<w:spacing w:before="120" w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>')
        sayfa = re.sub(r"ix \+ \[[^\]]*\]", f"{r.rm} + {r.n}", pr[5])
        r.par(run(sayfa, b=True), None, '<w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>')
        ak = re.match(r"^\*\*(.*?)\*\*\s*(.*)$", pr[7])
        r.par(run(ak.group(1), b=True) + run(" " + ak.group(2)), None,
              '<w:spacing w:line="360" w:lineRule="auto"/><w:ind w:left="2127" w:hanging="2127"/><w:jc w:val="both"/>')
    # içindekiler
    r.baslik("Balk1", "İÇİNDEKİLER DİZİNİ", yeni_sayfa=True)
    r.par(run("Sayfa", b=True), None, '<w:spacing w:line="360" w:lineRule="auto"/><w:jc w:val="right"/>')
    yer = run("[Alan güncellenmedi: Word'de Ctrl+A, F9]")
    toc_alani(r, 'TOC \\o "1-5" \\h \\z \\u', "T1", '<w:spacing w:after="0" w:line="360" w:lineRule="auto"/>', yer)
    # simgeler ve kısaltmalar
    r.baslik("Balk1", "SİMGELER ve KISALTMALAR DİZİNİ", yeni_sayfa=True)
    alt = on_kisim_ayir_h3(bol["SİMGELER ve KISALTMALAR DİZİNİ"])
    for ad_, blok in alt.items():
        r.par(run(ad_, b=True), None, '<w:keepNext/><w:spacing w:before="120" w:after="60"/>')
        tb = [b for b in bloklar(blok) if b[0] == "tbl"][0][1]
        rows = tb[1:]
        if ad_ == "Kısaltmalar":  # alfabetik (şablon kuralı)
            rows = sorted(rows, key=lambda x: turk_anahtar(re.sub(r"[$*`]", "", x[0])))
        r.tablo_duz(rows, ad_)
    # şekiller / çizelgeler
    r.baslik("Balk1", "ŞEKİLLER DİZİNİ", yeni_sayfa=True)
    r.par(run("Sayfa", b=True), "ekillerTablosu", '<w:spacing w:after="0"/><w:jc w:val="right"/>')
    toc_alani(r, 'TOC \\h \\z \\c "Şekil"', "ekillerTablosu", TOF_PPR, yer)
    r.baslik("Balk1", "ÇİZELGELER DİZİNİ", yeni_sayfa=True)
    r.par(run("Sayfa", b=True), "ekillerTablosu", '<w:spacing w:after="0"/><w:jc w:val="right"/>')
    toc_alani(r, 'TOC \\h \\z \\c "Çizelge"', "ekillerTablosu", TOF_PPR, yer)
    sec1 = copy.deepcopy(sk["sect1"])
    for br in sec1.iter(qn("w:br")):  # bölüm sonu zaten sayfa atlatır
        br.getparent().getparent().remove(br.getparent()); break
    r.body.find(qn("w:sectPr")).addprevious(sec1)


def on_kisim_ayir_h3(t: str) -> dict[str, str]:
    p = re.split(r"^### ", t, flags=re.M)[1:]
    return {x.split("\n", 1)[0].strip(): x.split("\n", 1)[1] for x in p}


def tablo_duz(self: Rapor, rows: list[list[str]], ad: str) -> None:
    """Simgeler/Kısaltmalar: başlıksız iki sütunlu, şablondaki gibi (başlık satırı 'Simge | Anlamı' atlanır)."""
    self.tablo([["Simge" if ad == "Simgeler" else "Kısaltma", "Anlamı" if ad == "Simgeler" else "Açılım"]] + rows, None, sz=22,
               genislik=[2196, GENISLIK - 2196])
    self.stats["tablo"] -= 1  # çizelge sayılmaz


Rapor.tablo_duz = tablo_duz


# ---------------------------------------------------------------- Word (COM, PowerShell)
PS = r"""
param($Docx,$Mod,$Pdf)
$w=New-Object -ComObject Word.Application; $w.Visible=$false; $w.DisplayAlerts=0
$d=$w.Documents.Open($Docx)
function Guncelle { $d.Repaginate(); foreach($t in $d.TablesOfContents){$t.Update()}; foreach($t in $d.TablesOfFigures){$t.Update()}; $d.Fields.Update() | Out-Null; $d.Repaginate() }
if($Mod -ne 'pdf'){ Guncelle; Guncelle }
$ozet=0;$giris=0
foreach($p in $d.Paragraphs){
  $ol=$p.OutlineLevel
  if($ol -le 2){
    if($ozet -eq 0 -and $ol -eq 1){$ozet=$p.Range.Information(3)}
    elseif($giris -eq 0 -and $ol -eq 2 -and $p.Range.Text.StartsWith('1. G')){$giris=$p.Range.Information(3)}
  }
  if($giris -ne 0){break}
}
$top=$d.ComputeStatistics(2)
if($Mod -eq 'son'){ $d.Save() }
if($Pdf){$d.ExportAsFixedFormat($Pdf,17)}
$d.Close($false); $w.Quit()
@{ozet=$ozet;giris=$giris;toplam=$top} | ConvertTo-Json -Compress
"""


def word_var() -> bool:
    return Path(r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE").exists()


def word_calistir(docx_yol: Path, mod: str, pdf: Path | None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ps1 = Path(tmp) / "w.ps1"
        ps1.write_text("﻿" + PS, encoding="utf-8")
        cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-Docx", str(docx_yol), "-Mod", mod]
        if pdf:
            cmd += ["-Pdf", str(pdf)]
        c = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if c.returncode != 0:
        raise RuntimeError(f"Word betiği başarısız: {c.stderr[-500:]}")
    return json.loads(c.stdout.strip().splitlines()[-1])


def roma(n: int) -> str:
    v = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for k, h in v:
        while n >= k:
            s += h; n -= k
    return s


# ---------------------------------------------------------------- ana akış
def insa(cikti: Path, rm: str, n: str) -> Rapor:
    r = Rapor(rm, n)
    b = list(r.body)
    govde_ogeleri = [e for e in b if e.tag != qn("w:sectPr")]
    sk = {"kapak": {i: copy.deepcopy(b[i]) for i in range(7, 30)}, "sect0": copy.deepcopy(b[30]), "sect1": copy.deepcopy(b[168])}
    for e in govde_ogeleri:  # şablon içeriğini (örnek metin, bilgi notları, dizinler) temizle
        r.body.remove(e)
    on_kisim_tam(r, sk)
    for f in BOLUMLER:
        bolum_isle(r, RAPOR / f)
    kaynaklar(r)
    ek = RAPOR / "06_ekler.md"
    if ek.exists():
        r.baslik("Balk1", "EKLER", yeni_sayfa=True)
        bolum_isle_ek(r, ek)
    else:
        uyar("docs/rapor/06_ekler.md yok: Ekler bölümü eklenmedi")
    # şablon notu: Şekiller/Çizelgeler dizini "önce 0, sonra 6 nk, tek satır aralığı, asılı girinti 1,6 cm"
    st = next(x for x in r.d.styles if x.style_id == "ekillerTablosu")
    pf = st.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(6), 1.0
    pf.left_indent, pf.first_line_indent = Emu(907 * 635), -Emu(907 * 635)
    cp = r.d.core_properties
    cp.title = "Futbol Yayınları İçin Derin Öğrenme Tabanlı Hayalet Savunma Sistemi"
    cp.author = "Faruk AKBAYRAK"
    cp.subject = "Bitirme Projesi Tezi"
    r.d.save(str(cikti))
    return r


def bolum_isle_ek(r: Rapor, dosya: Path) -> None:
    bolum_isle(r, dosya, sayfa_kes=False)  # ekler arka arkaya akar (sayfa tasarrufu); "EKLER" başlığı yeni sayfada


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cikti", type=Path, default=CIKTI)
    ap.add_argument("--pdf", type=Path, default=None, help="Word ile PDF de üret")
    ap.add_argument("--word-yok", action="store_true", help="alan güncelleme / sayfa sayımı yapma")
    a = ap.parse_args()
    word = word_var() and not a.word_yok
    r = insa(a.cikti, "[ix]", "[N]")
    if word:
        o = word_calistir(a.cikti, "olc", None)
        rm = o["giris"] - o["ozet"]
        n = o["toplam"] - o["giris"] + 1
        print(f"ölçüm: roma {rm}, arap {n}, toplam {o['toplam']} sayfa", file=sys.stderr)
        r = insa(a.cikti, roma(rm), str(n))
        s = word_calistir(a.cikti, "son", a.pdf)
        print(f"son: ÖZET s.{s['ozet']}, GİRİŞ s.{s['giris']}, toplam {s['toplam']} sayfa", file=sys.stderr)
    print(json.dumps({"cikti": str(a.cikti), **r.stats, "uyari": len(UYARILAR)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
