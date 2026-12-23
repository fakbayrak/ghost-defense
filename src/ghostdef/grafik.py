"""Grafiklerde Türkçe ondalık virgül (matplotlib locale'ine güvenmeden; Windows'ta tr_TR güvenilmez).

`tr_kaydet(fig, yol, ...)`: eksen tikleri + şekildeki tüm metinlerde `5.8` → `5,8`, sonra kaydeder. Yalnız biçim;
sayılar değişmez. shortcut: yalnız rakam.rakam kalıbı çevrilir (ör. "v1.5" de değişir), gerekirse ilgili metni elle yaz.
"""
import re

from matplotlib.text import Text
from matplotlib.ticker import Formatter

_ONDALIK = re.compile(r"(?<=\d)\.(?=\d)")


def tr_sayi(metin: str) -> str:
    """'5.8 m' → '5,8 m'."""
    return _ONDALIK.sub(",", metin)


class _TrBicim(Formatter):
    def __init__(self, ic):
        self.ic = ic

    def __call__(self, x, pos=None):
        return tr_sayi(self.ic(x, pos))

    def set_locs(self, locs):
        self.ic.set_locs(locs)

    def get_offset(self):
        return tr_sayi(self.ic.get_offset())


def tr_virgul(fig) -> None:
    for ax in fig.axes:
        for eksen in (ax.xaxis, ax.yaxis):
            for f, ayarla in ((eksen.get_major_formatter(), eksen.set_major_formatter),
                              (eksen.get_minor_formatter(), eksen.set_minor_formatter)):
                if not isinstance(f, _TrBicim):
                    ayarla(_TrBicim(f))
    for t in fig.findobj(Text):
        s = t.get_text()
        if s:
            t.set_text(tr_sayi(s))


def tr_kaydet(fig, yol, **kw) -> None:
    tr_virgul(fig)
    fig.savefig(yol, **kw)
