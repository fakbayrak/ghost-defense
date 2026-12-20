// Hayalet Savunma · Video Stüdyosu (W3)
// Harici bağımlılık yoktur; tüm sunucu metinleri XSS'e karşı yalnız textContent ile yazılır.

const MAKS_BOYUT_BAYT = 200 * 1024 * 1024;
const MAKS_SURE_S = 120;
const IZINLI_UZANTILAR = [".mp4", ".mov", ".mkv", ".webm"];
const YOKLAMA_ARALIK_MS = 2000;
const SAGLIK_ARALIK_MS = 15000;
const IFRAME_ZAMAN_ASIMI_MS = 12000;

const KAYNAK_ETIKET = {
  web: "Yüklenen",
  trt: "TRT",
  gsr: "GSR",
  idsse: "IDSSE",
  korner: "Korner",
  diger: "Diğer",
};

const ASAMALAR = [
  { id: "dogrulama", ad: "Doğrulama", anahtarlar: ["dogrulama", "yukleme", "hazirlik", "kontrol", "validat", "upload"] },
  { id: "tespit", ad: "Tespit & Takip", anahtarlar: ["tespit", "takip", "detect", "track"] },
  { id: "kalibrasyon", ad: "Kalibrasyon", anahtarlar: ["kalib", "homograf", "calibr"] },
  { id: "takim", ad: "Takım", anahtarlar: ["takim", "forma", "kume", "team", "jersey"] },
  { id: "hayalet", ad: "Doldurma & Hayalet", anahtarlar: ["doldur", "hayalet", "difuz", "ghost", "fill", "inpaint"] },
  { id: "paket", ad: "3D Paket", anahtarlar: ["paket", "sahne", "aktar", "export", "pack", "json"] },
];

const sayiBicim1 = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const sayiBicim0 = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 0 });

const durum = {
  sahneler: [],
  kaynakFiltre: "tumu",
  aramaMetni: "",
  aktifSahne: null, // { dosya, ad, veri_url, izleyici_url, sure_s, kaynak }
  ornekSahne: null,
  seciliDosya: null,
  seciliVideoSureS: null,
  aktifIsId: null,
  sonIsBilgisi: null,
  isCalisiyor: false,
  saglikAktifIsId: null,
  eventSource: null,
  yoklamaTimer: null,
  sureTimer: null,
  iframeTimer: null,
  isBaslangicYerelMs: null,
  isBaslangicSunucuS: 0,
  sonGonderimVerisi: null,
};

const $ = (id) => document.getElementById(id);

const ui = {
  panelAnahtar: $("panelAnahtar"),
  calismaAlani: $("calismaAlani"),
  gpuRozet: $("gpuRozet"),
  gpuMetin: $("gpuMetin"),
  aktifIsDugme: $("aktifIsDugme"),
  ustYeniSekme: $("ustYeniSekme"),
  tamEkranDugme: $("tamEkranDugme"),

  sekmeYukle: $("sekmeYukle"),
  sekmeSahneler: $("sekmeSahneler"),
  panelYukle: $("panelYukle"),
  panelSahneler: $("panelSahneler"),
  sahneSayiRozet: $("sahneSayiRozet"),

  yuklemeFormu: $("yuklemeFormu"),
  birakAlani: $("birakAlani"),
  videoGirdisi: $("videoGirdisi"),
  seciliDosyaBilgi: $("seciliDosyaBilgi"),
  seciliDosyaAdi: $("seciliDosyaAdi"),
  seciliDosyaDetay: $("seciliDosyaDetay"),
  dosyaTemizle: $("dosyaTemizle"),
  formUyari: $("formUyari"),
  formUyariMetin: $("formUyariMetin"),
  uyariBaglanDugme: $("uyariBaglanDugme"),
  baslangicS: $("baslangicS"),
  bitisS: $("bitisS"),
  topBoslukS: $("topBoslukS"),
  hucumEsik: $("hucumEsik"),
  ayarSifirla: $("ayarSifirla"),
  isBaslatDugme: $("isBaslatDugme"),
  isBaslatMetin: $("isBaslatMetin"),

  ilerlemeBolumu: $("ilerlemeBolumu"),
  ilerlemeBaslik: $("ilerlemeBaslik"),
  baglantiTipi: $("baglantiTipi"),
  isDosyaAdi: $("isDosyaAdi"),
  isGecenSure: $("isGecenSure"),
  ilerlemeCubuk: $("ilerlemeCubuk"),
  ilerlemeDolgu: $("ilerlemeDolgu"),
  isYuzde: $("isYuzde"),
  isMesaj: $("isMesaj"),
  asamaListesi: $("asamaListesi"),
  isHataKutusu: $("isHataKutusu"),
  isHataMetin: $("isHataMetin"),
  tekrarDeneDugme: $("tekrarDeneDugme"),

  sonucBolumu: $("sonucBolumu"),
  sonucBolumSayi: $("sonucBolumSayi"),
  sonucOzet: $("sonucOzet"),
  bolumListesi: $("bolumListesi"),
  atlananBolumu: $("atlananBolumu"),
  atlananOzet: $("atlananOzet"),
  atlananListesi: $("atlananListesi"),

  kaynakFiltreleri: $("kaynakFiltreleri"),
  sahneArama: $("sahneArama"),
  sahnelerYenile: $("sahnelerYenile"),
  sahneListeDurum: $("sahneListeDurum"),
  sahneListesi: $("sahneListesi"),

  sahneBolgesi: $("sahneBolgesi"),
  sahneUstSerit: $("sahneUstSerit"),
  aktifSahneKaynak: $("aktifSahneKaynak"),
  aktifSahneAdi: $("aktifSahneAdi"),
  aktifSahneMeta: $("aktifSahneMeta"),
  jsonIndirBaglanti: $("jsonIndirBaglanti"),
  seritYeniSekme: $("seritYeniSekme"),
  sahneKapatDugme: $("sahneKapatDugme"),
  bosDurum: $("bosDurum"),
  ornekSahneDugme: $("ornekSahneDugme"),
  ornekSahneMetin: $("ornekSahneMetin"),
  ornekSahneAlt: $("ornekSahneAlt"),
  bosYukleDugme: $("bosYukleDugme"),
  sahneYukleniyor: $("sahneYukleniyor"),
  sahneYukleniyorMetin: $("sahneYukleniyorMetin"),
  sahneCerceve: $("sahneCerceve"),
};

// --- Güvenli DOM yardımcıları ---
function el(etiket, ozellikler = {}, cocuklar = []) {
  const dugum = document.createElement(etiket);
  for (const [k, v] of Object.entries(ozellikler)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "className") dugum.className = v;
    else if (k === "text") dugum.textContent = String(v);
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv !== undefined && dv !== null) dugum.dataset[dk] = String(dv);
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      dugum.addEventListener(k.slice(2).toLowerCase(), v);
    } else {
      dugum.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const cocuk of cocuklar) {
    if (cocuk === null || cocuk === undefined || cocuk === false) continue;
    dugum.append(cocuk instanceof Node ? cocuk : document.createTextNode(String(cocuk)));
  }
  return dugum;
}

function svgEl(yollar, viewBox = "0 0 24 24") {
  const ns = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(ns, "svg");
  s.setAttribute("viewBox", viewBox);
  s.setAttribute("aria-hidden", "true");
  for (const d of yollar) {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", d);
    s.append(p);
  }
  return s;
}

function guvenliGoreliUrl(url) {
  if (typeof url !== "string") return null;
  const temiz = url.trim();
  if (!temiz.startsWith("/") || temiz.startsWith("//")) return null;
  return temiz;
}

function izleyiciUrlOlustur(sahne, otomatikOynat = true) {
  let temel = guvenliGoreliUrl(sahne.izleyici_url);
  const veriUrl = guvenliGoreliUrl(sahne.veri_url);
  if (!temel && veriUrl) {
    temel = `/web3d/index.html?veri=${encodeURIComponent(veriUrl)}`;
  }
  if (!temel) return null;
  try {
    const u = new URL(temel, window.location.origin);
    if (u.origin !== window.location.origin) return null;
    if (otomatikOynat && !u.searchParams.has("oynat")) u.searchParams.set("oynat", "1");
    if (!u.searchParams.has("kamera")) u.searchParams.set("kamera", "yayin");
    return `${u.pathname}${u.search}`;
  } catch {
    return null;
  }
}

function temizBaglantiAyarla(baglantiEl, url) {
  if (url) {
    baglantiEl.setAttribute("href", url);
    baglantiEl.classList.remove("devre-disi");
    baglantiEl.removeAttribute("aria-disabled");
    baglantiEl.removeAttribute("tabindex");
  } else {
    baglantiEl.removeAttribute("href");
    baglantiEl.classList.add("devre-disi");
    baglantiEl.setAttribute("aria-disabled", "true");
    baglantiEl.setAttribute("tabindex", "-1");
  }
}

// --- Biçimlendirme ---
function sureBicim(sn) {
  if (!Number.isFinite(Number(sn))) return "—";
  return `${sayiBicim1.format(Number(sn))} s`;
}

function aralikBicim(bas, bit) {
  if (!Number.isFinite(Number(bas)) || !Number.isFinite(Number(bit))) return "—";
  return `${sayiBicim1.format(Number(bas))}–${sayiBicim1.format(Number(bit))} s`;
}

function oranDegeri(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return null;
  if (n > 1) return Math.max(0, Math.min(100, n));
  return Math.max(0, Math.min(100, n * 100));
}

function yuzdeBicim(v, ondalik = 0) {
  const o = oranDegeri(v);
  if (o === null) return "—";
  return `%${(ondalik === 1 ? sayiBicim1 : sayiBicim0).format(o)}`;
}

function boyutBicimBayt(bayt) {
  if (!Number.isFinite(bayt) || bayt < 0) return "—";
  if (bayt < 1024 * 1024) return `${sayiBicim0.format(bayt / 1024)} KB`;
  return `${sayiBicim1.format(bayt / (1024 * 1024))} MB`;
}

function boyutBicimKb(kb) {
  const n = Number(kb);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1024) return `${sayiBicim1.format(n / 1024)} MB`;
  return `${sayiBicim0.format(n)} KB`;
}

function kaynakNormal(kaynak) {
  const k = String(kaynak || "diger").toLowerCase();
  return Object.prototype.hasOwnProperty.call(KAYNAK_ETIKET, k) ? k : "diger";
}

function kaynakEtiketi(kaynak) {
  return KAYNAK_ETIKET[kaynakNormal(kaynak)];
}

function trKucuk(metin) {
  return String(metin || "").toLocaleLowerCase("tr-TR");
}

function dosyaUzanti(ad) {
  const i = ad.lastIndexOf(".");
  return i >= 0 ? ad.slice(i).toLowerCase() : "";
}

function zamanDamgasiSayi(deger) {
  if (Number.isFinite(Number(deger))) return Number(deger);
  const t = Date.parse(String(deger || ""));
  return Number.isFinite(t) ? t / 1000 : 0;
}

// --- Arayüz paneli ve sekmeler ---
function sekmeSec(hedef, odakla = false) {
  const yukleAcik = hedef === "yukle";
  ui.sekmeYukle.setAttribute("aria-selected", String(yukleAcik));
  ui.sekmeYukle.tabIndex = yukleAcik ? 0 : -1;
  ui.sekmeSahneler.setAttribute("aria-selected", String(!yukleAcik));
  ui.sekmeSahneler.tabIndex = yukleAcik ? -1 : 0;
  ui.panelYukle.hidden = !yukleAcik;
  ui.panelSahneler.hidden = yukleAcik;
  if (odakla) (yukleAcik ? ui.sekmeYukle : ui.sekmeSahneler).focus();
}

function panelDurumDegistir() {
  const kapali = ui.calismaAlani.classList.toggle("panel-kapali");
  ui.panelAnahtar.setAttribute("aria-expanded", String(!kapali));
  ui.panelAnahtar.setAttribute("aria-label", kapali ? "Kontrol panelini göster" : "Kontrol panelini gizle");
}

function tamEkranGec() {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else if (ui.sahneBolgesi.requestFullscreen) {
    ui.sahneBolgesi.requestFullscreen().catch(() => {});
  }
}

// --- Sağlık kontrolü ---
async function saglikGuncelle() {
  try {
    const yanit = await fetch("/api/saglik", { cache: "no-store" });
    if (!yanit.ok) throw new Error(`HTTP ${yanit.status}`);
    const veri = await yanit.json();
    const vramMb = Number(veri.vram_toplam_mb || 0);
    const vramYazi = vramMb >= 1024 ? `${sayiBicim0.format(Math.round(vramMb / 1024))} GB` : vramMb > 0 ? `${sayiBicim0.format(vramMb)} MB` : "";
    if (veri.gpu_var) {
      ui.gpuRozet.dataset.durum = "hazir";
      const kisaGpu = String(veri.gpu_adi || "GPU").replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/\s+Laptop\s+GPU$/i, "");
      ui.gpuMetin.textContent = vramYazi ? `${kisaGpu} · ${vramYazi}` : kisaGpu;
      ui.gpuRozet.title = veri.gpu_adi ? `${veri.gpu_adi}${vramYazi ? ` (${vramYazi} VRAM)` : ""}` : "Yerel GPU hazır";
    } else {
      ui.gpuRozet.dataset.durum = "uyari";
      ui.gpuMetin.textContent = veri.gpu_adi ? `CPU · ${veri.gpu_adi}` : "CPU modu";
      ui.gpuRozet.title = "GPU bulunamadı; işler daha yavaş çalışabilir.";
    }

    durum.saglikAktifIsId = typeof veri.aktif_is_id === "string" && veri.aktif_is_id ? veri.aktif_is_id : null;
    if (durum.saglikAktifIsId && durum.saglikAktifIsId !== durum.aktifIsId) {
      ui.aktifIsDugme.hidden = false;
    } else {
      ui.aktifIsDugme.hidden = true;
    }
  } catch {
    ui.gpuRozet.dataset.durum = "hata";
    ui.gpuMetin.textContent = "Sunucu bağlantısı yok";
    ui.gpuRozet.title = "/api/saglik yanıt vermedi.";
    ui.aktifIsDugme.hidden = true;
  }
}

// --- Kayıtlı sahneler ---
function ornekSahneSec(sahneler) {
  if (!sahneler.length) return null;
  const v7 = sahneler
    .filter((s) => /^video_v7_trt/i.test(String(s.dosya || s.ad || "")))
    .sort((a, b) => zamanDamgasiSayi(b.degisim_ts) - zamanDamgasiSayi(a.degisim_ts));
  if (v7.length) return v7[0];
  const web = sahneler.filter((s) => kaynakNormal(s.kaynak) === "web");
  if (web.length) return web[0];
  return sahneler[0];
}

function bosDurumGuncelle() {
  const ornek = ornekSahneSec(durum.sahneler);
  durum.ornekSahne = ornek;
  if (ornek) {
    ui.ornekSahneDugme.hidden = false;
    ui.ornekSahneMetin.textContent = "Örnek Sahneyi Oynat";
    const meta = [ornek.ad || ornek.dosya, sureBicim(ornek.sure_s), kaynakEtiketi(ornek.kaynak)].filter((x) => x && x !== "—");
    ui.ornekSahneAlt.textContent = meta.join(" · ");
    ui.ornekSahneAlt.hidden = false;
  } else {
    ui.ornekSahneDugme.hidden = true;
    ui.ornekSahneAlt.hidden = true;
  }
}

async function sahneleriYukle(sessiz = false) {
  if (!sessiz) {
    ui.sahneListeDurum.textContent = "Kayıtlı sahneler yükleniyor…";
    ui.sahneListeDurum.hidden = false;
  }
  try {
    const yanit = await fetch("/api/sahneler", { cache: "no-store" });
    if (!yanit.ok) throw new Error(`HTTP ${yanit.status}`);
    const veri = await yanit.json();
    const liste = Array.isArray(veri.sahneler) ? veri.sahneler : [];
    durum.sahneler = liste;
    ui.sahneSayiRozet.textContent = sayiBicim0.format(liste.length);
    bosDurumGuncelle();
    sahneleriCiz();

    const urlSahne = new URLSearchParams(window.location.search).get("sahne");
    if (urlSahne && !durum.aktifSahne) {
      const eslesen = liste.find((s) => s.dosya === urlSahne || s.ad === urlSahne);
      if (eslesen) sahneAc(eslesen);
    }
  } catch {
    ui.sahneListeDurum.textContent = "Sahne listesi alınamadı. Sunucunun çalıştığını kontrol edip yeniden deneyin.";
    ui.sahneListeDurum.hidden = false;
  }
}

function filtrelenmisSahneler() {
  const aranan = trKucuk(durum.aramaMetni.trim());
  return durum.sahneler.filter((s) => {
    const k = kaynakNormal(s.kaynak);
    if (durum.kaynakFiltre !== "tumu" && k !== durum.kaynakFiltre) return false;
    if (!aranan) return true;
    return (
      trKucuk(s.ad).includes(aranan) ||
      trKucuk(s.dosya).includes(aranan) ||
      trKucuk(kaynakEtiketi(k)).includes(aranan)
    );
  });
}

function sahneleriCiz() {
  const liste = filtrelenmisSahneler();
  ui.sahneListesi.replaceChildren();
  if (!durum.sahneler.length) {
    ui.sahneListeDurum.textContent = "Henüz kayıtlı 3D sahne bulunmuyor. Video Yükle sekmesinden ilk kesiti işleyebilirsiniz.";
    ui.sahneListeDurum.hidden = false;
    return;
  }
  if (!liste.length) {
    ui.sahneListeDurum.textContent = "Seçili filtre veya aramayla eşleşen sahne yok.";
    ui.sahneListeDurum.hidden = false;
    return;
  }
  ui.sahneListeDurum.hidden = true;

  for (const s of liste) {
    const k = kaynakNormal(s.kaynak);
    const aktif = !!(durum.aktifSahne && durum.aktifSahne.dosya === s.dosya);
    const altMetalar = [
      el("span", { text: sureBicim(s.sure_s) }),
      el("span", { text: boyutBicimKb(s.boyut_kb) }),
    ];
    if (Number.isFinite(Number(s.n_kare)) && Number(s.n_kare) > 0) {
      altMetalar.push(el("span", { text: `${sayiBicim0.format(Number(s.n_kare))} kare` }));
    }

    const kart = el(
      "button",
      {
        type: "button",
        className: "sahne-oge",
        "aria-current": aktif ? "true" : null,
        onClick: () => sahneAc(s),
      },
      [
        el("div", { className: "sahne-oge-ust" }, [
          el("span", { className: "sahne-oge-ad", text: s.ad || s.dosya, title: s.dosya }),
          el("span", { className: "kaynak-etiket", dataset: { kaynak: k }, text: kaynakEtiketi(k) }),
        ]),
        el("div", { className: "sahne-oge-alt" }, [
          el("div", { className: "sahne-oge-metalar" }, altMetalar),
          aktif ? el("span", { className: "aktif-yazi", text: "Oynatılıyor" }) : null,
        ]),
      ],
    );
    ui.sahneListesi.append(el("li", {}, [kart]));
  }
}

// --- 3D sahne açma / kapatma ---
function sahneAc(sahne) {
  const izleyiciUrl = izleyiciUrlOlustur(sahne, true);
  const indirUrl = guvenliGoreliUrl(sahne.veri_url);
  if (!izleyiciUrl) return;

  durum.aktifSahne = { ...sahne };
  const k = kaynakNormal(sahne.kaynak);
  ui.aktifSahneKaynak.dataset.kaynak = k;
  ui.aktifSahneKaynak.textContent = kaynakEtiketi(k);
  ui.aktifSahneAdi.textContent = sahne.ad || sahne.dosya;
  ui.aktifSahneAdi.title = sahne.dosya || "";
  const metaParcalar = [];
  if (Number.isFinite(Number(sahne.sure_s))) metaParcalar.push(sureBicim(sahne.sure_s));
  if (Number.isFinite(Number(sahne.n_kare)) && Number(sahne.n_kare) > 0) metaParcalar.push(`${sayiBicim0.format(Number(sahne.n_kare))} kare`);
  ui.aktifSahneMeta.textContent = metaParcalar.join(" · ");

  temizBaglantiAyarla(ui.ustYeniSekme, izleyiciUrl);
  temizBaglantiAyarla(ui.seritYeniSekme, izleyiciUrl);
  temizBaglantiAyarla(ui.jsonIndirBaglanti, indirUrl);
  if (indirUrl && sahne.dosya) {
    ui.jsonIndirBaglanti.setAttribute("download", sahne.dosya);
  }
  ui.tamEkranDugme.disabled = false;

  ui.bosDurum.hidden = true;
  ui.sahneUstSerit.hidden = false;
  ui.sahneYukleniyorMetin.textContent = "3D sahne hazırlanıyor…";
  ui.sahneYukleniyor.hidden = false;
  ui.sahneCerceve.hidden = false;

  clearTimeout(durum.iframeTimer);
  durum.iframeTimer = window.setTimeout(() => {
    ui.sahneYukleniyor.hidden = true;
  }, IFRAME_ZAMAN_ASIMI_MS);

  const mevcut = ui.sahneCerceve.getAttribute("src");
  if (mevcut === izleyiciUrl) {
    ui.sahneYukleniyor.hidden = true;
    clearTimeout(durum.iframeTimer);
  } else {
    ui.sahneCerceve.setAttribute("src", izleyiciUrl);
  }

  sahneleriCiz();
  bolumListesiniIsaretle();
}

function sahneKapat() {
  clearTimeout(durum.iframeTimer);
  durum.aktifSahne = null;
  ui.sahneCerceve.removeAttribute("src");
  ui.sahneCerceve.hidden = true;
  ui.sahneYukleniyor.hidden = true;
  ui.sahneUstSerit.hidden = true;
  ui.bosDurum.hidden = false;
  temizBaglantiAyarla(ui.ustYeniSekme, null);
  temizBaglantiAyarla(ui.seritYeniSekme, null);
  temizBaglantiAyarla(ui.jsonIndirBaglanti, null);
  ui.tamEkranDugme.disabled = true;
  sahneleriCiz();
  bolumListesiniIsaretle();
}

// --- Video seçimi ve istemci ön doğrulaması ---
function formUyariGoster(mesaj, tur = "hata", aktifIsId = null) {
  ui.formUyari.className = `mesaj-kutusu ${tur}`;
  ui.formUyariMetin.textContent = mesaj;
  ui.formUyari.hidden = false;
  if (aktifIsId) {
    ui.uyariBaglanDugme.dataset.isId = aktifIsId;
    ui.uyariBaglanDugme.hidden = false;
  } else {
    delete ui.uyariBaglanDugme.dataset.isId;
    ui.uyariBaglanDugme.hidden = true;
  }
}

function formUyariTemizle() {
  ui.formUyari.hidden = true;
  ui.formUyariMetin.textContent = "";
  ui.uyariBaglanDugme.hidden = true;
}

function isBaslatDurumGuncelle() {
  const hazir = !!durum.seciliDosya && !durum.isCalisiyor;
  ui.isBaslatDugme.disabled = !hazir;
  ui.isBaslatDugme.classList.toggle("yukleniyor", durum.isCalisiyor);
  ui.isBaslatMetin.textContent = durum.isCalisiyor ? "GPU'da İşleniyor…" : "Yerel GPU'da İşle";
}

function seciliDosyaBilgisiniYaz() {
  if (!durum.seciliDosya) {
    ui.seciliDosyaBilgi.hidden = true;
    ui.birakAlani.dataset.durum = "bos";
    return;
  }
  const parcalar = [boyutBicimBayt(durum.seciliDosya.size)];
  const uzanti = dosyaUzanti(durum.seciliDosya.name).replace(".", "").toUpperCase();
  if (uzanti) parcalar.push(uzanti);
  if (Number.isFinite(durum.seciliVideoSureS)) parcalar.push(sureBicim(durum.seciliVideoSureS));
  ui.seciliDosyaAdi.textContent = durum.seciliDosya.name;
  ui.seciliDosyaDetay.textContent = parcalar.join(" · ");
  ui.seciliDosyaBilgi.hidden = false;
  ui.birakAlani.dataset.durum = "secili";
}

function videoSuresiOku(dosya) {
  return new Promise((coz) => {
    const url = URL.createObjectURL(dosya);
    const v = document.createElement("video");
    v.preload = "metadata";
    const bitir = (sn) => {
      URL.revokeObjectURL(url);
      v.removeAttribute("src");
      coz(Number.isFinite(sn) && sn > 0 ? sn : null);
    };
    const zaman = window.setTimeout(() => bitir(null), 2500);
    v.onloadedmetadata = () => {
      window.clearTimeout(zaman);
      bitir(v.duration);
    };
    v.onerror = () => {
      window.clearTimeout(zaman);
      bitir(null);
    };
    v.src = url;
  });
}

async function dosyaSec(dosya) {
  formUyariTemizle();
  durum.seciliVideoSureS = null;
  if (!dosya) {
    seciliDosyayiTemizle();
    return;
  }
  const uzanti = dosyaUzanti(dosya.name);
  if (!IZINLI_UZANTILAR.includes(uzanti)) {
    seciliDosyayiTemizle();
    formUyariGoster(`Desteklenmeyen dosya türü (${uzanti || "bilinmiyor"}). Yalnız MP4, MOV, MKV veya WEBM yükleyebilirsiniz.`);
    return;
  }
  if (dosya.size > MAKS_BOYUT_BAYT) {
    seciliDosyayiTemizle();
    formUyariGoster(`Dosya boyutu ${boyutBicimBayt(dosya.size)}. En fazla 200 MB video yüklenebilir.`);
    return;
  }
  if (dosya.size === 0) {
    seciliDosyayiTemizle();
    formUyariGoster("Seçilen dosya boş görünüyor. Lütfen geçerli bir video dosyası seçin.");
    return;
  }

  durum.seciliDosya = dosya;
  seciliDosyaBilgisiniYaz();
  isBaslatDurumGuncelle();

  const sure = await videoSuresiOku(dosya);
  if (durum.seciliDosya !== dosya) return;
  durum.seciliVideoSureS = sure;
  seciliDosyaBilgisiniYaz();
  if (sure !== null && sure > MAKS_SURE_S) {
    formUyariGoster(
      `Video süresi ${sureBicim(sure)} (sınır ${MAKS_SURE_S} s). Kırpma ve Süzgeç Ayarları'ndan en fazla 120 s'lik bir kesit seçin.`,
      "uyari",
    );
    $("ayarlarBolumu").open = true;
  }
}

function seciliDosyayiTemizle() {
  durum.seciliDosya = null;
  durum.seciliVideoSureS = null;
  ui.videoGirdisi.value = "";
  seciliDosyaBilgisiniYaz();
  isBaslatDurumGuncelle();
}

function sayiGirdiOku(inputEl) {
  const ham = String(inputEl.value || "").trim().replace(",", ".");
  if (ham === "") return null;
  const n = Number(ham);
  return Number.isFinite(n) ? n : NaN;
}

function formuDogrulaVeHazirla() {
  if (!durum.seciliDosya) {
    formUyariGoster("Lütfen önce bir maç videosu seçin.");
    return null;
  }
  const bas = sayiGirdiOku(ui.baslangicS);
  const bit = sayiGirdiOku(ui.bitisS);
  const bosluk = sayiGirdiOku(ui.topBoslukS);
  const esik = sayiGirdiOku(ui.hucumEsik);

  if (Number.isNaN(bas) || (bas !== null && bas < 0)) {
    formUyariGoster("Başlangıç saniyesi 0 veya daha büyük bir sayı olmalıdır.");
    return null;
  }
  if (Number.isNaN(bit) || (bit !== null && bit <= 0)) {
    formUyariGoster("Bitiş saniyesi 0'dan büyük bir sayı olmalıdır.");
    return null;
  }
  if (bas !== null && bit !== null && bit <= bas) {
    formUyariGoster("Bitiş saniyesi başlangıç saniyesinden büyük olmalıdır.");
    return null;
  }
  const etkinBas = bas !== null ? bas : 0;
  const etkinBit = bit !== null ? bit : durum.seciliVideoSureS;
  if (etkinBit !== null && etkinBit - etkinBas > MAKS_SURE_S) {
    formUyariGoster(`İşlenecek aralık ${sureBicim(etkinBit - etkinBas)}. En fazla ${MAKS_SURE_S} s işlenebilir; lütfen kırpma aralığını daraltın.`);
    $("ayarlarBolumu").open = true;
    return null;
  }
  if (bosluk === null || Number.isNaN(bosluk) || bosluk <= 0 || bosluk > 10) {
    formUyariGoster("Top boşluk sınırı 0,1 ile 10,0 saniye arasında olmalıdır.");
    return null;
  }
  if (esik === null || Number.isNaN(esik) || esik < 0 || esik > 1) {
    formUyariGoster("Hücum gözlenen eşiği 0,00 ile 1,00 arasında olmalıdır.");
    return null;
  }

  const fd = new FormData();
  fd.append("dosya", durum.seciliDosya);
  if (bas !== null) fd.append("baslangic_s", String(bas));
  if (bit !== null) fd.append("bitis_s", String(bit));
  fd.append("top_bosluk_s", String(bosluk));
  fd.append("hucum_gozlenen_esik", String(esik));
  return fd;
}

// --- Aşama ve ilerleme görünümü ---
function asamaIndeksiBul(asamaAdi, yuzde) {
  const norm = trKucuk(asamaAdi);
  if (norm) {
    for (let i = 0; i < ASAMALAR.length; i++) {
      if (ASAMALAR[i].anahtarlar.some((k) => norm.includes(k))) return i;
    }
  }
  if (yuzde >= 90) return 5;
  if (yuzde >= 72) return 4;
  if (yuzde >= 60) return 3;
  if (yuzde >= 42) return 2;
  if (yuzde >= 8) return 1;
  return 0;
}

function asamalariCiz(aktifIndeks, isDurum) {
  ui.asamaListesi.replaceChildren();
  ASAMALAR.forEach((asama, i) => {
    let hal = "bekle";
    let halYazi = "";
    if (isDurum === "tamamlandi") {
      hal = "tamam";
      halYazi = "Tamam";
    } else if (isDurum === "hata") {
      if (i < aktifIndeks) {
        hal = "tamam";
        halYazi = "Tamam";
      } else if (i === aktifIndeks) {
        hal = "hata";
        halYazi = "Durdu";
      }
    } else if (i < aktifIndeks) {
      hal = "tamam";
      halYazi = "Tamam";
    } else if (i === aktifIndeks) {
      hal = "aktif";
      halYazi = "Sürüyor";
    }

    let noktaIcerik = null;
    if (hal === "tamam") noktaIcerik = svgEl(["M5 12.5l4.2 4.2L19 7"]);
    else if (hal === "hata") noktaIcerik = svgEl(["M7 7l10 10M17 7L7 17"]);

    ui.asamaListesi.append(
      el("li", { className: "asama-oge", dataset: { durum: hal } }, [
        el("span", { className: "asama-nokta", "aria-hidden": "true" }, noktaIcerik ? [noktaIcerik] : []),
        el("span", { text: asama.ad }),
        el("span", { className: "asama-hal", text: halYazi }),
      ]),
    );
  });
}

function sureSayaciniBaslat(sunucuGecenS = 0) {
  clearInterval(durum.sureTimer);
  durum.isBaslangicSunucuS = Number.isFinite(Number(sunucuGecenS)) ? Number(sunucuGecenS) : 0;
  durum.isBaslangicYerelMs = Date.now();
  const guncelle = () => {
    const gecen = durum.isBaslangicSunucuS + (Date.now() - durum.isBaslangicYerelMs) / 1000;
    ui.isGecenSure.textContent = sureBicim(gecen);
  };
  guncelle();
  durum.sureTimer = window.setInterval(guncelle, 500);
}

function sureSayaciniDurdur(sonSureS) {
  clearInterval(durum.sureTimer);
  durum.sureTimer = null;
  if (Number.isFinite(Number(sonSureS))) {
    ui.isGecenSure.textContent = sureBicim(sonSureS);
  }
}

function akisBaglantilariniKapat() {
  if (durum.eventSource) {
    durum.eventSource.close();
    durum.eventSource = null;
  }
  clearTimeout(durum.yoklamaTimer);
  durum.yoklamaTimer = null;
}

function isDurumunuUygula(veri, kaynakTur = "Canlı") {
  durum.sonIsBilgisi = veri;
  const isDurum = String(veri.durum || "bekliyor");
  const yuzde = Math.max(0, Math.min(100, Number(veri.yuzde ?? (isDurum === "tamamlandi" ? 100 : 0))));
  const aktifIdx = asamaIndeksiBul(veri.asama, yuzde);

  ui.ilerlemeBolumu.hidden = false;
  ui.isDosyaAdi.textContent = veri.dosya_adi || (durum.seciliDosya ? durum.seciliDosya.name : "Video işi");
  ui.ilerlemeCubuk.setAttribute("aria-valuenow", String(Math.round(yuzde)));
  ui.ilerlemeDolgu.style.width = `${yuzde}%`;
  ui.ilerlemeDolgu.classList.toggle("tamamlandi", isDurum === "tamamlandi");
  ui.ilerlemeDolgu.classList.toggle("hata", isDurum === "hata");
  ui.isYuzde.textContent = `%${sayiBicim0.format(yuzde)}`;
  ui.isMesaj.textContent = veri.mesaj || (isDurum === "bekliyor" ? "Sıraya alındı, GPU bekleniyor…" : "");

  asamalariCiz(aktifIdx, isDurum);

  if (isDurum === "calisiyor" || isDurum === "bekliyor") {
    durum.isCalisiyor = true;
    ui.ilerlemeBaslik.textContent = isDurum === "bekliyor" ? "Sıraya Alındı" : "İşlem Sürüyor";
    ui.baglantiTipi.className = "mini-etiket";
    ui.baglantiTipi.textContent = kaynakTur;
    ui.isHataKutusu.hidden = true;
    if (Number.isFinite(Number(veri.gecen_s))) {
      durum.isBaslangicSunucuS = Number(veri.gecen_s);
      durum.isBaslangicYerelMs = Date.now();
    }
    if (!durum.sureTimer) sureSayaciniBaslat(veri.gecen_s || 0);
  } else if (isDurum === "tamamlandi") {
    durum.isCalisiyor = false;
    akisBaglantilariniKapat();
    sureSayaciniDurdur(veri.gecen_s ?? (veri.sonuc && veri.sonuc.islem_s));
    ui.ilerlemeBaslik.textContent = "Tamamlandı";
    ui.baglantiTipi.className = "mini-etiket yesil";
    ui.baglantiTipi.textContent = "Hazır";
    ui.isHataKutusu.hidden = true;
    ui.aktifIsDugme.hidden = true;
    sonucuGoster(veri.sonuc, true);
    sahneleriYukle(true);
    saglikGuncelle();
  } else if (isDurum === "hata") {
    durum.isCalisiyor = false;
    akisBaglantilariniKapat();
    sureSayaciniDurdur(veri.gecen_s);
    ui.ilerlemeBaslik.textContent = "İşlem Durdu";
    ui.baglantiTipi.className = "mini-etiket hata";
    ui.baglantiTipi.textContent = "Hata";
    ui.isHataMetin.textContent = veri.hata || veri.mesaj || "Video işlenirken beklenmeyen bir hata oluştu.";
    ui.isHataKutusu.hidden = false;
    ui.aktifIsDugme.hidden = true;
    saglikGuncelle();
  }

  isBaslatDurumGuncelle();
}

function bolumListesiniIsaretle() {
  const ogeler = ui.bolumListesi.querySelectorAll(".bolum-oge");
  ogeler.forEach((oge) => {
    const secili = !!(durum.aktifSahne && oge.dataset.dosya === durum.aktifSahne.dosya);
    oge.dataset.secili = secili ? "true" : "false";
    const dugme = oge.querySelector("button[data-eylem='oynat']");
    if (dugme) dugme.textContent = secili ? "3D Sahnede Açık" : "3D Sahnede Oynat";
  });
}

function atlananOgeMetni(parca, indeks) {
  if (typeof parca === "string") return parca;
  if (parca && typeof parca === "object") {
    const ad = parca.ad || `Parça ${indeks + 1}`;
    const aralik = aralikBicim(parca.baslangic_s, parca.bitis_s);
    const neden = parca.neden || parca.sebep || parca.mesaj || "Süzgeç eşiğini geçemedi";
    return aralik !== "—" ? `${ad} (${aralik}): ${neden}` : `${ad}: ${neden}`;
  }
  return `Parça ${indeks + 1}: atlandı`;
}

function sonucuGoster(sonuc, ilkBolumuAc = false) {
  if (!sonuc) {
    ui.sonucBolumu.hidden = true;
    return;
  }
  const bolumler = Array.isArray(sonuc.bolumler) ? sonuc.bolumler : [];
  ui.sonucBolumu.hidden = false;
  ui.sonucBolumSayi.textContent = `${sayiBicim0.format(bolumler.length)} bölüm`;
  ui.sonucBolumSayi.className = bolumler.length > 0 ? "mini-etiket yesil" : "mini-etiket amber";

  ui.sonucOzet.replaceChildren(
    el("div", { className: "metrik-kutu" }, [
      el("dt", { text: "Kalibrasyon" }),
      el("dd", { text: yuzdeBicim(sonuc.kalib_ok_oran, 1) }),
    ]),
    el("div", { className: "metrik-kutu" }, [
      el("dt", { text: "Top kapsama" }),
      el("dd", { text: yuzdeBicim(sonuc.top_kapsama, 1) }),
    ]),
    el("div", { className: "metrik-kutu" }, [
      el("dt", { text: "İşlem süresi" }),
      el("dd", { text: sureBicim(sonuc.islem_s) }),
    ]),
  );

  ui.bolumListesi.replaceChildren();
  if (!bolumler.length) {
    ui.bolumListesi.append(
      el("p", {
        className: "liste-bilgi",
        text: "Bu videoda seçilen süzgeç eşiklerini geçen bölüm üretilemedi. Top boşluk sınırını yükseltip veya hücum gözlenen eşiğini düşürüp yeniden deneyebilirsiniz.",
      }),
    );
  } else {
    bolumler.forEach((b, i) => {
      const hucumOran = oranDegeri(b.hucum_gozlenen);
      const sahneObj = {
        dosya: b.dosya,
        ad: b.ad || b.dosya || `Bölüm ${i + 1}`,
        veri_url: b.veri_url,
        izleyici_url: b.izleyici_url,
        sure_s: b.sure_s,
        kaynak: "web",
      };
      const veriler = [el("span", { text: `Süre: ${sureBicim(b.sure_s)}` })];
      if (Number.isFinite(Number(b.pencere_sayisi))) {
        veriler.push(el("span", { text: `${sayiBicim0.format(Number(b.pencere_sayisi))} pencere` }));
      }
      if (b.hucum_takim !== undefined && b.hucum_takim !== null && String(b.hucum_takim) !== "") {
        veriler.push(el("span", { text: `Hücum: ${b.hucum_takim}` }));
      }

      const oranDolgu = hucumOran !== null ? el("div", { className: "oran-dolgu" }) : null;
      if (oranDolgu) oranDolgu.style.width = `${hucumOran.toFixed(1)}%`;

      const oge = el("div", { className: "bolum-oge", dataset: { dosya: b.dosya || "", secili: "false" } }, [
        el("div", { className: "bolum-ust-satir" }, [
          el("strong", { text: sahneObj.ad, title: b.dosya || "" }),
          el("span", { className: "bolum-aralik", text: aralikBicim(b.baslangic_s, b.bitis_s) }),
        ]),
        el("div", { className: "bolum-veriler" }, veriler),
        oranDolgu
          ? el("div", { className: "oran-satir" }, [
              el("span", { text: "Hücum gözlenen" }),
              el("div", { className: "oran-iz", "aria-hidden": "true" }, [oranDolgu]),
              el("strong", { text: `%${sayiBicim0.format(hucumOran)}` }),
            ])
          : null,
        el(
          "button",
          {
            type: "button",
            className: "dugme ikincil kucuk",
            dataset: { eylem: "oynat" },
            onClick: () => sahneAc(sahneObj),
          },
          ["3D Sahnede Oynat"],
        ),
      ]);
      ui.bolumListesi.append(oge);
    });

    if (ilkBolumuAc) {
      const b0 = bolumler[0];
      sahneAc({
        dosya: b0.dosya,
        ad: b0.ad || b0.dosya || "Bölüm 1",
        veri_url: b0.veri_url,
        izleyici_url: b0.izleyici_url,
        sure_s: b0.sure_s,
        kaynak: "web",
      });
    } else {
      bolumListesiniIsaretle();
    }
  }

  const atlanan = Array.isArray(sonuc.atlanan_parcalar) ? sonuc.atlanan_parcalar : [];
  if (atlanan.length > 0) {
    ui.atlananBolumu.hidden = false;
    ui.atlananOzet.textContent = `${sayiBicim0.format(atlanan.length)} parça atlandı — nedenlerini göster`;
    ui.atlananListesi.replaceChildren(...atlanan.map((p, i) => el("li", { text: atlananOgeMetni(p, i) })));
  } else {
    ui.atlananBolumu.hidden = true;
    ui.atlananListesi.replaceChildren();
  }
}

async function isDurumuYokla(isId) {
  if (durum.aktifIsId !== isId) return;
  try {
    const yanit = await fetch(`/api/isler/${encodeURIComponent(isId)}`, { cache: "no-store" });
    if (!yanit.ok) throw new Error(`HTTP ${yanit.status}`);
    const veri = await yanit.json();
    isDurumunuUygula(veri, "Yoklama");
    if (veri.durum === "bekliyor" || veri.durum === "calisiyor") {
      durum.yoklamaTimer = window.setTimeout(() => isDurumuYokla(isId), YOKLAMA_ARALIK_MS);
    }
  } catch {
    ui.baglantiTipi.className = "mini-etiket amber";
    ui.baglantiTipi.textContent = "Yeniden deneniyor";
    durum.yoklamaTimer = window.setTimeout(() => isDurumuYokla(isId), YOKLAMA_ARALIK_MS * 1.5);
  }
}

function isiIzle(isId) {
  akisBaglantilariniKapat();
  durum.aktifIsId = isId;
  durum.isCalisiyor = true;
  ui.aktifIsDugme.hidden = true;
  ui.sonucBolumu.hidden = true;
  ui.isHataKutusu.hidden = true;
  formUyariTemizle();
  isBaslatDurumGuncelle();
  sekmeSec("yukle");

  // İlk anlık durumu hemen çek.
  fetch(`/api/isler/${encodeURIComponent(isId)}`, { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((veri) => {
      if (veri && durum.aktifIsId === isId) isDurumunuUygula(veri, "Canlı");
    })
    .catch(() => {});

  if (typeof window.EventSource !== "function") {
    isDurumuYokla(isId);
    return;
  }

  const sse = new EventSource(`/api/isler/${encodeURIComponent(isId)}/olaylar`);
  durum.eventSource = sse;

  const isle = (olay) => {
    if (durum.aktifIsId !== isId) return;
    try {
      const veri = JSON.parse(olay.data);
      isDurumunuUygula(veri, "Canlı");
    } catch {
      // Bozuk olay gövdesini yok say; sonraki olay veya yoklama düzeltir.
    }
  };

  sse.addEventListener("ilerleme", isle);
  sse.addEventListener("tamamlandi", isle);
  sse.addEventListener("hata", isle);
  sse.onmessage = isle;

  sse.onerror = () => {
    if (durum.aktifIsId !== isId) return;
    sse.close();
    durum.eventSource = null;
    if (durum.isCalisiyor) {
      ui.baglantiTipi.className = "mini-etiket amber";
      ui.baglantiTipi.textContent = "Yoklama";
      isDurumuYokla(isId);
    }
  };
}

async function formuGonder(e) {
  if (e) e.preventDefault();
  formUyariTemizle();
  const fd = formuDogrulaVeHazirla();
  if (!fd) return;

  durum.sonGonderimVerisi = {
    dosya: durum.seciliDosya,
    baslangic: ui.baslangicS.value,
    bitis: ui.bitisS.value,
    topBosluk: ui.topBoslukS.value,
    hucumEsik: ui.hucumEsik.value,
  };

  durum.isCalisiyor = true;
  isBaslatDurumGuncelle();
  ui.ilerlemeBolumu.hidden = false;
  ui.sonucBolumu.hidden = true;
  ui.isHataKutusu.hidden = true;
  ui.ilerlemeBaslik.textContent = "Video Yükleniyor";
  ui.baglantiTipi.className = "mini-etiket";
  ui.baglantiTipi.textContent = "Gönderiliyor";
  ui.isDosyaAdi.textContent = durum.seciliDosya.name;
  ui.isYuzde.textContent = "%0";
  ui.ilerlemeDolgu.style.width = "0%";
  ui.ilerlemeDolgu.classList.remove("tamamlandi", "hata");
  ui.isMesaj.textContent = "Video yerel sunucuya aktarılıyor…";
  asamalariCiz(0, "calisiyor");
  sureSayaciniBaslat(0);

  try {
    const yanit = await fetch("/api/videolar", { method: "POST", body: fd });
    let govde = {};
    try {
      govde = await yanit.json();
    } catch {
      govde = {};
    }

    if (yanit.status === 202 && govde.is_id) {
      isiIzle(govde.is_id);
      return;
    }

    durum.isCalisiyor = false;
    sureSayaciniDurdur(null);
    isBaslatDurumGuncelle();
    ui.ilerlemeBolumu.hidden = true;

    const detay = typeof govde.detail === "string" ? govde.detail : `İstek reddedildi (HTTP ${yanit.status}).`;
    if (yanit.status === 409) {
      const hedefIs = typeof govde.aktif_is_id === "string" ? govde.aktif_is_id : durum.saglikAktifIsId;
      formUyariGoster(detay || "Şu anda başka bir video işleniyor.", "uyari", hedefIs);
      saglikGuncelle();
    } else if (yanit.status === 413) {
      formUyariGoster(detay || "Video boyutu izin verilen sınırı aşıyor (en fazla 200 MB).");
    } else {
      formUyariGoster(detay);
    }
  } catch {
    durum.isCalisiyor = false;
    sureSayaciniDurdur(null);
    isBaslatDurumGuncelle();
    ui.ilerlemeBolumu.hidden = true;
    formUyariGoster("Sunucuya ulaşılamadı. Yerel FastAPI servisinin çalıştığını kontrol edin.");
  }
}

// --- Olay bağlama ---
function olaylariBagla() {
  ui.panelAnahtar.addEventListener("click", panelDurumDegistir);
  ui.tamEkranDugme.addEventListener("click", tamEkranGec);
  ui.aktifIsDugme.addEventListener("click", () => {
    if (durum.saglikAktifIsId) isiIzle(durum.saglikAktifIsId);
  });
  ui.uyariBaglanDugme.addEventListener("click", () => {
    const id = ui.uyariBaglanDugme.dataset.isId;
    if (id) isiIzle(id);
  });

  // Sekmeler + klavye ok navigasyonu
  ui.sekmeYukle.addEventListener("click", () => sekmeSec("yukle"));
  ui.sekmeSahneler.addEventListener("click", () => sekmeSec("sahneler"));
  [ui.sekmeYukle, ui.sekmeSahneler].forEach((s) => {
    s.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        sekmeSec(s === ui.sekmeYukle ? "sahneler" : "yukle", true);
      }
    });
  });

  // Dosya seçimi & sürükle-bırak
  ui.videoGirdisi.addEventListener("change", () => {
    const dosya = ui.videoGirdisi.files && ui.videoGirdisi.files[0];
    dosyaSec(dosya || null);
  });
  ui.dosyaTemizle.addEventListener("click", () => {
    seciliDosyayiTemizle();
    formUyariTemizle();
  });

  ["dragenter", "dragover"].forEach((olay) => {
    ui.birakAlani.addEventListener(olay, (e) => {
      e.preventDefault();
      ui.birakAlani.dataset.durum = "surukle";
    });
  });
  ["dragleave", "dragend"].forEach((olay) => {
    ui.birakAlani.addEventListener(olay, () => {
      ui.birakAlani.dataset.durum = durum.seciliDosya ? "secili" : "bos";
    });
  });
  ui.birakAlani.addEventListener("drop", (e) => {
    e.preventDefault();
    ui.birakAlani.dataset.durum = durum.seciliDosya ? "secili" : "bos";
    const dosya = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (dosya) dosyaSec(dosya);
  });

  ui.ayarSifirla.addEventListener("click", () => {
    ui.baslangicS.value = "";
    ui.bitisS.value = "";
    ui.topBoslukS.value = "1.0";
    ui.hucumEsik.value = "0.50";
    formUyariTemizle();
  });

  ui.yuklemeFormu.addEventListener("submit", formuGonder);
  ui.tekrarDeneDugme.addEventListener("click", () => {
    if (durum.seciliDosya) {
      formuGonder(null);
    } else if (durum.sonGonderimVerisi && durum.sonGonderimVerisi.dosya) {
      durum.seciliDosya = durum.sonGonderimVerisi.dosya;
      seciliDosyaBilgisiniYaz();
      formuGonder(null);
    } else {
      ui.isHataKutusu.hidden = true;
      ui.ilerlemeBolumu.hidden = true;
    }
  });

  // Kayıtlı sahne filtreleri
  ui.kaynakFiltreleri.addEventListener("click", (e) => {
    const dugme = e.target.closest("button[data-kaynak]");
    if (!dugme) return;
    durum.kaynakFiltre = dugme.dataset.kaynak || "tumu";
    ui.kaynakFiltreleri.querySelectorAll("button[data-kaynak]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b === dugme));
    });
    sahneleriCiz();
  });

  ui.sahneArama.addEventListener("input", () => {
    durum.aramaMetni = ui.sahneArama.value;
    sahneleriCiz();
  });

  ui.sahnelerYenile.addEventListener("click", () => sahneleriYukle(false));

  // Boş durum & sahne üst şerit aksiyonları
  ui.ornekSahneDugme.addEventListener("click", () => {
    if (durum.ornekSahne) sahneAc(durum.ornekSahne);
  });
  ui.bosYukleDugme.addEventListener("click", () => {
    if (ui.calismaAlani.classList.contains("panel-kapali")) panelDurumDegistir();
    sekmeSec("yukle");
    ui.videoGirdisi.focus();
  });
  ui.sahneKapatDugme.addEventListener("click", sahneKapat);
  ui.sahneCerceve.addEventListener("load", () => {
    clearTimeout(durum.iframeTimer);
    ui.sahneYukleniyor.hidden = true;
  });
}

// --- Başlatma ---
olaylariBagla();
asamalariCiz(0, "bekliyor");
isBaslatDurumGuncelle();
saglikGuncelle();
sahneleriYukle(false);
window.setInterval(saglikGuncelle, SAGLIK_ARALIK_MS);
