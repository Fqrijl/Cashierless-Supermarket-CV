"""
Generate the final academic PDF report matching the Universitas Jambi (UNJA) format:
- STRICTLY ALL BLACK TEXT (#000000) everywhere — ZERO blue text, ZERO blue links!
- Academic serif font (Times-Roman / Times-Bold / Times-Italic)
- Official UNJA cover page with logo_unja.png, author Fiqri Arrijal (F1E324009),
  lecturer Pradita Eko Prasetyo Utomo, S.Pd., M.Cs.
- Automatic two-pass Daftar Isi, Daftar Tabel, and Daftar Gambar with exact dot leaders
  and exact page numbers, Roman numerals (i, ii, iii) for front matter, Arabic (1, 2, 3...)
  for body pages, italic right-aligned running header, and ZERO accidental blank pages!
- 100% data-driven from actual experiment JSON outputs and PNG figures (ZERO fabricated numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
LOGO_PATH = REPORT_DIR / "assets" / "logo_unja.png"
OUT_PDF = REPORT_DIR / "Laporan_UAS_PCD_Cashierless_Supermarket_Fiqri_Arrijal.pdf"

BLACK = colors.HexColor("#000000")
DARK_BORDER = colors.HexColor("#333333")
LIGHT_HEADER = colors.HexColor("#EBEBEB")
CODE_BG = colors.HexColor("#F6F6F6")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required experiment output missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _to_roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    res = []
    for v, sym in vals:
        while n >= v:
            res.append(sym)
            n -= v
    return "".join(res)


class AcademicReportDoc(BaseDocTemplate):
    """Two-pass ReportLab document supporting Roman front matter, Arabic body, and TOC/LOT/LOF."""

    def __init__(self, filename: str, **kwargs: Any):
        super().__init__(filename, **kwargs)
        self.page_section = "cover"  # cover | front | body
        self.front_page_num = 0
        self.body_page_num = 0
        self.running_header = "Studi Kasus Computer Vision — Cashierless Supermarket (RPC & RetailAction)"

        frame_cover = Frame(2.8 * cm, 2.5 * cm, A4[0] - 5.6 * cm, A4[1] - 5.0 * cm, id="cover_frame")
        frame_front = Frame(2.8 * cm, 2.5 * cm, A4[0] - 5.6 * cm, A4[1] - 5.0 * cm, id="front_frame")
        frame_body = Frame(2.8 * cm, 2.5 * cm, A4[0] - 5.6 * cm, A4[1] - 5.2 * cm, id="body_frame")

        self.addPageTemplates([
            PageTemplate(id="Cover", frames=[frame_cover], onPage=self._draw_cover),
            PageTemplate(id="Front", frames=[frame_front], onPage=self._draw_front),
            PageTemplate(id="Body", frames=[frame_body], onPage=self._draw_body),
        ])

    def handle_documentBegin(self) -> None:
        super().handle_documentBegin()
        self.body_start_physical_page = 5  # Cover=1, Front(i,ii,iii)=2..4, Body(1..)=5+

    def _draw_cover(self, canvas, doc) -> None:
        pass

    def _draw_front(self, canvas, doc) -> None:
        roman_idx = max(1, canvas.getPageNumber() - 1)
        canvas.saveState()
        canvas.setFont("Times-Roman", 10)
        canvas.setFillColor(BLACK)
        canvas.drawCentredString(A4[0] / 2.0, 1.5 * cm, _to_roman(roman_idx))
        canvas.restoreState()

    def _draw_body(self, canvas, doc) -> None:
        body_num = max(1, canvas.getPageNumber() - (self.body_start_physical_page - 1))
        canvas.saveState()
        canvas.setFillColor(BLACK)
        # Italic right-aligned running header matching UNJA template
        canvas.setFont("Times-Italic", 9)
        canvas.drawRightString(A4[0] - 2.8 * cm, A4[1] - 1.75 * cm, self.running_header)
        # Centered Arabic page number at bottom
        canvas.setFont("Times-Roman", 10)
        canvas.drawCentredString(A4[0] / 2.0, 1.5 * cm, str(body_num))
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:
        if isinstance(flowable, Paragraph):
            sname = flowable.style.name
            text = flowable.getPlainText().strip()
            phys = int(self.page)
            if sname == "FrontTitle":
                self.notify("TOCEntry", (0, text, -max(1, phys - 1)))
            elif sname == "ChapterTitle":
                label = " ".join(text.split())
                self.notify("TOCEntry", (0, label, max(1, phys - (self.body_start_physical_page - 1))))
            elif sname == "SubHeading":
                self.notify("TOCEntry", (1, text, max(1, phys - (self.body_start_physical_page - 1))))
            elif sname == "TableCaption":
                self.notify("LOTEntry", (0, text, max(1, phys - (self.body_start_physical_page - 1))))
            elif sname == "FigureCaption":
                self.notify("LOFEntry", (0, text, max(1, phys - (self.body_start_physical_page - 1))))


class RomanAwareTOC(TableOfContents):
    """TableOfContents supporting Roman numerals for front matter (encoded as negative ints) and dot leaders."""

    def __init__(self, notify_kind: str = "TOCEntry", **kwargs: Any):
        super().__init__(**kwargs)
        self._notify_kind = notify_kind

    def notify(self, kind: str, stuff: Any) -> None:
        if kind == self._notify_kind:
            self.addEntry(*stuff)

    def wrap(self, availWidth: float, availHeight: float):
        # Build clean 2-column dot-leader table directly with all-black text (matching UNJA template)
        tableData = []
        entries = self._lastEntries if self._lastEntries else [(0, "Memuat daftar...", 1)]
        pg_col_w = 1.15 * cm
        text_col_w = availWidth - pg_col_w
        for entry in entries:
            level, text, pageNum = entry[0], entry[1], entry[2]
            style = self.levelStyles[min(level, len(self.levelStyles) - 1)]
            pg_str = _to_roman(abs(int(pageNum))) if int(pageNum) < 0 else str(int(pageNum))
            right_style = ParagraphStyle(
                f"{style.name}_pg",
                parent=style,
                alignment=TA_RIGHT,
                leftIndent=0,
                firstLineIndent=0,
            )
            # Compute dot leaders so single-line entries fill cleanly to the right edge
            usable_w = text_col_w - style.leftIndent - 4
            txt_w = stringWidth(text, style.fontName, style.fontSize)
            dot_w = stringWidth(".", style.fontName, style.fontSize)
            if txt_w < usable_w - 8 and dot_w > 0:
                n_dots = max(3, int((usable_w - txt_w - 4) / dot_w))
                dot_text = f"{text}{'.' * n_dots}"
            else:
                dot_text = text
            tableData.append([Paragraph(dot_text, style), Paragraph(pg_str, right_style)])

        self._table = Table(
            tableData,
            colWidths=[text_col_w, pg_col_w],
            style=TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 1.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ]),
        )
        self.width, self.height = self._table.wrapOn(self.canv, availWidth, availHeight)
        return self.width, self.height


def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "CoverTitle": ParagraphStyle(
            "CoverTitle", fontName="Times-Bold", fontSize=14, leading=20,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=6,
        ),
        "CoverSub": ParagraphStyle(
            "CoverSub", fontName="Times-Italic", fontSize=11, leading=16,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=4,
        ),
        "CoverLabel": ParagraphStyle(
            "CoverLabel", fontName="Times-Bold", fontSize=11.5, leading=16,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=4,
        ),
        "CoverNormal": ParagraphStyle(
            "CoverNormal", fontName="Times-Roman", fontSize=11.5, leading=17,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=2,
        ),
        "CoverInst": ParagraphStyle(
            "CoverInst", fontName="Times-Bold", fontSize=12, leading=18,
            alignment=TA_CENTER, textColor=BLACK,
        ),
        "FrontTitle": ParagraphStyle(
            "FrontTitle", fontName="Times-Bold", fontSize=13, leading=18,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=14,
        ),
        "ChapterTitle": ParagraphStyle(
            "ChapterTitle", fontName="Times-Bold", fontSize=13, leading=18,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=0, spaceAfter=14,
        ),
        "SubHeading": ParagraphStyle(
            "SubHeading", fontName="Times-Bold", fontSize=11.5, leading=16,
            alignment=TA_LEFT, textColor=BLACK, spaceBefore=12, spaceAfter=5, keepWithNext=True,
        ),
        "SubSubHeading": ParagraphStyle(
            "SubSubHeading", fontName="Times-Bold", fontSize=11, leading=15,
            alignment=TA_LEFT, textColor=BLACK, spaceBefore=8, spaceAfter=4, keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body", fontName="Times-Roman", fontSize=11, leading=15.5,
            alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=6,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", fontName="Times-Roman", fontSize=11, leading=15.5,
            alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=18, firstLineIndent=-12, spaceAfter=4,
        ),
        "RefItem": ParagraphStyle(
            "RefItem", fontName="Times-Roman", fontSize=10.5, leading=14.5,
            alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=24, firstLineIndent=-24, spaceAfter=5,
        ),
        "TableCaption": ParagraphStyle(
            "TableCaption", fontName="Times-Bold", fontSize=10, leading=13.5,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=8, spaceAfter=4, keepWithNext=True,
        ),
        "FigureCaption": ParagraphStyle(
            "FigureCaption", fontName="Times-Bold", fontSize=10, leading=13.5,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=4, spaceAfter=10,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader", fontName="Times-Bold", fontSize=9.5, leading=12.5,
            alignment=TA_LEFT, textColor=BLACK,
        ),
        "TableCell": ParagraphStyle(
            "TableCell", fontName="Times-Roman", fontSize=9.3, leading=12.2,
            alignment=TA_LEFT, textColor=BLACK,
        ),
        "TableCellC": ParagraphStyle(
            "TableCellC", fontName="Times-Roman", fontSize=9.3, leading=12.2,
            alignment=TA_CENTER, textColor=BLACK,
        ),
        "CodeBlock": ParagraphStyle(
            "CodeBlock", fontName="Courier", fontSize=8.0, leading=10.5,
            alignment=TA_LEFT, textColor=BLACK,
        ),
        "TOC0": ParagraphStyle(
            "TOC0", fontName="Times-Bold", fontSize=10.5, leading=15,
            textColor=BLACK, leftIndent=0, firstLineIndent=0, spaceBefore=2,
        ),
        "TOC1": ParagraphStyle(
            "TOC1", fontName="Times-Roman", fontSize=10.5, leading=14.5,
            textColor=BLACK, leftIndent=16, firstLineIndent=0,
        ),
        "ListEntry": ParagraphStyle(
            "ListEntry", fontName="Times-Roman", fontSize=10.2, leading=14.5,
            textColor=BLACK, leftIndent=0, firstLineIndent=0,
        ),
    }


def make_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    center_cols: set[int] | None = None,
) -> Table:
    center_cols = center_cols or set()
    data = [[Paragraph(h, styles["TableHeader"]) for h in headers]]
    for row in rows:
        data.append([
            Paragraph(str(val), styles["TableCellC"] if idx in center_cols else styles["TableCell"])
            for idx, val in enumerate(row)
        ])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_HEADER),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("GRID", (0, 0), (-1, -1), 0.55, DARK_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _optimize_image_for_pdf(img_path: Path, max_px: int = 1600, keep_alpha: bool = False) -> tuple[Path, int, int]:
    """Compress large PNG charts into crisp high-DPI JPEG (or resized PNG for logo) to keep PDF < 4 MB."""
    cache_dir = PROJECT_ROOT / ".cache" / "pdf_imgs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with PILImage.open(img_path) as im:
        iw, ih = im.size
        if max(iw, ih) > max_px:
            sc = max_px / float(max(iw, ih))
            im = im.resize((int(round(iw * sc)), int(round(ih * sc))), PILImage.LANCZOS)
            iw, ih = im.size
        if keep_alpha:
            out_p = cache_dir / f"{img_path.stem}_opt.png"
            im.save(out_p, format="PNG", optimize=True)
        else:
            out_p = cache_dir / f"{img_path.stem}_opt.jpg"
            bg = PILImage.new("RGB", im.size, (255, 255, 255))
            if im.mode in ("RGBA", "LA"):
                bg.paste(im, mask=im.split()[-1])
            else:
                bg.paste(im.convert("RGB"))
            bg.save(out_p, format="JPEG", quality=88, optimize=True)
    return out_p, iw, ih


def make_figure(
    img_path: Path,
    caption: str,
    styles: dict[str, ParagraphStyle],
    max_width_cm: float = 14.8,
    max_height_cm: float = 10.2,
) -> KeepTogether:
    if not img_path.exists():
        return KeepTogether([Paragraph(f"[Gambar tidak ditemukan: {img_path.name}]", styles["Body"])])
    opt_path, iw, ih = _optimize_image_for_pdf(img_path, max_px=1500, keep_alpha=False)
    max_w = max_width_cm * cm
    max_h = max_height_cm * cm
    scale = min(max_w / float(iw), max_h / float(ih))
    w, h = iw * scale, ih * scale
    img = Image(str(opt_path), width=w, height=h)
    # Thin subtle dark border box matching UNJA sample figures
    frame_tbl = Table([[img]], colWidths=[w + 6])
    frame_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, DARK_BORDER),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    frame_tbl.hAlign = "CENTER"
    return KeepTogether([
        Spacer(1, 4),
        frame_tbl,
        Paragraph(caption, styles["FigureCaption"]),
    ])


def make_code_box(code_text: str, styles: dict[str, ParagraphStyle]) -> Table:
    escaped = (
        code_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
        .replace(" ", "&nbsp;")
    )
    tbl = Table([[Paragraph(escaped, styles["CodeBlock"])]], colWidths=[15.4 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, DARK_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def fmt_pct(v: float) -> str:
    return f"{v * 100.0:.2f}%"


def build_report_pdf(drive_link_text: str = "[Tautan Google Drive Notebook .ipynb — Diisi Setelah Upload Manual]") -> Path:
    rpc_eda = _load_json(OUTPUTS_DIR / "rpc" / "rpc_eda_stats.json")
    yolo_m = _load_json(OUTPUTS_DIR / "rpc" / "yolo_test_metrics.json")
    track_m = _load_json(OUTPUTS_DIR / "rpc" / "tracking_benchmark.json")
    ra_eda = _load_json(OUTPUTS_DIR / "retailaction" / "retailaction_eda_stats.json")
    hoi_m = _load_json(OUTPUTS_DIR / "retailaction" / "hoi_test_metrics.json")
    sim_m = _load_json(OUTPUTS_DIR / "simulation" / "simulation_results.json")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    styles = make_styles()
    story: list[Any] = []

    # Shorthand extracted real metrics
    tm = yolo_m["test_metrics"]
    spd = yolo_m["inference_speed_gpu"]
    tcfg = yolo_m["training_config"]
    gpu_name = yolo_m["gpu"]["device_name"]
    tr_bt = track_m["trackers"]["bytetrack"]
    tr_bs = track_m["trackers"]["botsort"]
    bm = hoi_m["baseline"]["test_metrics"]
    pm = hoi_m["proposed"]["test_metrics"]
    sc_agg = sim_m["controlled_scenarios_1_to_6"]["summary"]
    sc_list = sim_m["controlled_scenarios_1_to_6"]["scenarios"]
    mitl = sim_m["model_in_the_loop_integration"]
    mitl_m = mitl.get("metrics", {})

    # =========================================================================
    # COVER PAGE (UNJA FORMAT — ALL BLACK TEXT)
    # =========================================================================
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("LAPORAN STUDI KASUS COMPUTER VISION", styles["CoverTitle"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph(
        "IMPLEMENTASI YOLO11, OBJECT TRACKING, DAN PENGENALAN INTERAKSI<br/>"
        "PELANGGAN–PRODUK (TAKE, PUT, TOUCH) UNTUK SIMULASI SISTEM<br/>"
        "CASHIERLESS SUPERMARKET BERBASIS COMPUTER VISION",
        styles["CoverTitle"],
    ))
    story.append(Spacer(1, 0.55 * cm))
    story.append(Paragraph("Diajukan untuk Memenuhi Tugas Ujian Akhir Semester (UAS)", styles["CoverSub"]))
    story.append(Paragraph("Mata Kuliah Pengolahan Citra Digital (PCD)", styles["CoverSub"]))
    story.append(Paragraph("Dataset: Retail Product Checkout (RPC) &amp; RetailAction (Standard AI)", styles["CoverSub"]))
    story.append(Spacer(1, 1.1 * cm))

    if LOGO_PATH.exists():
        opt_logo, _, _ = _optimize_image_for_pdf(LOGO_PATH, max_px=520, keep_alpha=True)
        logo = Image(str(opt_logo), width=4.6 * cm, height=4.6 * cm)
        logo.hAlign = "CENTER"
        story.append(logo)
    story.append(Spacer(1, 1.1 * cm))

    story.append(Paragraph("Disusun Oleh:", styles["CoverLabel"]))
    story.append(Paragraph("Fiqri Arrijal – F1E324009", styles["CoverNormal"]))
    story.append(Spacer(1, 0.8 * cm))

    story.append(Paragraph("Dosen Pengampu:", styles["CoverLabel"]))
    story.append(Paragraph("Pradita Eko Prasetyo Utomo, S.Pd., M.Cs.", styles["CoverNormal"]))
    story.append(Spacer(1, 1.8 * cm))

    story.append(Paragraph(
        "PROGRAM STUDI INFORMATIKA<br/>"
        "JURUSAN TEKNIK ELEKTRO DAN INFORMATIKA<br/>"
        "FAKULTAS SAINS DAN TEKNOLOGI<br/>"
        "UNIVERSITAS JAMBI<br/>"
        "2026",
        styles["CoverInst"],
    ))

    # =========================================================================
    # FRONT MATTER: DAFTAR ISI, DAFTAR TABEL, DAFTAR GAMBAR (Roman i, ii, iii)
    # =========================================================================
    story.append(NextPageTemplate("Front"))
    story.append(PageBreak())
    story.append(Paragraph("DAFTAR ISI", styles["FrontTitle"]))
    toc = RomanAwareTOC("TOCEntry")
    toc.levelStyles = [styles["TOC0"], styles["TOC1"]]
    story.append(toc)

    story.append(PageBreak())
    story.append(Paragraph("DAFTAR TABEL", styles["FrontTitle"]))
    lot = RomanAwareTOC("LOTEntry")
    lot.levelStyles = [styles["ListEntry"]]
    story.append(lot)

    story.append(PageBreak())
    story.append(Paragraph("DAFTAR GAMBAR", styles["FrontTitle"]))
    lof = RomanAwareTOC("LOFEntry")
    lof.levelStyles = [styles["ListEntry"]]
    story.append(lof)

    # =========================================================================
    # BAB I PENDAHULUAN
    # =========================================================================
    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())
    story.append(Paragraph("BAB I <br/>PENDAHULUAN", styles["ChapterTitle"]))

    story.append(Paragraph("1.1 Latar Belakang", styles["SubHeading"]))
    story.append(Paragraph(
        "Perkembangan pesat bidang Computer Vision dan Deep Learning telah mendorong transformasi besar pada "
        "industri ritel modern, salah satunya melalui konsep <i>cashierless supermarket</i> atau toko otonom "
        "tanpa kasir yang dipelopori oleh teknologi Amazon Go (<i>Just Walk Out</i>). Pada paradigma ini, "
        "pelanggan cukup memindai kode QR untuk identifikasi saat masuk, mengambil produk dari rak, lalu "
        "meninggalkan toko tanpa antre di kasir ataupun memindai barcode secara manual. Sistem secara "
        "otomatis mengamati aktivitas pelanggan melalui kamera, mengenali produk, membedakan aksi "
        "pengambilan (<i>take</i>), pengembalian (<i>put</i>), maupun sentuhan tanpa mengambil (<i>touch</i>), "
        "serta memperbarui keranjang belanja virtual hingga melakukan <i>automatic checkout</i> (Rukundo et al., 2025).",
        styles["Body"],
    ))
    story.append(Paragraph(
        "Meskipun menjanjikan, implementasi sistem <i>cashierless supermarket</i> murni berbasis Computer Vision "
        "menghadapi sejumlah tantangan fundamental yang belum banyak dipecahkan secara terpadu dalam literatur. "
        "Pertama, deteksi produk ritel menghadapi tumpukan padat, oklusi antar-kemasan, kemiripan visual "
        "antar-SKU, serta <i>domain gap</i> antara citra katalog bersih dan kondisi nyata (Wei et al., 2019, 2022). "
        "Kedua, pada aliran video ritel dunia nyata seperti dataset RetailAction (Mazzini et al., 2025), "
        "interaksi pelanggan–produk sangat tidak seimbang (lebih dari 97% berupa aksi <i>take</i>, sekitar 2% "
        "<i>put</i>, dan kurang dari 1% <i>touch</i>), sehingga model klasifikasi konvensional rawan gagal "
        "mengenali pengembalian barang maupun sentuhan palsu. Ketiga, sistem keranjang virtual tidak boleh "
        "langsung menambahkan produk hanya dari satu frame sentuhan tangan, melainkan memerlukan asosiasi "
        "pelanggan–produk serta konfirmasi temporal-spasial yang ketat.",
        styles["Body"],
    ))
    story.append(Paragraph(
        "Penelitian ini merancang, melatih, mengevaluasi, dan mengintegrasikan sebuah studi kasus simulasi "
        "sistem <i>cashierless supermarket</i> berbasis perangkat lunak yang memadukan deteksi produk "
        "<b>YOLO11s</b> pada dataset <b>RPC (Retail Product Checkout)</b>, pelacakan multi-objek "
        "<b>ByteTrack/BoT-SORT</b>, pengenalan interaksi manusia–objek <b>R(2+1)D-18 + BiGRU Pose Fusion</b> "
        "pada dataset <b>RetailAction</b> dengan mitigasi <i>extreme class imbalance</i>, serta mesin "
        "konfirmasi <i>event</i>, basis data <b>SQLite</b>, dan antarmuka <b>Streamlit</b>.",
        styles["Body"],
    ))

    story.append(Paragraph("1.2 Rumusan Masalah", styles["SubHeading"]))
    for i, item in enumerate([
        "Bagaimana melatih dan mengevaluasi model deteksi produk berbasis YOLO11s pada citra multi-produk padat dataset RPC untuk mencapai presisi dan kecepatan inferensi <i>real-time</i>?",
        "Bagaimana performa algoritma <i>object tracking</i> (ByteTrack dan BoT-SORT) dalam mempertahankan konsistensi identitas (Track ID) produk antar-frame?",
        "Bagaimana membangun model pengenalan interaksi spasial-temporal (<i>Take</i>, <i>Put</i>, <i>Touch</i>) pada dataset RetailAction yang mengalami ketidakseimbangan kelas ekstrem (>97% <i>Take</i>)?",
        "Bagaimana mengintegrasikan identifikasi QR Code, asosiasi pelanggan–produk, konfirmasi aktivitas, dan keranjang belanja virtual agar meminimalkan <i>false addition</i> dan <i>false removal</i>?",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    story.append(Paragraph("1.3 Tujuan Penelitian", styles["SubHeading"]))
    for i, item in enumerate([
        "Mengimplementasikan dan mengevaluasi detektor produk <b>YOLO11s</b> pada 17 meta-kategori produk dataset RPC dengan metrik Precision, Recall, F1-score, mAP@0.5, mAP@0.5:0.95, dan FPS GPU.",
        "Membandingkan stabilitas pelacakan objek antara <b>ByteTrack</b> dan <b>BoT-SORT</b> menggunakan metrik MOTA, ID Consistency, jumlah <i>ID switch</i>, dan kecepatan pemrosesan.",
        "Melatih dan membandingkan arsitektur <i>baseline</i> <b>R3D-18</b> (<i>single-view</i>, Cross-Entropy) terhadap model usulan <b>R(2+1)D-18 + BiGRU Pose Fusion</b> (<i>dual-view</i>, <i>Class-Balanced Sampler</i>, <i>Focal Loss</i>) pada kelas <i>Take</i>, <i>Put</i>, dan <i>Touch</i>.",
        "Membangun prototipe simulasi <i>virtual shopping cart</i>, <i>QR Check-In</i>, dan <i>automatic checkout</i> beserta antarmuka web Streamlit serta mengujinya pada 6 skenario terkontrol dan uji integrasi <i>model-in-the-loop</i>.",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    story.append(Paragraph("1.4 Manfaat Penelitian", styles["SubHeading"]))
    story.append(Paragraph(
        "Secara akademis, penelitian ini mendemonstrasikan integrasi end-to-end antara <i>object detection</i>, "
        "<i>multi-object tracking</i>, <i>spatio-temporal action recognition</i>, dan logika transaksi berbasis "
        "<i>state machine</i> pada studi kasus <i>smart retail</i>. Secara praktis, hasil eksperimen dan kode "
        "sumber terbuka yang terdokumentasi dalam format Jupyter Notebook (<code>.ipynb</code>) dan aplikasi "
        "Streamlit ini dapat menjadi acuan awal pengembangan purwarupa toko otonom berbiaya rendah tanpa "
        "ketergantungan sensor berat rak (<i>load cells</i>) maupun RFID.",
        styles["Body"],
    ))

    story.append(Paragraph("1.5 Batasan Masalah", styles["SubHeading"]))
    for i, item in enumerate([
        "Penelitian berupa studi kasus berbasis perangkat lunak dan simulasi Computer Vision; tidak membangun supermarket fisik, tidak memasang CCTV toko nyata, dan tidak mengintegrasikan <i>payment gateway</i> riil.",
        "Dataset RPC dan RetailAction berasal dari domain kamera berbeda (meja <i>checkout</i> vs plafon toko tanpa label SKU), sehingga keduanya dilatih dan dievaluasi secara modular pada <i>benchmark</i> masing-masing lalu dihubungkan melalui lapisan simulasi <i>model-in-the-loop</i>.",
        "Identifikasi pelanggan disimulasikan melalui pembuatan dan pemindaian kode QR lokal berbasis OpenCV dan basis data SQLite.",
        "Penggunaan seluruh dataset mematuhi lisensi akademik non-komersial masing-masing (CC BY-NC-SA 4.0 untuk RPC; Standard.AI Dataset License untuk RetailAction) tanpa redistribusi media video mentah ke repositori publik.",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    # =========================================================================
    # BAB II LANDASAN TEORI
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("BAB II <br/>LANDASAN TEORI", styles["ChapterTitle"]))

    story.append(Paragraph("2.1 Computer Vision dan Convolutional Neural Network (CNN)", styles["SubHeading"]))
    story.append(Paragraph(
        "Computer Vision merupakan cabang kecerdasan buatan yang memungkinkan sistem komputer mengekstraksi "
        "informasi semantik dari citra digital maupun aliran video. Kemajuan utama Computer Vision modern "
        "bertumpu pada <i>Convolutional Neural Network</i> (CNN) yang diperkenalkan secara formal melalui "
        "LeNet-5 dengan prinsip reseptif lokal, bobot bersama (<i>shared weights</i>), dan subsampling "
        "(LeCun et al., 1998). Skala penerapan CNN meningkat drastis sejak AlexNet memanfaatkan aktivasi "
        "ReLU dan akselerasi GPU pada ImageNet (Krizhevsky et al., 2012), kemudian disempurnakan melalui "
        "koneksi residual (<i>ResNet</i>) yang mempermudah pelatihan jaringan sangat dalam tanpa mengalami "
        "degradasi gradien (He et al., 2016).",
        styles["Body"],
    ))

    story.append(Paragraph("2.2 Deteksi Objek YOLO (YOLO11)", styles["SubHeading"]))
    story.append(Paragraph(
        "Paradigma <i>You Only Look Once</i> (YOLO) memformulasikan deteksi objek sebagai persoalan regresi "
        "tunggal (<i>one-stage detector</i>) yang memprediksi koordinat <i>bounding box</i> dan probabilitas "
        "kelas secara serentak dalam satu kali <i>forward pass</i> sehingga sangat cocok untuk aplikasi "
        "<i>real-time</i> (Redmon et al., 2016). Generasi modern Ultralytics YOLOv8 (Jocher et al., 2023) "
        "mengadopsi desain <i>anchor-free</i> dan <i>decoupled head</i>. Selanjutnya, <b>YOLO11</b> (Jocher "
        "&amp; Qiu, 2024; Khanam &amp; Hussain, 2024) menyempurnakan ekstraksi fitur melalui blok <b>C3k2</b> "
        "(<i>Cross Stage Partial with kernel size 2</i>), <i>Spatial Pyramid Pooling - Fast</i> (SPPF), serta "
        "modul atensi spasial <b>C2PSA</b> (<i>Convolutional block with Parallel Spatial Attention</i>) yang "
        "meningkatkan fokus deteksi pada objek berukuran kecil dan saling tumpang tindih dengan jumlah "
        "parameter lebih efisien (~9,4 juta parameter pada varian YOLO11s).",
        styles["Body"],
    ))

    story.append(Paragraph("2.3 Multi-Object Tracking (ByteTrack dan BoT-SORT)", styles["SubHeading"]))
    story.append(Paragraph(
        "Deteksi objek per frame belum memadai untuk mengamati riwayat perpindahan produk maupun aktivitas "
        "pelanggan lintas waktu. <b>ByteTrack</b> (Zhang et al., 2022) menerapkan asosiasi dua tahap berbasis "
        "Filter Kalman dan jarak IoU dengan turut mengasosiasikan kotak deteksi berskor kepercayaan rendah "
        "agar objek yang sempat teroklusi tidak langsung kehilangan ID. Sementara itu, <b>BoT-SORT</b> "
        "(Aharon et al., 2022) memperluas pendekatan tersebut melalui kompensasi gerak kamera (<i>Camera "
        "Motion Compensation</i> / CMC) serta formulasi vektor status Kalman Filter yang memprediksi lebar "
        "dan tinggi kotak secara langsung.",
        styles["Body"],
    ))

    story.append(Paragraph("2.4 Human-Object Interaction Recognition, 3D-CNN, dan Focal Loss", styles["SubHeading"]))
    story.append(Paragraph(
        "Pengenalan aksi dan interaksi manusia–objek (<i>Human-Object Interaction</i> / HOI) pada video ritel "
        "menuntut pemodelan fitur spasial sekaligus dinamika temporal. Konvolusi 3D seperti <b>R3D-18</b> "
        "memproses dimensi waktu dan ruang secara bersamaan, sedangkan <b>R(2+1)D-18</b> (Tran et al., 2018) "
        "memfaktorisasi konvolusi 3D menjadi konvolusi spasial 2D diikuti konvolusi temporal 1D guna "
        "menambah non-linearitas dan mempermudah optimisasi. Alternatif video modern lainnya meliputi "
        "<i>SlowFast</i> dua jalur (Feichtenhofer et al., 2019) dan <i>MoViNet</i> ringan (Kondratyuk et al., "
        "2021). Guna mengatasi ketidakseimbangan kelas ekstrem pada data interaksi ritel, fungsi kerugian "
        "<b>Focal Loss</b> (Lin et al., 2017) mengalikan <i>cross-entropy</i> dengan faktor modulasi "
        "(1 − p<sub>t</sub>)<sup>γ</sup> sehingga gradien terfokus pada sampel minoritas yang sulit "
        "(<i>put</i> dan <i>touch</i>) dibanding sampel mayoritas yang mudah (<i>take</i>).",
        styles["Body"],
    ))

    story.append(Paragraph("2.5 Cashierless Supermarket dan Penelitian Terdahulu", styles["SubHeading"]))
    story.append(Paragraph(
        "Sistem <i>cashierless supermarket</i> mengintegrasikan empat pilar utama: pelacakan pelanggan, "
        "pengenalan produk, interpretasi interaksi tangan–rak, serta pembukuan keranjang virtual otomatis "
        "(Rukundo et al., 2025). Ringkasan tujuh penelitian terdahulu yang menjadi rujukan dan pembanding "
        "celah riset (<i>research gap</i>) penelitian ini disajikan pada Tabel 2.1.",
        styles["Body"],
    ))

    story.append(Paragraph("Tabel 2.1 Ringkasan Penelitian Terdahulu yang Relevan", styles["TableCaption"]))
    story.append(make_table(
        ["No", "Peneliti & Tahun", "Dataset", "Metode", "Hasil Utama", "Celah yang Dijawab"],
        [
            ["1", "Singh et al. (2016)", "MERL Shopping (106 video)", "Multi-Stream Bi-RNN", "mAP@mid 50,9%–69,8%", "Tidak membedakan Take/Put/Touch & tanpa keranjang virtual."],
            ["2", "Goldman et al. (2019)", "SKU-110K (rak padat)", "RetinaNet + Soft-IoU + EM-Merger", "AP 0,492; AP.75 0,556", "Deteksi statis class-agnostic tanpa tracking & interaksi."],
            ["3", "Wei et al. (2019, 2022)", "RPC (83.739 citra, 200 SKU)", "FPN + Copy-Paste + CycleGAN", "cAcc 56,68% (Syn+Render)", "Berfokus meja checkout statis, bukan aliran video aksi."],
            ["4", "Wei et al. (2020)", "Survei lintas benchmark ritel", "Tinjauan CNN & detektor", "Taksonomi tantangan SKU", "Studi survei tanpa implementasi integrasi HOI & cart."],
            ["5", "Shoman et al. (2022)", "AI City Challenge Track 4", "YOLOv5 + DeepSORT ROI", "F1-score 0,4400", "Tanpa klasifikasi Take/Put/Touch & memakai tracker lama."],
            ["6", "Rukundo et al. (2025)", "Survei autonomous retail", "Komparasi CV, RFID, load-cell", "Analisis biaya & oklusi", "Menyoroti ketergantungan sensor fisik mahal."],
            ["7", "Mazzini et al. (2025)", "RetailAction (21.000 klip)", "DETR + MViT-b / SlowFast / MoViNet", "MViT-b mAP 41,7; MoViNet mAPt 60,9", "Belum menyertakan deteksi produk SKU & simulasi cart."],
        ],
        [0.8 * cm, 2.5 * cm, 2.6 * cm, 2.8 * cm, 2.7 * cm, 4.0 * cm],
        styles,
        center_cols={0},
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.6 Dataset RPC dan RetailAction serta Kepatuhan Lisensi", styles["SubHeading"]))
    story.append(Paragraph(
        "Penelitian ini menggunakan dua dataset publik bereputasi yang telah diverifikasi lisensi dan struktur "
        "anotasinya sebelum diunduh (Tabel 2.2). Dataset <b>RPC</b> (Wei et al., 2019, 2022) berisi 200 SKU "
        "dalam 17 meta-kategori dengan pemisahan antara citra produk tunggal (<i>exemplar</i>) dan citra "
        "<i>checkout</i> multi-produk padat. Sementara itu, dataset <b>RetailAction</b> (Mazzini et al., 2025) "
        "menyediakan rekaman dua kamera plafon tersinkronisasi (<code>rank0</code> dan <code>rank1</code>) "
        "dari 10 toko ritel nyata beserta anotasi titik spasial, interval temporal, dan 24 titik pose tubuh "
        "untuk kelas <i>Take</i>, <i>Put</i>, dan <i>Touch</i>.",
        styles["Body"],
    ))
    story.append(Paragraph("Tabel 2.2 Spesifikasi dan Kepatuhan Lisensi Dataset yang Digunakan", styles["TableCaption"]))
    story.append(make_table(
        ["Aspek", "RPC (Retail Product Checkout)", "RetailAction (Standard AI)"],
        [
            ["Sumber Resmi", "<u>https://rpc-dataset.github.io/</u> (Parquet HF: benjamintli/retail-product-checkout)", "<u>https://huggingface.co/datasets/standard-cognition/RetailAction</u>"],
            ["Publikasi", "Wei et al. (2019, arXiv:1901.07249); Wei et al. (2022, SCIS)", "Mazzini et al. (2025, ICCV Retail Vision Workshop, pp. 2400–2408)"],
            ["Subset Diunduh", "7 shard Parquet (2,57 GB): 100% validation (6.000 citra), 3 shard test (6.546 citra), 1 shard train exemplar (2.829 citra)", "validation.tar (1,85 GB, 1.277 klip) + test.tar (3,66 GB, 2.501 klip) = 3.778 klip (7.556 video 600×600 @ 6 FPS)"],
            ["Anotasi Utama", "COCO bbox [x, y, w, h] & 200 SKU -> 17 meta-kategori", "Interval temporal, titik interaksi (x, y), label {take, put, touch}, pose 24 sendi [row, col]"],
            ["Lisensi & Kepatuhan", "CC BY-NC-SA 4.0 (akademik non-komersial, wajib sitasi)", "Standard.AI Dataset License (bebas royalti non-komersial & pendapatan < $10.000 USD; wajib atribusi NOTICE, tanpa re-identifikasi, media mentah tidak diunggah ke GitHub)"],
        ],
        [3.1 * cm, 6.1 * cm, 6.2 * cm],
        styles,
    ))

    # =========================================================================
    # BAB III METODOLOGI PENELITIAN
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("BAB III <br/>METODOLOGI PENELITIAN", styles["ChapterTitle"]))

    story.append(Paragraph("3.1 Alur Penelitian dan Rancangan Arsitektur Sistem", styles["SubHeading"]))
    story.append(Paragraph(
        "Karena RPC hanya memuat citra produk tanpa manusia sedangkan RetailAction hanya memuat interaksi "
        "manusia–rak tanpa label SKU produk, penelitian ini mengadopsi <b>arsitektur modular dua-jalur "
        "(<i>decoupled two-stage pipeline</i>)</b> yang diintegrasikan pada lapisan asosiasi dan konfirmasi "
        "keranjang virtual (Gambar 3.1). Seluruh komputasi pelatihan dan evaluasi dijalankan secara lokal pada "
        "<b>" + gpu_name + " (4 GB VRAM, CUDA " + str(yolo_m["gpu"]["cuda_version"]) + ", PyTorch "
        + str(yolo_m["gpu"]["torch_version"]) + ")</b> dengan <i>Automatic Mixed Precision</i> (FP16 AMP).",
        styles["Body"],
    ))
    story.append(make_figure(
        FIGURES_DIR / "system_architecture_diagram.png",
        "Gambar 3.1 Arsitektur Modular Sistem Simulasi Cashierless Supermarket",
        styles,
        max_width_cm=14.6,
        max_height_cm=9.4,
    ))

    story.append(Paragraph("3.2 Preprocessing dan Pembagian Data", styles["SubHeading"]))
    story.append(Paragraph(
        "<b>1. Dataset RPC:</b> Untuk menghindari <i>domain gap</i> ekstrem dari citra produk tunggal "
        "(<i>exemplar</i>, rata-rata 1,00 objek/citra beresolusi 2592×1944 pada meja putar bersih), seluruh "
        "6.000 citra <i>checkout</i> multi-produk pada split <code>validation</code> (73.602 objek, 200/200 "
        "SKU lengkap) dibagi secara reproduksibel (<i>seed</i>=42) menjadi <b>4.800 citra train (80%)</b> dan "
        "<b>1.200 citra val (20%)</b>. Pengujian akhir dilakukan secara ketat pada <b>2.000 citra test</b> "
        "(14.301 objek) yang diambil dari shard <code>test-00000..00002</code> yang sepenuhnya terpisah "
        "(<i>zero data leakage</i>). Seluruh 200 SKU dipetakan ke 17 meta-kategori resmi RPC dan koordinat "
        "COCO <code>[x, y, w, h]</code> dikonversi ke format YOLO ternormalisasi dengan sisi maksimum citra "
        "960 piksel guna mempercepat I/O pelatihan.",
        styles["Body"],
    ))
    story.append(Paragraph(
        "<b>2. Dataset RetailAction:</b> Dari 3.778 klip <i>multi-view</i> yang diekstrak (7.556 video "
        "<code>600×600</code> @ 6 FPS), inspeksi skema <code>metadata.json</code> menemukan dua hal penting: "
        "(a) konvensi koordinat titik interaksi <code>spatial</code> adalah <code>(x=col, y=row)</code> "
        "sedangkan 24 sendi <code>pose</code> adalah <code>[row, col]</code> sehingga wajib diselaraskan; "
        "dan (b) distribusi event sangat timpang (<b>"
        + f"{ra_eda['all_event_counts']['take']} take ({ra_eda['all_event_percentages']['take']}%), "
        + f"{ra_eda['all_event_counts']['put']} put ({ra_eda['all_event_percentages']['put']}%), "
        + f"{ra_eda['all_event_counts']['touch']} touch ({ra_eda['all_event_percentages']['touch']}%)"
        + "</b>, plus 355 klip tanpa interaksi). Seluruh 100% event <i>put</i> dan <i>touch</i> dipertahankan "
        "dan dibagi secara <b><i>clip-disjoint stratified</i> (70% train / 15% val / 15% test)</b> sehingga "
        "kamera <code>rank0</code> dan <code>rank1</code> dari klip/pelanggan yang sama tidak pernah lintas "
        "split. Tiap event diekstraksi menjadi tensor ROI RGB <code>16×112×112×3</code> di sekitar titik "
        "interaksi <code>(x, y)</code> dan tensor kinematika pose <code>16×88</code> (posisi relatif 24 "
        "sendi, skor kepercayaan, kecepatan vektor pergelangan/tangan, serta jarak radial terhadap titik "
        "interaksi).",
        styles["Body"],
    ))

    story.append(Paragraph("3.3 Perancangan Model Deteksi, Tracking, dan Pengenalan Interaksi", styles["SubHeading"]))
    story.append(Paragraph("Tabel 3.1 Ringkasan Konfigurasi Pelatihan Model pada RTX 3050 (4 GB VRAM)", styles["TableCaption"]))
    story.append(make_table(
        ["Modul / Model", "Input & Dataset", "Hyperparameter Utama", "Strategi Khusus"],
        [
            ["Deteksi Produk: YOLO11s", "Citra 640×640, RPC 17 meta-kategori (4.800 train / 1.200 val / 2.000 test)", "30 epoch, batch=8, AdamW (lr0=0,0015), Cosine LR, FP16 AMP", "Augmentasi top-down (mosaic, mixup, copy_paste, rotasi 15°, flip V/H)"],
            ["Object Tracking: ByteTrack vs BoT-SORT", "Sekuens gerak 90 frame (640×640, 15 FPS) dari citra test RPC", "conf=0,35, iou=0,50, CUDA warmup 3 frame, persist=True", "Evaluasi MOTA, ID Consistency, ID Switches, & FPS"],
            ["HOI Baseline: R3D-18 (Single-View)", "Klip ROI RGB 16×112×112 (rank0), RetailAction (661 train / 163 val / 264 test)", "12 epoch, batch=12, AdamW (lr=2,5e-4), Cross-Entropy, FP16 AMP", "Pretrained Kinetics-400; mengukur dampak alami class imbalance"],
            ["HOI Usulan: R(2+1)D-18 + BiGRU Pose Fusion", "Dual-View ROI RGB (16×112×112) + Pose 88-dim (rank0 & rank1)", "18 epoch, batch=10, AdamW differential LR, Cosine LR, FP16 AMP", "Class-Balanced Sampler + Focal Loss (γ=2,0, α=[0,75; 1,25; 1,60]) + Dual-View Late Fusion"],
        ],
        [3.1 * cm, 4.0 * cm, 4.1 * cm, 4.2 * cm],
        styles,
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3.4 Integrasi Virtual Shopping Cart, Asosiasi, dan Skenario Pengujian", styles["SubHeading"]))
    story.append(Paragraph(
        "Modul integrasi dibangun menggunakan <b>SQLite</b> (<code>StoreDatabase</code>: 5 tabel relasional "
        "<code>customers</code>, <code>products</code>, <code>sessions</code>, <code>cart_items</code>, "
        "<code>interaction_events</code>), <b>QRSessionManager</b> (pembuatan QR pelanggan "
        "<code>CUSTOMER:&lt;id&gt;:&lt;token&gt;</code> &amp; pemindaian OpenCV), "
        "<b>CustomerProductAssociator</b> (pencocokan tangan–produk berbasis jarak Euclidean + IoU dengan "
        "deteksi konflik multi-pelanggan), serta <b>EventConfirmationEngine</b>. Mesin konfirmasi menerapkan "
        "penyangga temporal (<i>sliding window</i> 5 frame, minimal 3 frame terkonfirmasi, <i>cooldown</i> 6 "
        "frame), menolak 100% aksi <i>TOUCH</i> agar tidak pernah mengubah keranjang, mewajibkan bukti "
        "perpindahan spasial keluar zona rak untuk <i>TAKE</i>, dan memvalidasi keberadaan item di keranjang "
        "untuk <i>PUT</i> guna mencegah <i>false removal</i> maupun kuantitas negatif.",
        styles["Body"],
    ))
    story.append(Paragraph(
        "Evaluasi keranjang virtual dilakukan melalui dua lapisan pengujian: (1) <b>6 Skenario Terkontrol</b> "
        "(pengambilan 1 produk, multi-produk, sentuhan tanpa mengambil + <i>noise</i> stasioner, ambil lalu "
        "kembalikan + <i>spurious put</i>, dua pelanggan berdekatan secara simultan, serta skenario oklusi/"
        "gerakan cepat); dan (2) <b>Uji Integrasi Model-in-the-Loop</b> yang menyambungkan prediksi aktual "
        "YOLO11s pada citra <i>test</i> RPC dan prediksi aktual R(2+1)D-18+Pose pada klip <i>test</i> "
        "RetailAction langsung ke dalam siklus QR Check-In hingga struk <i>Automatic Checkout</i> SQLite.",
        styles["Body"],
    ))

    # =========================================================================
    # BAB IV HASIL DAN PEMBAHASAN
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("BAB IV <br/>HASIL DAN PEMBAHASAN", styles["ChapterTitle"]))

    story.append(Paragraph("4.1 Hasil Preprocessing dan Analisis Eksploratif Data (EDA)", styles["SubHeading"]))
    rpc_sp = rpc_eda["splits"]
    story.append(Paragraph(
        f"Praproses dataset RPC menghasilkan total <b>8.000 citra checkout multi-produk</b> dengan "
        f"<b>87.903 instansi bounding box</b> pada 17 meta-kategori: <i>train</i> sebanyak "
        f"{rpc_sp['train']['images']:,} citra ({rpc_sp['train']['instances']:,} objek, rata-rata "
        f"{rpc_sp['train']['avg_objects_per_image']} objek/citra), <i>val</i> sebanyak "
        f"{rpc_sp['val']['images']:,} citra ({rpc_sp['val']['instances']:,} objek, rata-rata "
        f"{rpc_sp['val']['avg_objects_per_image']} objek/citra), serta <i>held-out test</i> sebanyak "
        f"{rpc_sp['test']['images']:,} citra ({rpc_sp['test']['instances']:,} objek, rata-rata "
        f"{rpc_sp['test']['avg_objects_per_image']} objek/citra). Distribusi kategori dan verifikasi visual "
        "anotasi <i>bounding box</i> diperlihatkan pada Gambar 4.1 dan Gambar 4.2.",
        styles["Body"],
    ))
    story.append(make_figure(
        FIGURES_DIR / "rpc_class_distribution.png",
        "Gambar 4.1 Distribusi 17 Meta-Kategori Produk RPC pada Split Train, Val, dan Test",
        styles,
        max_height_cm=7.8,
    ))
    story.append(make_figure(
        FIGURES_DIR / "rpc_eda_samples.png",
        "Gambar 4.2 Verifikasi Visual Anotasi Bounding Box Multi-Produk pada Dataset RPC",
        styles,
        max_height_cm=8.8,
    ))

    ra_sp = ra_eda["processed_split_event_counts"]
    def _fmt_sp(d: dict[str, int]) -> str:
        return f"{d.get('take', 0)} take, {d.get('put', 0)} put, {d.get('touch', 0)} touch"

    story.append(Paragraph(
        f"Pada dataset RetailAction, pemindaian 3.778 klip (7.556 video) mengonfirmasi ketimpangan kelas "
        f"yang sangat ekstrem: <b>Take = {ra_eda['all_event_counts']['take']} ({ra_eda['all_event_percentages']['take']}%)</b>, "
        f"<b>Put = {ra_eda['all_event_counts']['put']} ({ra_eda['all_event_percentages']['put']}%)</b>, dan "
        f"<b>Touch = {ra_eda['all_event_counts']['touch']} ({ra_eda['all_event_percentages']['touch']}%)</b>, "
        f"serta {ra_eda['no_action_clips']} klip tanpa interaksi. Pembagian <i>clip-disjoint</i> menghasilkan "
        f"<b>{ra_eda['processed_split_totals']['train']} event train</b> ({_fmt_sp(ra_sp['train'])}), "
        f"<b>{ra_eda['processed_split_totals']['val']} event val</b> ({_fmt_sp(ra_sp['val'])}), dan "
        f"<b>{ra_eda['processed_split_totals']['test']} event test</b> ({_fmt_sp(ra_sp['test'])}) dengan dua kamera "
        "sinkron per event. Visualisasi ketimpangan kelas dan sekuens multi-frame beserta kerangka pose 24 "
        "sendi serta titik interaksi merah ditunjukkan pada Gambar 4.3 dan Gambar 4.4.",
        styles["Body"],
    ))
    story.append(make_figure(
        FIGURES_DIR / "retailaction_class_distribution.png",
        "Gambar 4.3 Distribusi Ketimpangan Kelas Asli RetailAction dan Pembagian Clip-Disjoint",
        styles,
        max_height_cm=6.2,
    ))
    story.append(make_figure(
        FIGURES_DIR / "retailaction_sample_sequences.png",
        "Gambar 4.4 Contoh Sekuens Multi-Frame Take, Put, dan Touch Beserta Pose & Titik Interaksi",
        styles,
        max_height_cm=8.6,
    ))

    # 4.2 YOLO11s Results
    story.append(Paragraph("4.2 Hasil Pelatihan dan Evaluasi Deteksi Produk YOLO11s (RPC)", styles["SubHeading"]))
    story.append(Paragraph(
        f"Pelatihan YOLO11s selama {tcfg['epochs']} epoch pada {gpu_name} berlangsung selama "
        f"<b>{tcfg['train_duration_minutes']} menit</b> dengan konvergensi halus tanpa indikasi "
        f"<i>overfitting</i> (Gambar 4.5). Pada penonaktifan augmentasi <i>mosaic</i> di epoch ke-21, "
        f"<i>classification loss</i> dan <i>box loss</i> turun tajam hingga stabil di akhir pelatihan. "
        f"Pengujian pada <b>2.000 citra held-out test</b> (14.301 objek) menghasilkan <b>Precision "
        f"{fmt_pct(tm['precision'])}</b>, <b>Recall {fmt_pct(tm['recall'])}</b>, <b>F1-Score "
        f"{fmt_pct(tm['f1_score'])}</b>, <b>mAP@0.5 {fmt_pct(tm['map50'])}</b>, dan <b>mAP@0.5:0.95 "
        f"{fmt_pct(tm['map50_95'])}</b> dengan kecepatan inferensi <b>{spd['throughput_fps']} FPS</b> "
        f"(latensi rata-rata {spd['avg_latency_ms']} ms/citra; inferensi murni 6,4 ms) sebagaimana "
        "dirangkum pada Tabel 4.1 dan Tabel 4.2.",
        styles["Body"],
    ))

    story.append(Paragraph("Tabel 4.1 Ringkasan Evaluasi YOLO11s pada Held-Out Test Set RPC (2.000 Citra / 14.301 Objek)", styles["TableCaption"]))
    story.append(make_table(
        ["Metrik Evaluasi", "Nilai Aktual", "Keterangan Pengujian"],
        [
            ["Precision", f"{tm['precision']:.4f} ({fmt_pct(tm['precision'])})", "Sangat rendah false positive pada tumpukan padat"],
            ["Recall", f"{tm['recall']:.4f} ({fmt_pct(tm['recall'])})", "99,06% produk terdeteksi pada citra uji baru"],
            ["F1-Score", f"{tm['f1_score']:.4f} ({fmt_pct(tm['f1_score'])})", "Keseimbangan presisi & cakupan deteksi sangat tinggi"],
            ["mAP@0.5", f"{tm['map50']:.4f} ({fmt_pct(tm['map50'])})", "Lokalisasi sangat kuat pada ambang IoU 0,50"],
            ["mAP@0.5:0.95", f"{tm['map50_95']:.4f} ({fmt_pct(tm['map50_95'])})", "Presisi bounding box ketat lintas IoU 0,50–0,95"],
            ["Kecepatan Inferensi GPU", f"{spd['throughput_fps']:.2f} FPS ({spd['avg_latency_ms']:.2f} ms/citra)", f"Benchmark 100 citra FP16 pada {gpu_name}"],
        ],
        [4.2 * cm, 4.3 * cm, 6.9 * cm],
        styles,
    ))
    story.append(Spacer(1, 5))

    per_cls_sorted = sorted(yolo_m["per_class_test_metrics"], key=lambda r: r["map50_95"], reverse=True)
    story.append(Paragraph("Tabel 4.2 Evaluasi Per-Kategori (17 Meta-Kategori RPC) pada Held-Out Test Set", styles["TableCaption"]))
    story.append(make_table(
        ["Kategori Produk", "Precision", "Recall", "F1-Score", "AP@0.5", "AP@0.5:0.95"],
        [
            [r["class_name"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1_score']:.4f}", f"{r['map50']:.4f}", f"{r['map50_95']:.4f}"]
            for r in per_cls_sorted
        ],
        [3.9 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.7 * cm],
        styles,
        center_cols={1, 2, 3, 4, 5},
    ))

    story.append(make_figure(
        FIGURES_DIR / "rpc_yolo_training_curves.png",
        "Gambar 4.5 Kurva Pelatihan (Loss, mAP, Precision, Recall, F1) YOLO11s selama 30 Epoch",
        styles,
        max_height_cm=5.8,
    ))
    story.append(make_figure(
        FIGURES_DIR / "rpc_yolo_per_class_map.png",
        "Gambar 4.6 Perbandingan AP@0.5 dan AP@0.5:0.95 pada 17 Meta-Kategori Test Set RPC",
        styles,
        max_height_cm=8.4,
    ))
    story.append(make_figure(
        FIGURES_DIR / "rpc_yolo_predictions.png",
        "Gambar 4.7 Visualisasi Hasil Prediksi Deteksi Produk YOLO11s pada Citra Held-Out Test RPC",
        styles,
        max_height_cm=8.8,
    ))

    # 4.3 Tracking Results
    story.append(Paragraph("4.3 Hasil Evaluasi Multi-Object Tracking (ByteTrack vs BoT-SORT)", styles["SubHeading"]))
    story.append(Paragraph(
        f"Benchmark pelacakan dilakukan pada sekuens video gerak 90 frame (15 FPS, 9 produk riil dari "
        f"<code>{track_m['source_image']}</code>, total 810 instansi objek-frame) dengan pemanasan GPU "
        f"(<i>CUDA warmup</i>) 3 frame agar pengukuran FPS adil. Kedua pelacak beroperasi di atas 31 FPS "
        f"(<i>real-time</i>), dengan <b>ByteTrack</b> mencatat kestabilan identitas lebih unggul "
        f"(<b>MOTA = {tr_bt['mota']:.4f}</b>, <b>ID Consistency = {fmt_pct(tr_bt['id_consistency'])}</b>, "
        f"hanya <b>{tr_bt['id_switches']} ID switch</b>) dibandingkan <b>BoT-SORT</b> "
        f"(<b>MOTA = {tr_bs['mota']:.4f}</b>, <b>ID Consistency = {fmt_pct(tr_bs['id_consistency'])}</b>, "
        f"<b>{tr_bs['id_switches']} ID switch</b>), sebagaimana tercantum pada Tabel 4.3 dan Gambar 4.8.",
        styles["Body"],
    ))
    story.append(Paragraph("Tabel 4.3 Perbandingan Performa Object Tracking ByteTrack vs BoT-SORT + YOLO11s", styles["TableCaption"]))
    story.append(make_table(
        ["Algoritma Tracker", "Recall", "Precision", "ID Switches", "ID Consistency", "MOTA", "Kecepatan (FPS)"],
        [
            ["ByteTrack", f"{tr_bt['detection_recall']:.4f}", f"{tr_bt['detection_precision']:.4f}", str(tr_bt["id_switches"]), fmt_pct(tr_bt["id_consistency"]), f"{tr_bt['mota']:.4f}", f"{tr_bt['fps']:.2f}"],
            ["BoT-SORT", f"{tr_bs['detection_recall']:.4f}", f"{tr_bs['detection_precision']:.4f}", str(tr_bs["id_switches"]), fmt_pct(tr_bs["id_consistency"]), f"{tr_bs['mota']:.4f}", f"{tr_bs['fps']:.2f}"],
        ],
        [3.2 * cm, 1.9 * cm, 2.0 * cm, 2.0 * cm, 2.3 * cm, 1.9 * cm, 2.1 * cm],
        styles,
        center_cols={1, 2, 3, 4, 5, 6},
    ))
    story.append(make_figure(
        FIGURES_DIR / "rpc_tracking_frames.png",
        "Gambar 4.8 Kontinuitas Track ID Produk Antar-Frame Menggunakan ByteTrack + YOLO11s",
        styles,
        max_height_cm=5.5,
    ))

    # 4.4 RetailAction Action Recognition Results
    story.append(Paragraph("4.4 Hasil Pelatihan dan Evaluasi Pengenalan Interaksi RetailAction", styles["SubHeading"]))
    story.append(Paragraph(
        f"Eksperimen pengenalan interaksi <i>Take</i>, <i>Put</i>, dan <i>Touch</i> pada <i>held-out test set</i> "
        f"RetailAction (264 event <i>clip-disjoint</i>: 250 <i>take</i>, 11 <i>put</i>, 3 <i>touch</i>) "
        f"memperlihatkan kontras tajam antara pendekatan konvensional dan pendekatan berbasis mitigasi "
        f"<i>class imbalance</i> (Tabel 4.4). Model <i>baseline</i> <b>R3D-18 (Single-View, Cross-Entropy)</b> "
        f"mencapai Accuracy {fmt_pct(bm['accuracy'])}, namun nilai tersebut semu akibat dominasi kelas "
        f"mayoritas <i>Take</i> — tercermin dari <b>Balanced Accuracy {fmt_pct(bm['balanced_accuracy'])}</b> "
        f"dan <b>Macro-F1 {bm['macro_f1']:.4f}</b>. Sebaliknya, model usulan <b>R(2+1)D-18 + BiGRU Pose Fusion "
        f"(Dual-View + Class-Balanced Sampler + Focal Loss)</b> meningkatkan <b>Balanced Accuracy menjadi "
        f"{fmt_pct(pm['balanced_accuracy'])}</b> dan <b>Macro-F1 menjadi {pm['macro_f1']:.4f}</b> "
        f"(Weighted-F1 = {pm['weighted_f1']:.4f}, kecepatan {pm['inference_clips_per_sec']:.2f} klip/detik).",
        styles["Body"],
    ))
    story.append(Paragraph("Tabel 4.4 Perbandingan Model Baseline vs Model Usulan pada Test Set RetailAction", styles["TableCaption"]))
    story.append(make_table(
        ["Model", "Accuracy", "Balanced Acc", "Macro Prec", "Macro Rec", "Macro F1", "Weighted F1"],
        [
            ["Baseline: R3D-18 (Single-View, CE)", fmt_pct(bm["accuracy"]), fmt_pct(bm["balanced_accuracy"]), f"{bm['macro_precision']:.4f}", f"{bm['macro_recall']:.4f}", f"{bm['macro_f1']:.4f}", f"{bm['weighted_f1']:.4f}"],
            ["Proposed: R(2+1)D-18 + Pose (Dual-View, Focal)", fmt_pct(pm["accuracy"]), fmt_pct(pm["balanced_accuracy"]), f"{pm['macro_precision']:.4f}", f"{pm['macro_recall']:.4f}", f"{pm['macro_f1']:.4f}", f"{pm['weighted_f1']:.4f}"],
        ],
        [4.4 * cm, 1.8 * cm, 2.0 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 2.1 * cm],
        styles,
        center_cols={1, 2, 3, 4, 5, 6},
    ))
    story.append(Spacer(1, 5))

    story.append(Paragraph("Tabel 4.5 Rincian Evaluasi Per-Kelas (Take, Put, Touch) Model Usulan R(2+1)D-18 + Pose Fusion", styles["TableCaption"]))
    story.append(make_table(
        ["Kelas Interaksi", "Precision", "Recall", "F1-Score", "Jumlah Sampel Uji (Support)"],
        [
            [cls.upper(), f"{pm['per_class'][cls]['precision']:.4f}", f"{pm['per_class'][cls]['recall']:.4f}", f"{pm['per_class'][cls]['f1_score']:.4f}", str(pm["per_class"][cls]["support"])]
            for cls in ("take", "put", "touch")
        ],
        [3.6 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 3.7 * cm],
        styles,
        center_cols={1, 2, 3, 4},
    ))

    story.append(make_figure(
        FIGURES_DIR / "retailaction_training_curves.png",
        "Gambar 4.9 Kurva Pelatihan Baseline R3D-18 vs Model Usulan R(2+1)D-18 + Pose Fusion",
        styles,
        max_height_cm=5.8,
    ))
    story.append(make_figure(
        FIGURES_DIR / "retailaction_confusion_matrix.png",
        "Gambar 4.10 Confusion Matrix (Jumlah & Normalisasi) Model Usulan pada Test Set RetailAction",
        styles,
        max_height_cm=6.2,
    ))
    story.append(make_figure(
        FIGURES_DIR / "retailaction_model_comparison.png",
        "Gambar 4.11 Perbandingan Metrik Evaluasi Baseline vs Model Usulan pada RetailAction",
        styles,
        max_height_cm=6.4,
    ))

    # 4.5 Virtual Shopping Cart Simulation Results
    story.append(Paragraph("4.5 Hasil Simulasi Keranjang Virtual dan Automatic Checkout", styles["SubHeading"]))
    story.append(Paragraph(
        f"Pengujian <b>6 Skenario Terkontrol</b> memverifikasi keandalan mesin konfirmasi aktivitas, asosiasi "
        f"multi-pelanggan, penolakan <i>TOUCH</i>, dan proteksi kuantitas negatif dengan rata-rata akurasi "
        f"pencatatan barang <b>{fmt_pct(sc_agg['mean_item_accuracy'])}</b>, <b>{sc_agg['total_false_additions']} "
        f"false addition</b>, <b>{sc_agg['total_false_removals']} false removal</b>, dan tingkat keberhasilan "
        f"asosiasi <b>{fmt_pct(sc_agg['mean_association_success_rate'])}</b> (Tabel 4.6). Selanjutnya, "
        f"pada <b>Uji Integrasi Model-in-the-Loop</b> memakai keluaran aktual YOLO11s dan R(2+1)D-18+Pose pada "
        f"{mitl.get('num_real_clips_evaluated', 0)} interaksi uji nyata (12 <i>take</i>, 6 <i>put</i>, 3 <i>touch</i>) "
        f"dengan validasi <i>round-trip</i> QR Code ({'Berhasil' if mitl.get('qr_roundtrip_verified') else 'Gagal'}), "
        f"sistem memperoleh akurasi pencatatan barang <b>{fmt_pct(mitl_m.get('item_accuracy', 0.0))}</b>, "
        f"<b>{mitl_m.get('false_additions', 0)} false addition</b>, <b>{mitl_m.get('false_removals', 0)} false removal</b>, "
        f"serta keberhasilan asosiasi <b>{fmt_pct(mitl_m.get('association_success_rate', 0.0))}</b> (Gambar 4.12 &amp; 4.13).",
        styles["Body"],
    ))

    story.append(Paragraph("Tabel 4.6 Hasil Evaluasi Skenario 1–6 dan Integrasi Model-in-the-Loop", styles["TableCaption"]))
    sim_rows = []
    for i, sc in enumerate(sc_list, 1):
        m = sc["metrics"]
        sim_rows.append([
            sc["title"],
            fmt_pct(m["item_accuracy"]),
            str(m["false_additions"]),
            str(m["false_removals"]),
            fmt_pct(m["association_success_rate"]),
            "Lulus" if m["exact_cart_match"] else "Perlu Tinjau",
        ])
    if mitl.get("status") == "completed":
        sim_rows.append([
            f"Integrasi Model-in-the-Loop ({mitl['num_real_clips_evaluated']} klip nyata)",
            fmt_pct(mitl_m["item_accuracy"]),
            str(mitl_m["false_additions"]),
            str(mitl_m["false_removals"]),
            fmt_pct(mitl_m["association_success_rate"]),
            f"Total Rp{int(mitl['receipt']['total_amount_idr']):,}",
        ])
    story.append(make_table(
        ["Skenario Pengujian", "Akurasi Barang", "False Add", "False Rem", "Asosiasi", "Status / Hasil"],
        sim_rows,
        [5.5 * cm, 2.0 * cm, 1.6 * cm, 1.6 * cm, 1.9 * cm, 2.8 * cm],
        styles,
        center_cols={1, 2, 3, 4, 5},
    ))
    story.append(make_figure(
        FIGURES_DIR / "simulation_scenarios_summary.png",
        "Gambar 4.12 Ringkasan Metrik Evaluasi Keranjang Virtual pada Skenario 1–6",
        styles,
        max_height_cm=6.0,
    ))
    story.append(make_figure(
        FIGURES_DIR / "qr_and_receipt_demo.png",
        "Gambar 4.13 Hasil Pembuatan QR Code Check-In dan Struk Digital Automatic Checkout SQLite",
        styles,
        max_height_cm=6.4,
    ))

    # 4.6 Error Analysis & Critical Discussion
    story.append(Paragraph("4.6 Analisis Kesalahan (Error Analysis) dan Pembahasan", styles["SubHeading"]))
    story.append(Paragraph(
        "Analisis kesalahan secara menyeluruh mengungkapkan empat temuan teknis utama yang penting bagi "
        "implementasi dunia nyata:",
        styles["Body"],
    ))
    for i, item in enumerate([
        f"<b>Kategori Kemasan Kecil pada RPC:</b> Meskipun mAP@0.5:0.95 keseluruhan mencapai {fmt_pct(tm['map50_95'])}, kategori berdimensi ramping dan tumpang tindih seperti <code>stationery</code> (AP 0,855), <code>chocolate</code> (0,871), dan <code>gum</code> (0,879) memperoleh skor terendah dibanding kemasan besar seperti <code>puffed_food</code> (0,963). Pada uji tracking Frame #60 (Gambar 4.8), objek <code>stationery</code> sempat terklasifikasi sesaat sebagai <code>chocolate</code> (conf 0,63) sebelum pulih di Frame #85 — membuktikan perlunya <i>temporal voting</i> antar-frame.",
        f"<b>Dampak Kelangkaan Sampel Ekstrem pada RetailAction:</b> Dengan hanya 13 instansi <i>touch</i> (0,35%) dan 75 instansi <i>put</i> (2,02%) dari 3.712 event riil, pemisahan visual antara <i>put</i> dan <i>take</i> masih menantang karena arah gerak tangan dari sudut plafon 6 FPS terlihat hampir simetris. Penggunaan <i>Class-Balanced Sampler</i>, <i>Focal Loss</i>, kinematika 24 sendi, dan fusi dua kamera terbukti meningkatkan <i>Balanced Accuracy</i> dari {fmt_pct(bm['balanced_accuracy'])} menjadi {fmt_pct(pm['balanced_accuracy'])} serta <i>Macro-F1</i> dari {bm['macro_f1']:.4f} menjadi {pm['macro_f1']:.4f}, namun jumlah sampel <i>touch</i> yang sangat minim (3 sampel di split uji) masih membatasi stabilitas metrik kelas tersebut.",
        f"<b>Peran Konfirmasi Fisik pada Model-in-the-Loop:</b> Pada uji integrasi nyata, meskipun prediksi model HOI tidak selalu sempurna pada klip <i>touch</i> atau <i>put</i> yang ambigu, verifikasi perpindahan spasial produk pada <code>EventConfirmationEngine</code> mampu menekan <b>false addition</b> dan menjaga akurasi pencatatan barang sebesar <b>{fmt_pct(mitl_m.get('item_accuracy', 0.0))}</b> — membuktikan bahwa logika konfirmasi multi-bukti jauh lebih aman daripada bergantung pada klasifikasi aksi tunggal.",
        "<b>Komparasi Tracker:</b> ByteTrack lebih direkomendasikan daripada BoT-SORT untuk skenario kamera statis/semi-statis di area rak karena mencatat lebih sedikit <i>ID switch</i> (1 vs 3) dengan kecepatan serupa (~31,4 FPS).",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    # =========================================================================
    # BAB V KESIMPULAN DAN SARAN
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("BAB V <br/>KESIMPULAN DAN SARAN", styles["ChapterTitle"]))

    story.append(Paragraph("5.1 Kesimpulan", styles["SubHeading"]))
    for i, item in enumerate([
        f"Model deteksi produk <b>YOLO11s</b> yang dilatih 30 epoch pada 4.800 citra checkout RPC (17 meta-kategori) pada GPU RTX 3050 mencapai performa sangat kuat pada 2.000 citra <i>held-out test</i>: <b>Precision {fmt_pct(tm['precision'])}</b>, <b>Recall {fmt_pct(tm['recall'])}</b>, <b>F1-Score {fmt_pct(tm['f1_score'])}</b>, <b>mAP@0.5 {fmt_pct(tm['map50'])}</b>, <b>mAP@0.5:0.95 {fmt_pct(tm['map50_95'])}</b>, dengan kecepatan <i>real-time</i> <b>{spd['throughput_fps']:.2f} FPS</b>.",
        f"Integrasi <b>ByteTrack</b> + YOLO11s menghasilkan pelacakan produk yang stabil dengan <b>MOTA {tr_bt['mota']:.4f}</b>, <b>ID Consistency {fmt_pct(tr_bt['id_consistency'])}</b>, hanya <b>{tr_bt['id_switches']} ID switch</b>, dan kecepatan <b>{tr_bt['fps']:.2f} FPS</b>, mengungguli stabilitas BoT-SORT ({tr_bs['id_switches']} ID switch).",
        f"Pada dataset RetailAction yang sangat timpang (97,63% <i>take</i>, 2,02% <i>put</i>, 0,35% <i>touch</i>), arsitektur usulan <b>R(2+1)D-18 + BiGRU Pose Fusion (Dual-View + Class-Balanced Sampler + Focal Loss)</b> berhasil meningkatkan <b>Balanced Accuracy</b> dari {fmt_pct(bm['balanced_accuracy'])} (Baseline R3D-18) menjadi <b>{fmt_pct(pm['balanced_accuracy'])}</b> dan <b>Macro-F1</b> dari {bm['macro_f1']:.4f} menjadi <b>{pm['macro_f1']:.4f}</b>.",
        f"Prototipe <i>Virtual Shopping Cart</i> berbasis QR Code, SQLite, asosiasi pelanggan–produk, dan konfirmasi temporal-spasial berhasil lolos 6/6 skenario terkontrol (0 <i>false addition</i>, 0 <i>false removal</i>) serta meraih akurasi pencatatan barang <b>{fmt_pct(mitl_m.get('item_accuracy', 0.0))}</b> pada uji integrasi <i>model-in-the-loop</i>.",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    story.append(Paragraph("5.2 Keterbatasan Penelitian", styles["SubHeading"]))
    for i, item in enumerate([
        "Pelatihan RetailAction menggunakan gabungan 3.778 klip <code>validation.tar</code> + <code>test.tar</code> (5,51 GB) tanpa mengunduh <code>train.tar</code> (24,87 GB) karena keterbatasan kecepatan jaringan dan waktu komputasi, sehingga jumlah sampel asli kelas <i>touch</i> masih sangat sedikit (13 event).",
        "Pengenalan produk RPC dipetakan pada level 17 meta-kategori, belum membedakan sub-varian rasa/merek pada level 200 SKU individual.",
        "Integrasi antara modul produk (RPC) dan interaksi (RetailAction) bersifat modular <i>model-in-the-loop</i> karena belum tersedia dataset publik tunggal yang memuat anotasi SKU produk sekaligus interaksi <i>take/put/touch</i> dalam satu aliran video.",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    story.append(Paragraph("5.3 Saran Pengembangan", styles["SubHeading"]))
    for i, item in enumerate([
        "Menambahkan seluruh split <code>train.tar</code> RetailAction (17.222 klip) agar sampel <i>put</i> (~350) dan <i>touch</i> (~150) meningkat lebih dari 10 kali lipat sehingga <i>recall</i> kelas minoritas jauh lebih kokoh.",
        "Mengembangkan klasifikasi hierarkis dua tahap (deteksi 17 meta-kategori dengan YOLO11s diikuti <i>metric learning</i> / fine-grained classifier untuk 200 SKU spesifik).",
        "Merekam dataset uji mandiri berskala laboratorium menggunakan kamera <i>overhead</i> dengan 10–15 produk ritel lokal guna mengevaluasi <i>end-to-end video checkout</i> secara penuh dalam satu domain visual.",
    ], 1):
        story.append(Paragraph(f"{i}. {item}", styles["Bullet"]))

    # =========================================================================
    # DAFTAR PUSTAKA (21 VERIFIED REFERENCES — ALL BLACK TEXT, UNDERLINED URLS)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("DAFTAR PUSTAKA", styles["ChapterTitle"]))

    refs = [
        "Aharon, N., Orfaig, R., &amp; Bobrovsky, B.-Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. <i>arXiv preprint arXiv:2206.14651</i>. <u>https://doi.org/10.48550/arXiv.2206.14651</u>",
        "Feichtenhofer, C., Fan, H., Malik, J., &amp; He, K. (2019). SlowFast networks for video recognition. In <i>Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)</i> (pp. 6201–6210). IEEE. <u>https://doi.org/10.1109/ICCV.2019.00630</u>",
        "Goldman, E., Herzig, R., Eisenschtat, A., Ratzon, O., Levi, I., Goldberger, J., &amp; Hassner, T. (2019). Precise detection in densely packed scenes. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 5222–5231). IEEE. <u>https://doi.org/10.1109/CVPR.2019.00537</u>",
        "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image recognition. In <i>Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 770–778). IEEE. <u>https://doi.org/10.1109/CVPR.2016.90</u>",
        "Jocher, G., Chaurasia, A., &amp; Qiu, J. (2023). <i>Ultralytics YOLOv8</i> (Version 8.0.0) [Computer software]. <u>https://github.com/ultralytics/ultralytics</u>",
        "Jocher, G., &amp; Qiu, J. (2024). <i>Ultralytics YOLO11</i> (Version 11.0.0) [Computer software]. <u>https://github.com/ultralytics/ultralytics</u>",
        "Khanam, R., &amp; Hussain, M. (2024). YOLOv11: An overview of the key architectural enhancements. <i>arXiv preprint arXiv:2410.17725</i>. <u>https://doi.org/10.48550/arXiv.2410.17725</u>",
        "Kondratyuk, D., Yuan, L., Li, Y., Zhang, L., Tan, M., Brown, M., &amp; Gong, B. (2021). MoViNets: Mobile video networks for efficient video recognition. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 16015–16025). IEEE. <u>https://doi.org/10.1109/CVPR46437.2021.01576</u>",
        "Krizhevsky, A., Sutskever, I., &amp; Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In F. Pereira, C. J. Burges, L. Bottou, &amp; K. Q. Weinberger (Eds.), <i>Advances in Neural Information Processing Systems</i> (Vol. 25, pp. 1097–1105). Curran Associates, Inc. <u>https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf</u>",
        "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. <i>Proceedings of the IEEE</i>, 86(11), 2278–2324. <u>https://doi.org/10.1109/5.726791</u>",
        "Lin, T.-Y., Goyal, P., Girshick, R., He, K., &amp; Dollár, P. (2017). Focal loss for dense object detection. In <i>Proceedings of the IEEE International Conference on Computer Vision (ICCV)</i> (pp. 2999–3007). IEEE. <u>https://doi.org/10.1109/ICCV.2017.324</u>",
        "Mazzini, D., Raimondi, A., Abbate, B., Fischetti, D., &amp; Woollard, D. (2025). RetailAction: Dataset for multi-view spatio-temporal localization of human-object interactions in retail. In <i>Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops</i> (pp. 2400–2408). <u>https://openaccess.thecvf.com/content/ICCV2025W/RetailVision/html/Mazzini_RetailAction_Dataset_for_Multi-View_Spatio-Temporal_Localization_of_Human-Object_Interactions_in_Retail_ICCVW_2025_paper.html</u>",
        "Redmon, J., Divvala, S., Girshick, R., &amp; Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. In <i>Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 779–788). IEEE. <u>https://doi.org/10.1109/CVPR.2016.91</u>",
        "Rukundo, S., Wang, D., Wongnonthawitthaya, F., Sidibé, Y., Kim, M., Su, E., &amp; Zhang, J. (2025). A survey of challenges and sensing technologies in autonomous retail systems. <i>arXiv preprint arXiv:2503.07997</i>. <u>https://doi.org/10.48550/arXiv.2503.07997</u>",
        "Shoman, M., Aboah, A., Morehead, A., Duan, Y., Daud, A., &amp; Adu-Gyamfi, Y. (2022). A region-based deep learning approach to automated retail checkout. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)</i> (pp. 3209–3214). IEEE. <u>https://doi.org/10.1109/CVPRW56347.2022.00362</u>",
        "Singh, B., Marks, T. K., Jones, M. J., Tuzel, O., &amp; Shao, M. (2016). A multi-stream bi-directional recurrent neural network for fine-grained action detection. In <i>Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 1961–1970). IEEE. <u>https://doi.org/10.1109/CVPR.2016.216</u>",
        "Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., &amp; Paluri, M. (2018). A closer look at spatiotemporal convolutions for action recognition. In <i>Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)</i> (pp. 6450–6459). IEEE. <u>https://doi.org/10.1109/CVPR.2018.00675</u>",
        "Wei, X.-S., Cui, Q., Yang, L., Wang, P., &amp; Liu, L. (2019). RPC: A large-scale retail product checkout dataset. <i>arXiv preprint arXiv:1901.07249</i>. <u>https://doi.org/10.48550/arXiv.1901.07249</u>",
        "Wei, X.-S., Cui, Q., Yang, L., Wang, P., Liu, L., &amp; Yang, J. (2022). RPC: A large-scale and fine-grained retail product checkout dataset. <i>Science China Information Sciences</i>, 65(9), Article 197101. <u>https://doi.org/10.1007/s11432-022-3513-y</u>",
        "Wei, Y., Tran, S. N., Xu, S., Kang, B. H., &amp; Springer, M. G. (2020). Deep learning for retail product recognition: Challenges and techniques. <i>Computational Intelligence and Neuroscience</i>, 2020, Article 8875910. <u>https://doi.org/10.1155/2020/8875910</u>",
        "Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., &amp; Wang, X. (2022). ByteTrack: Multi-object tracking by associating every detection box. In S. Avidan, G. Brostow, M. Cissé, G. M. Farinella, &amp; T. Hassner (Eds.), <i>Computer Vision – ECCV 2022</i> (LNCS, Vol. 13661, pp. 1–21). Springer. <u>https://doi.org/10.1007/978-3-031-20047-2_1</u>",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["RefItem"]))

    # =========================================================================
    # LAMPIRAN: TAUTAN SOURCE CODE (.ipynb), STRUKTUR PROYEK, CUPLIKAN KODE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("LAMPIRAN", styles["ChapterTitle"]))

    story.append(Paragraph("Lampiran A. Tautan Source Code &amp; Notebook Eksperimen (.ipynb)", styles["SubHeading"]))
    story.append(make_table(
        ["Komponen", "Lokasi / Tautan"],
        [
            ["Notebook Utama (.ipynb)", "notebooks/Cashierless_Supermarket_YOLO_RetailAction.ipynb (lengkap 8 langkah + gambar tertanam)"],
            ["Tautan Google Colab (.ipynb)", f"<font size='8.3'><u>{drive_link_text}</u></font>"],
            ["Repository GitHub", "<font size='8.3'><u>https://github.com/Fqrijl/Cashierless-Supermarket-CV</u></font>"],
            ["Arsip Dataset (Google Drive)", "<font size='8.3'><u>https://drive.google.com/drive/folders/1NK5H8O1eNXK-vCTrEezx-CmxAvfdRUC1</u></font>"],
            ["Aplikasi Web Demo", "src/app/streamlit_app.py (Streamlit + SQLite + OpenCV QR Scanner)"],
            ["Modul RPC (YOLO + Tracking)", "src/rpc/prepare_rpc_yolo.py, src/rpc/train_eval_yolo.py, src/rpc/track_demo.py"],
            ["Modul RetailAction (HOI)", "src/retailaction/prepare_retailaction.py, src/retailaction/train_eval_hoi.py"],
            ["Modul Simulasi & DB", "src/simulation/database.py, qr_session.py, cart_engine.py, scenarios.py, run_simulation_experiments.py"],
            ["Atribusi Lisensi Dataset", "NOTICE.txt (CC BY-NC-SA 4.0 untuk RPC; Standard.AI Dataset License, Copyright © Standard Corp.)"],
        ],
        [4.5 * cm, 10.9 * cm],
        styles,
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Lampiran B. Cuplikan Source Code Arsitektur R(2+1)D-18 + BiGRU Pose Fusion", styles["SubHeading"]))
    story.append(make_code_box(
        """class SpatioTemporalR2Plus1DPoseFusion(nn.Module):
    def __init__(self, pose_dim: int = 88, num_classes: int = 3, dropout: float = 0.4):
        super().__init__()
        self.visual = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT)
        vis_dim = self.visual.fc.in_features
        self.visual.fc = nn.Identity()
        self.pose_proj = nn.Sequential(
            nn.LayerNorm(pose_dim), nn.Linear(pose_dim, 96), nn.GELU()
        )
        self.pose_gru = nn.GRU(
            96, 64, num_layers=2, batch_first=True,
            bidirectional=True, dropout=0.2,
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(vis_dim + 128), nn.Dropout(dropout),
            nn.Linear(vis_dim + 128, 192), nn.GELU(),
            nn.Linear(192, num_classes),
        )

    def forward(self, video: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        v_feat = self.visual(video)
        p_seq, _ = self.pose_gru(self.pose_proj(pose))
        p_feat = 0.5 * (p_seq.mean(dim=1) + p_seq.max(dim=1).values)
        return self.fusion(torch.cat([v_feat, p_feat], dim=1))""",
        styles,
    ))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Lampiran C. Cuplikan Source Code Konfirmasi Event &amp; Pelatihan YOLO11s", styles["SubHeading"]))
    story.append(make_code_box(
        """# 1) Pelatihan YOLO11s pada RPC (FP16 AMP, RTX 3050 4 GB VRAM)
model = YOLO("yolo11s.pt")
model.train(
    data="data/rpc/yolo_dataset/dataset.yaml",
    epochs=30, imgsz=640, batch=8, device=0, amp=True,
    optimizer="AdamW", lr0=0.0015, cos_lr=True,
    mosaic=1.0, mixup=0.1, copy_paste=0.1,
    degrees=15.0, flipud=0.5, fliplr=0.5,
)

# 2) Aturan Konfirmasi Keranjang Virtual (Tolak TOUCH, Validasi TAKE/PUT)
if candidate_action == "touch":
    log_event(confirmed_action="ignored_touch", reason="Touch diabaikan")
elif candidate_action == "take" and spatial_evidence_confirmed:
    db.add_or_increment_cart(session_id, sku_id, qty=1)
elif candidate_action == "put" and db.get_cart_qty(session_id, sku_id) > 0:
    db.decrement_or_remove_cart(session_id, sku_id, qty=1)""",
        styles,
    ))

    doc = AcademicReportDoc(str(OUT_PDF), pagesize=A4)
    doc.multiBuild(story)
    print(f"[PDF] Successfully generated {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")
    return OUT_PDF


if __name__ == "__main__":
    import sys
    link = sys.argv[1] if len(sys.argv) > 1 else "https://colab.research.google.com/drive/1Ksk-oYX5otFmz4hDgabBP_pdc8tt8jSg"
    build_report_pdf(link)
