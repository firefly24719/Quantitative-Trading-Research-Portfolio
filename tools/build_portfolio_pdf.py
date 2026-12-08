"""Create a compact, readable PDF companion to the Markdown portfolio."""
from __future__ import annotations

from pathlib import Path

import matplotlib

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "strategy_portfolio_reading.pdf"


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def build() -> None:
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("PortfolioSans", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("PortfolioSansBold", str(fonts / "DejaVuSans-Bold.ttf")))
    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title", parent=styles["Title"], fontName="PortfolioSansBold", fontSize=24, leading=29, textColor=colors.HexColor("#183b67"), alignment=TA_CENTER, spaceAfter=14)
    subtitle = ParagraphStyle("Subtitle", parent=styles["Normal"], fontName="PortfolioSans", fontSize=12, leading=17, textColor=colors.HexColor("#506070"), alignment=TA_CENTER, spaceAfter=16)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="PortfolioSansBold", fontSize=17, leading=21, textColor=colors.HexColor("#183b67"), spaceBefore=4, spaceAfter=9)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="PortfolioSansBold", fontSize=12, leading=15, textColor=colors.HexColor("#355c9a"), spaceBefore=7, spaceAfter=5)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="PortfolioSans", fontSize=9.5, leading=14, textColor=colors.HexColor("#243447"), spaceAfter=7)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor("#506070"))
    note = ParagraphStyle("Note", parent=body, fontSize=8.5, leading=12, backColor=colors.HexColor("#f5f7fb"), borderColor=colors.HexColor("#d8e0ec"), borderWidth=.5, borderPadding=6, spaceBefore=5, spaceAfter=8)
    table_header = ParagraphStyle("TableHeader", parent=small, fontName="PortfolioSansBold", textColor=colors.white, alignment=TA_LEFT)
    table_cell = ParagraphStyle("TableCell", parent=small, fontSize=8.2, leading=10.5)

    def table(rows, widths):
        converted = []
        for r, row in enumerate(rows):
            converted.append([paragraph(str(x), table_header if r == 0 else table_cell) for x in row])
        t = Table(converted, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#355c9a")),
            ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#d8e0ec")),
            ("BACKGROUND", (0, 1), (-1, -1), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    story = []
    story += [Spacer(1, 22 * mm), paragraph("Quantitative Trading Research Competition", title), paragraph("A research portfolio from the USTC × FDU × SJTU 2026 anonymous multi-asset forecasting competition", subtitle)]
    story += [paragraph("The project moved from a LightGBM baseline to a time-aligned LightGBM/Ridge ensemble, tested residual and sequence-model extensions, matured an official 468-column LightGBM contract, and delivered a stateful ordered inference package.", body)]
    story += [Spacer(1, 8), table([["At a glance", "Recorded value"], ["Data", "15 anonymous assets; 323 raw features; about 16.4M labeled rows after backfill"], ["Metric", "Weighted Zero-Mean R² against the all-zero baseline"], ["Private-board snapshot", "Rank 3, 0.00355465 on 2026-10-01, as recorded in the submitted strategy report"], ["Final formula", "0.4596861 × LightGBM + 0.6592200 × Ridge + 0.2 × TabM"]], [36 * mm, 124 * mm])]
    story += [Spacer(1, 15), paragraph("Personal contribution", h2), paragraph("I led LightGBM research, per-asset Ridge construction and regularization, time-forward validation design, shared-row model comparisons, fusion decisions, non-TabM research routes, final inference integration, and the runtime/refit audit. The team captain developed TabM. I evaluated its interaction with the other components and integrated the final strategy.", body)]
    story += [paragraph("Reading boundary", h2), paragraph("This PDF is a curated portfolio reading version. It uses stored reports and receipts, excludes competition data, row-level predictions, model weights, credentials, and teammate training source, and does not claim that every historical result can be rerun from this public candidate.", note), PageBreak()]

    story += [paragraph("1. Research question and metric", h1), paragraph("Can individually weak models provide complementary information on a non-stationary multi-asset time series, and can that complementarity survive time-forward checks and a stateful ordered inference interface?", body), paragraph("Weighted Zero-Mean R² was the core score. The denominator is the weighted target energy rather than a centered variance:", body), paragraph("R²<sub>w,0</sub> = 1 − Σ wᵢ(yᵢ − ŷᵢ)² / Σ wᵢyᵢ²", note), paragraph("The reference is the all-zero prediction. This changes how model scale and fusion weights should be interpreted. The score is not conventional centered R².", body), paragraph("Research sequence", h2), paragraph("1. Establish the tree baseline and measure its training-to-future gap.<br/>2. Test a strongly regularized Ridge separately by asset.<br/>3. Align predictions by row identity and compare error complementarity.<br/>4. Estimate a separate fusion layer, while separating development OOF, post-audit outer checks, and board observations.<br/>5. Promote candidates only when a matched ensemble slot transfers to later time intervals.<br/>6. Mature the V00-468 feature contract and integrate the sequential API.", body), PageBreak()]

    story += [paragraph("2. The fusion case", h1), paragraph("The important decision was not to select the model with the highest standalone score. Ridge had a different error pattern from the tree model. On the recorded shared matrix, the prediction correlation was about 0.612 and sign agreement about 66.26%.", body), Image(str(ROOT / "assets" / "fusion_complementarity.png"), width=175 * mm, height=73 * mm), paragraph("The left panel is a common prediction matrix spanning 400000..888479 and includes a tail examined during the research process. The right panel is a comparison of complete public submissions. They answer different questions.", small), paragraph("The pooled zero-intercept WLS coefficients were 0.4596861 for LightGBM and 0.6592200 for Ridge. They are raw output weights, not normalized contribution percentages. The coefficients were later carried to more mature components and were not jointly re-estimated on the final three-model package.", body), PageBreak()]

    story += [paragraph("3. Increment tests and rejected candidates", h1), paragraph("A positive ensemble change can come from changing the old weights or from genuinely new predictive direction. The early P2 decomposition made that distinction explicit.", body), Image(str(ROOT / "assets" / "p2_decomposition.png"), width=175 * mm, height=72 * mm), paragraph("The early and later P2 panels use different model identities and evaluation contracts. They are not additive evidence.", small), Image(str(ROOT / "assets" / "candidate_decisions.png"), width=175 * mm, height=72 * mm), paragraph("Candidates were promoted only when a matched slot improved on later time blocks. The cross-fitted residual candidate improved an inner diagnostic but fell by 0.09057311 on a later frozen interval. This failure changed the selection rule: a candidate's standalone score or a small public-board increment was insufficient.", body), PageBreak()]

    story += [paragraph("4. Final strategy and validation contracts", h1), paragraph("The final frozen formula was:", body), paragraph("ŷ = 0.4596861098 L + 0.6592199648 R + 0.2 T", note), table([["Component", "Contract"], ["V00-468 LightGBM", "raw323 + asset_id + 144 history columns; seeds 2026/2027/2028; 363 rounds each"], ["Per-asset Ridge", "raw323; separate model for each of 15 assets; alpha 10⁷"], ["TabM", "250 raw + 75 history features + 4-dimensional asset embedding; four seeds; 90/10 contract"]], [42 * mm, 118 * mm]), paragraph("The final components did not share one single selection split. Early common OOF, later time-forward checks, V00 purged fold round selection, and the TabM 90/10 contract answer different questions.", body), Image(str(ROOT / "assets" / "validation_contracts.png"), width=175 * mm, height=83 * mm), PageBreak()]

    story += [paragraph("5. External observation and engineering delivery", h1), paragraph("The submitted strategy report records cumulative private-board snapshots from September 14 through October 1. The package reached rank 3 with score 0.00355465 on October 1. These are observations of the submitted package, not independent daily test sets and not component ablations.", body), Image(str(ROOT / "assets" / "private_board_snapshots.png"), width=175 * mm, height=74 * mm), paragraph("The final sequential replay covered 3,217,458 rows and 214,538 calls. The recorded mean was 19.90 ms per call. Fifteen calls exceeded 50 ms and affected 225 rows; the process remained finite and exited successfully. This is a historical runtime receipt, not a fresh benchmark of this candidate.", body), Image(str(ROOT / "assets" / "final_inference_architecture.png"), width=175 * mm, height=64 * mm), PageBreak()]

    story += [paragraph("6. Reproduction and publication boundary", h1), paragraph("On the reported validation interval (time_id 1000000..1105919, 1,544,961 rows), the refit LightGBM and Ridge predictions were nearly identical to their frozen counterparts. The four-seed TabM mean had correlation 0.9952173 with a larger amplitude difference. A cached full-combination check reported correlation 0.9998056, and 5,008 sliding windows had minimum correlation 0.9986962. Separate local sequential Model.predict() windows also exceeded 0.99. These are local reproduction checks, not an organizer-selected-window pass.", body), paragraph("The public candidate includes only the data-free Weighted Zero-Mean R² and WLS utilities recovered in the P0 workspace. Their synthetic tests pass. Full training and historical OOF reconstruction require excluded competition data, caches, and model artifacts. The original project has no declared root license, so this local candidate deliberately makes no license claim. Public release requires explicit review of attribution, upstream terms, dependencies, and the selected license.", note), paragraph("Source records", h2), paragraph("Primary factual sources are the submitted package report in ustc059_final.zip, the private research archive ledger and lineage documents, the 2026-10-12 merged review, the preserved final-package configuration and evidence receipts, and the P0 source-provenance record. The chart data file in this candidate records the source scope for every plotted series.", body)]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm, title="Quantitative Trading Research Portfolio", author="xdj")
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
