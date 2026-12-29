#!/usr/bin/env python3
"""Generate the B200-for-Philippines proposal PDF."""
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable)

OUT = "/home/oliverbob/repo/njn/docs/proposal/B200_Delivery_Proposal_PH.pdf"

NAVY = colors.HexColor("#1a2e5a")
GRAY = colors.HexColor("#444444")

styles = getSampleStyleSheet()
title = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=20,
                       textColor=NAVY, spaceAfter=6)
subtitle = ParagraphStyle("SubtitleX", parent=styles["Normal"], fontSize=12,
                          alignment=TA_CENTER, textColor=GRAY, spaceAfter=18)
h2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=13,
                    textColor=NAVY, spaceBefore=14, spaceAfter=6)
body = ParagraphStyle("BodyX", parent=styles["Normal"], fontSize=10.5,
                      leading=15, alignment=TA_JUSTIFY, spaceAfter=8)
bullet = ParagraphStyle("BulletX", parent=body, leftIndent=18,
                        bulletIndent=6, spaceAfter=4)

doc = SimpleDocTemplate(OUT, pagesize=LETTER,
                        leftMargin=0.9*inch, rightMargin=0.9*inch,
                        topMargin=0.9*inch, bottomMargin=0.9*inch,
                        title="Proposal: Delivery of NVIDIA B200 Systems to the Philippines",
                        author="Oliver Bob")

story = []
A = story.append

A(Paragraph("A Proposal to His Excellency Donald J. Trump",
            ParagraphStyle("addr", parent=body, alignment=TA_CENTER,
                           fontSize=11, spaceAfter=2)))
A(Paragraph("President of the United States of America",
            ParagraphStyle("addr2", parent=body, alignment=TA_CENTER,
                           fontSize=10, textColor=GRAY, spaceAfter=16)))
A(Paragraph("On the Delivery of NVIDIA B200 GPU Systems to the Philippines", title))
A(Paragraph("for Sophia Web &amp; AI Research — Advancing American-Led AI "
            "Innovation in Southeast Asia", subtitle))
A(HRFlowable(width="100%", thickness=1.2, color=NAVY, spaceAfter=14))

A(Paragraph("Submitted by: Oliver Bob &nbsp;|&nbsp; Principal Investigator, "
            "Sophia Web &amp; AI Research<br/>Date: ______________, 2026",
            ParagraphStyle("meta", parent=body, alignment=TA_CENTER,
                           fontSize=9.5, textColor=GRAY, spaceAfter=18)))

A(Paragraph("1. Executive Summary", h2))
A(Paragraph(
    "This proposal respectfully requests the support of the administration in "
    "facilitating the delivery and export authorization of NVIDIA B200 GPU "
    "systems to the Philippines, to be deployed exclusively for Sophia Web &amp; "
    "AI research — an independent, U.S.-aligned research program developing "
    "large-scale language models, inference-optimization kernels, and applied "
    "AI services. The requested hardware would establish one of the most "
    "capable sovereign AI research capacities in Southeast Asia, positioned "
    "squarely within the sphere of American technology, standards, and allies. "
    "No foreign adversarial entity would have access at any tier.", h2 and body))

A(Paragraph("2. Background", h2))
A(Paragraph(
    "Sophia Web &amp; AI research is led by Oliver Bob and operates an "
    "end-to-end, from-scratch AI stack: custom inference engines, hand-written "
    "CUDA kernels, speculative-decoding systems, and large-context model "
    "serving — all built and benchmarked on constrained, consumer-grade "
    "hardware. The program has demonstrated measurable engineering results "
    "(high-throughput model serving, bit-exact custom kernels, and rigorous "
    "benchmarking methodology) that rival far better-funded laboratories.", body))
A(Paragraph(
    "The Philippines is a treaty ally of the United States, hosts U.S. "
    "access agreements, and possesses a large, English-speaking, "
    "college-educated technical workforce. Yet world-class AI compute remains "
    "concentrated in a handful of wealthy nations and corporations. This "
    "proposal offers a low-cost, high-visibility opportunity to bring "
    "frontier-class compute to an American ally.", body))

A(Paragraph("3. The Ask", h2))
A(Paragraph("Specifically, the proposal requests facilitation and favorable "
            "consideration for:", body))
for t in [
    "Export authorization / expedited licensing review for NVIDIA B200 "
    "accelerator systems destined for the Philippines.",
    "Coordination with NVIDIA and authorized distributors to ensure supply "
    "access and fair allocation for the designated recipient.",
    "Recognition of the deployment as a flagship example of U.S. AI "
    "technology transfer to an allied nation under the AI Diffusion "
    "framework's allied-tier principles.",
]:
    A(Paragraph(t, bullet, bulletText="\u2022"))

A(Paragraph("4. Proposed Hardware &amp; Deployment", h2))
tbl = Table([
    ["Item", "Specification"],
    ["Primary system", "NVIDIA B200 (Blackwell) GPU system — initial allocation "
     "of 1–2 DGX B200-class nodes or HGX B200 8-GPU baseboard"],
    ["Placement", "Secure research facility in the Philippines, Philippines "
     "jurisdiction, single named academic/administrative holder"],
    ["End use", "Training and inference research for Sophia Web &amp; AI "
     "projects; open benchmarking and publication"],
    ["Compliance", "U.S. export-control compliant; end-use certification, "
     "serialized asset tracking, and audit access upon request"],
], colWidths=[1.5*inch, 4.9*inch])
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), NAVY),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 9.5),
    ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#bbbbbb")),
    ("VALIGN", (0,0), (-1,-1), "TOP"),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#eef1f7")]),
    ("TOPPADDING", (0,0), (-1,-1), 5),
    ("BOTTOMPADDING", (0,0), (-1,-1), 5),
]))
story.append(tbl)

A(Paragraph("5. Strategic Benefits", h2))
for t in [
    "<b>AI diplomacy:</b> Demonstrates that American hardware and American "
    "AI leadership elevate allied nations, not adversaries — a tangible "
    "counterweight to closed AI ecosystems.",
    "<b>Workforce development:</b> B200-class compute trains Filipino "
    "engineers and researchers on frontier systems, creating a pipeline of "
    "U.S.-friendly technical talent.",
    "<b>Verifiable research output:</b> The program commits to publishing "
    "benchmarks, model weights where appropriate, and open-source "
    "contributions, producing public goods that showcase American-derived "
    "capability.",
    "<b>Economic spillover:</b> Research-driven AI services (web platforms, "
    "local-language assistants, enterprise tools) create markets for U.S. "
    "cloud, model, and hardware ecosystems across Southeast Asia.",
]:
    A(Paragraph(t, bullet, bulletText="\u2022"))

A(Paragraph("6. Safeguards and Assurances", h2))
for t in [
    "Dedicated, single-purpose deployment; no re-export or transfer of "
    "hardware or access without written authorization.",
    "Full end-use visibility: serialized inventory, location reporting, and "
    "right-of-audit for U.S. authorities and NVIDIA.",
    "No defense, surveillance, or military applications; research charter "
    "restricts use to civilian scientific and commercial purposes.",
    "Compliance with all U.S. export control regulations (EAR) and "
    "applicable Philippine law.",
]:
    A(Paragraph(t, bullet, bulletText="\u2022"))

A(Paragraph("7. Requested Action", h2))
A(Paragraph(
    "The undersigned respectfully requests that the administration: "
    "(1) direct the relevant agencies to expedite export licensing review for "
    "B200-class systems destined for this deployment; (2) extend facilitation "
    "support with NVIDIA and authorized channel partners; and (3) designate "
    "the effort as a showcase of allied AI technology transfer under the "
    "United States' AI leadership agenda. The undersigned is prepared to "
    "present detailed technical documentation, security plans, and impact "
    "projections at the administration's convenience.", body))

A(Spacer(1, 26))
A(Paragraph("Respectfully submitted,", body))
A(Spacer(1, 22))
A(Paragraph("______________________________", body))
A(Paragraph("Oliver Bob<br/>Sophia Web &amp; AI Research<br/>"
            "oliverbob@example.com", body))

doc.build(story)
print("Wrote", OUT)
