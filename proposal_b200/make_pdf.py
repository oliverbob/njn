#!/usr/bin/env python3
"""Generate a proposal PDF addressed to President Donald J. Trump
regarding making the B-200 available in the Philippines (PH) for AI
research on natural resources."""

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable, ListFlowable, ListItem
)

OUT = "Proposal_B200_PH_AI_Natural_Resources.pdf"

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "PropTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=17, leading=22, textColor=colors.HexColor("#0B2545"),
    alignment=TA_CENTER, spaceAfter=6,
)
subtitle_style = ParagraphStyle(
    "PropSubtitle", parent=styles["Normal"], fontName="Helvetica",
    fontSize=11.5, leading=15, alignment=TA_CENTER,
    textColor=colors.HexColor("#333333"), spaceAfter=4,
)
heading_style = ParagraphStyle(
    "PropHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12.5, leading=16, textColor=colors.HexColor("#0B2545"),
    spaceBefore=14, spaceAfter=4,
)
body_style = ParagraphStyle(
    "PropBody", parent=styles["Normal"], fontName="Helvetica",
    fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=8,
)
bullet_style = ParagraphStyle(
    "PropBullet", parent=body_style, alignment=TA_JUSTIFY,
)

doc = SimpleDocTemplate(
    OUT, pagesize=letter,
    leftMargin=0.9 * inch, rightMargin=0.9 * inch,
    topMargin=0.9 * inch, bottomMargin=0.9 * inch,
    title="Proposal: Making the B-200 Available in the Philippines for AI Research on Natural Resources",
    author="Office of Research and Development Initiatives",
)

story = []

# Header
story.append(Paragraph("A PROPOSAL TO THE ADMINISTRATION OF THE", subtitle_style))
story.append(Paragraph("UNITED STATES OF AMERICA", subtitle_style))
story.append(Spacer(1, 10))
story.append(Paragraph(
    "Making the B-200 Available in the Philippines for Artificial "
    "Intelligence Research on Natural Resources", title_style))
story.append(Spacer(1, 4))
story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#0B2545")))
story.append(Spacer(1, 12))

story.append(Paragraph("<b>Submitted to:</b> President Donald J. Trump, President of the United States of America", body_style))
story.append(Paragraph("<b>Re:</b> A bilateral technology-access initiative to advance AI-driven stewardship of natural resources in the Philippines", body_style))
story.append(Spacer(1, 6))

# Salutation
story.append(Paragraph("Dear President Trump,", body_style))

# 1. Executive Summary
story.append(Paragraph("1. Executive Summary", heading_style))
story.append(Paragraph(
    "This proposal respectfully requests that the United States government facilitate "
    "access to the B-200 platform for use in the Philippines in applied artificial "
    "intelligence (AI) research focused on the nation's natural resources. The "
    "Philippines is one of the most biodiversity-rich countries on Earth, and also one "
    "of the most exposed to the effects of climate change, typhoons, deforestation, and "
    "illegal, unreported, and unregulated (IUU) fishing. By making the B-200 available "
    "to accredited Filipino research institutions under a controlled, security-reviewed "
    "framework, the United States can lead a world-class partnership that protects "
    "shared environmental interests, opens new markets for American technology, and "
    "strengthens the bilateral friendship between our two nations.", body_style))

# Study Area Map
story.append(Paragraph("2. Study Area: The Republic of the Philippines", heading_style))
story.append(Paragraph(
    "The archipelago of the Philippines - more than 7,600 islands spanning "
    "approximately 300,000 square kilometers of land and over 2 million square "
    "kilometers of exclusive economic zone - is the focus of the proposed "
    "research program. Its location at the heart of the Indo-Pacific region, "
    "together with its forests, fisheries, mineral deposits, and agricultural "
    "lands, makes it a laboratory of global importance for AI-driven natural "
    "resource management.", body_style))
story.append(Spacer(1, 6))
from reportlab.platypus import Image as RLImage
_map = RLImage("philippines_map.png", width=3.4 * inch, height=4.39 * inch)
_map.hAlign = "CENTER"
story.append(_map)
story.append(Spacer(1, 4))
story.append(Paragraph(
    "Figure 1. The Republic of the Philippines, showing the principal island "
    "groups (Luzon, the Visayas, and Mindanao) and the maritime domains "
    "relevant to the proposed research.",
    ParagraphStyle("FigCap", parent=body_style, fontSize=9,
                   textColor=colors.HexColor("#555555"), alignment=TA_CENTER)))
story.append(Spacer(1, 6))

# 2. Why This Matters
story.append(Paragraph("3. Why This Matters", heading_style))
story.append(Paragraph(
    "Natural resources in the Philippines - forests, fisheries, marine ecosystems, "
    "mineral deposits, and agricultural land - are under significant pressure. "
    "Current monitoring and management capacity is limited by outdated data systems "
    "and insufficient computing resources. AI offers a proven path to modernize this "
    "work:", body_style))
items = [
    "<b>Forest protection:</b> AI models applied to satellite imagery can detect illegal logging and mining in near real time, supporting enforcement and reforestation programs.",
    "<b>Marine security:</b> Machine learning on ocean and vessel data can help counter illegal fishing in Philippine waters, part of the broader Indo-Pacific maritime domain.",
    "<b>Disaster resilience:</b> Predictive AI can improve typhoon, landslide, and earthquake risk modeling, protecting communities and American investors alike.",
    "<b>Climate-smart agriculture:</b> AI-driven crop monitoring can secure food supplies and support farmer incomes in a key partner country.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(i, bullet_style), leftIndent=18) for i in items],
    bulletType="bullet", spaceBefore=2, spaceAfter=8))

# 3. The Proposal
story.append(Paragraph("4. The Proposal", heading_style))
story.append(Paragraph(
    "We respectfully propose that the administration authorize and support making the "
    "B-200 available in the Philippines for research purposes, structured as follows:", body_style))
items = [
    "<b>Controlled access framework:</b> The B-200 would be made available only to vetted, accredited Philippine research institutions and government agencies, under agreements supervised by United States authorities to ensure responsible and lawful use.",
    "<b>Research focus:</b> Computing capacity would be dedicated to AI research applications in natural resource management - conservation, forestry, fisheries, mining oversight, and disaster risk reduction.",
    "<b>Joint governance:</b> A bilateral oversight committee of United States and Philippine officials would review progress, compliance, and expansion of the program.",
    "<b>Technology transfer and training:</b> Filipino scientists and engineers would be trained on the platform, building a skilled workforce and long-term partnership with American firms and institutions.",
    "<b>Commercial and diplomatic returns:</b> The program would create opportunities for United States technology companies, strengthen supply chains, and reinforce the United States-Philippines mutual defense and economic alliance.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(i, bullet_style), leftIndent=18) for i in items],
    bulletType="1", spaceBefore=2, spaceAfter=8))

# 4. Benefits to the United States
story.append(Paragraph("5. Benefits to the United States", heading_style))
items = [
    "Advances American leadership in AI standards and governance by demonstrating responsible, secure deployment of advanced technology abroad.",
    "Strengthens the United States-Philippines alliance at a time when a free and open Indo-Pacific is a core strategic interest.",
    "Creates export and service opportunities for United States technology firms in one of the region's fastest-growing digital economies.",
    "Protects shared maritime and environmental assets, including fisheries and waterways that no single nation can manage alone.",
    "Delivers visible, results-oriented wins for ordinary citizens in both countries - a hallmark of effective governance.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(i, bullet_style), leftIndent=18) for i in items],
    bulletType="bullet", spaceBefore=2, spaceAfter=8))

# 5. Implementation Roadmap
story.append(Paragraph("6. Implementation Roadmap", heading_style))
items = [
    "<b>Phase 1 (Months 1-3):</b> High-level consultation between the two governments; signing of a memorandum of understanding defining scope, security requirements, and oversight.",
    "<b>Phase 2 (Months 4-9):</b> Establishment of the secured facility in the Philippines; deployment of the B-200 under the supervision of United States technical authorities; selection of initial research consortia.",
    "<b>Phase 3 (Months 10-24):</b> Operation of the first research programs in forestry, fisheries, and disaster resilience; annual joint reviews; publication of open scientific results where appropriate.",
    "<b>Phase 4 (Year 2 and beyond):</b> Evaluation and expansion; integration with regional research networks across Southeast Asia.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(i, bullet_style), leftIndent=18) for i in items],
    bulletType="bullet", spaceBefore=2, spaceAfter=8))

# 6. Conclusion
story.append(Paragraph("7. Conclusion", heading_style))
story.append(Paragraph(
    "Mr. President, this proposal is simple in concept and great in outcome: place "
    "advanced American technology in the hands of dedicated Filipino scientists, "
    "under American oversight, to protect one of the planet's most precious natural "
    "heritages. It is good for the environment, good for security, and good for the "
    "enduring friendship between the United States and the Philippines. We would be "
    "honored to present a detailed technical and legal annex at your convenience.", body_style))
story.append(Spacer(1, 18))
story.append(Paragraph("Respectfully yours,", body_style))
story.append(Spacer(1, 26))
story.append(Paragraph("_____________________________", body_style))
story.append(Paragraph("[Name and Title of Proponent]", body_style))
story.append(Paragraph("[Organization / Institution]", body_style))
story.append(Paragraph("[Date]", body_style))

doc.build(story)
print("Wrote", OUT)
