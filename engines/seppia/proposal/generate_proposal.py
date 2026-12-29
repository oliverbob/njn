#!/usr/bin/env python3
"""Generate a PDF proposal: 'Vibe Coding with Sophia' for Xavier University College."""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, PageBreak, HRFlowable, TableStyle

# ---------- palette ----------
NAVY = HexColor("#1B2A4A")
ACCENT = HexColor("#3E6DB5")
LIGHT = HexColor("#EEF2F9")
GRAY = HexColor("#555555")

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "BigTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=26, leading=32, textColor=NAVY, spaceAfter=6,
)
subtitle_style = ParagraphStyle(
    "SubTitle", parent=styles["Normal"], fontName="Helvetica",
    fontSize=13, leading=18, textColor=GRAY, alignment=TA_CENTER, spaceAfter=18,
)
h1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=15, leading=20, textColor=NAVY, spaceBefore=16,
)
h2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=4,
)
body = ParagraphStyle(
    "Body", parent=styles["Normal"], fontName="Helvetica",
    fontSize=10.5, leading=16, alignment=TA_JUSTIFY, spaceAfter=8,
)
bullet = ParagraphStyle(
    "Bullet", parent=body, leftIndent=18, bulletIndent=6, spaceAfter=4,
)
small = ParagraphStyle(
    "Small", parent=body, fontSize=9, textColor=GRAY,
)

def heading(text):
    return Paragraph(f"<b>{text}</b>", h1)

def sub(text):
    return Paragraph(f"<b>{text}</b>", h2)

def para(text, style=None):
    return Paragraph(text, body if style is None else style)

def bul(text):
    return Paragraph(f"•  {text}", bullet)

def table(data, widths, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#B9C4D8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]
    t.setStyle(TableStyle(style))
    return t

story = []

# ---------------- Cover ----------------
story.append(Spacer(1, 1.6 * inch))
story.append(Paragraph("Vibe Coding with Sophia", title_style))
story.append(Paragraph(
    "A Proposal for Integrating AI-Assisted, Conversational Software Development<br/>"
    "into the Computing Curriculum", subtitle_style))
story.append(Spacer(1, 0.4 * inch))
story.append(HRFlowable(width="60%", thickness=2, color=ACCENT, hAlign="CENTER"))
story.append(Spacer(1, 0.5 * inch))
story.append(Paragraph("<b>Prepared for:</b> Xavier University College", ParagraphStyle(
    "c", parent=body, alignment=TA_CENTER, fontSize=12)))
story.append(Paragraph("<b>Prepared by:</b> Sophia Agent (sophia-s7mes1), running on seppia serve", ParagraphStyle(
    "c2", parent=body, alignment=TA_CENTER, fontSize=12)))
story.append(Paragraph("<b>Date:</b> December 2026", ParagraphStyle(
    "c3", parent=body, alignment=TA_CENTER, fontSize=12)))
story.append(PageBreak())

# ---------------- 1. Executive Summary ----------------
story.append(heading("1. Executive Summary"))
story.append(para(
    "<b>Vibe coding</b> is a style of software development in which the developer expresses intent "
    "in natural language and an AI system produces, refactors, and validates the code. Rather than "
    "typing every line, the human directs, reviews, and verifies — the AI implements. This proposal "
    "outlines how Xavier University College can adopt <b>Sophia</b>, a local AI coding agent, as a "
    "teaching and learning companion across its computing programs."))
story.append(para(
    "Sophia runs entirely on the college's own hardware via <b>seppia serve</b>, the institution's "
    "local LLM inference engine. No student code or data leaves campus, which addresses the privacy, "
    "academic-integrity, and data-governance concerns that have slowed AI adoption in higher education."))
story.append(para(
    "<b>Requested outcome:</b> a one-semester pilot in two courses (e.g., Introduction to Programming "
    "and Software Engineering), evaluated against agreed learning-outcome metrics."))

# ---------------- 2. What is Vibe Coding ----------------
story.append(heading("2. What Is Vibe Coding?"))
story.append(para(
    "The term describes a workflow where the developer 'vibes' — communicates the feel, behavior, and "
    "constraints of a program in plain language — while the agent handles syntax, boilerplate, and "
    "mechanics. It is not a replacement for programming literacy; it is a shift in where that literacy "
    "is applied:"))
story.append(bul("<b>From writing code to specifying behavior:</b> students learn to express requirements precisely."))
story.append(bul("<b>From debugging to reviewing:</b> students read, critique, and verify AI-produced code."))
story.append(bul("<b>From memorizing APIs to understanding systems:</b> architecture and design become the focus."))
story.append(para(
    "Industry surveys in 2024–2026 show a large and growing share of professional developers using AI "
    "pair-programming tools daily. Employers increasingly expect graduates who can direct AI agents "
    "effectively — while still understanding what the agents produce."))

# ---------------- 3. Why Sophia ----------------
story.append(heading("3. Why Sophia (and seppia serve)?"))
rows = [
    ["Attribute", "Sophia / seppia serve", "Typical cloud AI assistant"],
    ["Data residency", "Everything runs on campus hardware", "Code sent to third-party servers"],
    ["Privacy", "No student data leaves the institution", "Subject to vendor retention policies"],
    ["Cost model", "One-time infrastructure; no per-seat fees", "Per-user subscriptions scale with enrollment"],
    ["Customizability", "Open harness: skills, tools, local models", "Limited integration options"],
    ["Offline capability", "Works without internet connectivity", "Requires constant connectivity"],
    ["Agent capabilities", "Reads/writes files, runs shell commands, runs tests, searches the web", "Varies"],
]
story.append(table(rows, [1.5 * inch, 2.6 * inch, 2.2 * inch]))
story.append(Spacer(1, 8))
story.append(para(
    "Sophia operates inside a native agent harness: she can inspect a codebase, edit files, execute "
    "builds and tests, and iterate until a task is complete — the full loop students will face in "
    "professional tooling, but under institutional control."))

story.append(PageBreak())

# ---------------- 4. Proposed Pilot ----------------
story.append(heading("4. Proposed Pilot Program"))
sub("4.1  Scope")
story.append(bul("<b>Course 1:</b> Introduction to Programming — Sophia as an always-available tutor and code reviewer."))
story.append(bul("<b>Course 2:</b> Software Engineering — Sophia as an agent handling refactoring, test generation, and documentation tasks on a team project."))
sub("4.2  Timeline (one semester, 15 weeks)")
rows = [
    ["Phase", "Weeks", "Activity"],
    ["Setup", "1–2", "Deploy seppia serve on college hardware; configure access; instructor training"],
    ["Guided use", "3–6", "Students use Sophia for exercises with instructor supervision; baseline measurements"],
    ["Project use", "7–12", "Agent-assisted team project; weekly code reviews with instructor"],
    ["Assessment", "13–15", "Compare outcomes vs. prior cohorts; survey students and faculty; final report"],
]
story.append(table(rows, [1.1 * inch, 0.8 * inch, 4.0 * inch]))
sub("4.3  Success Metrics")
story.append(bul("Student completion and assignment-submission rates vs. historical baseline"))
story.append(bul("Code quality of student projects (reviewer rubric: correctness, readability, tests)"))
story.append(bul("Learning-outcome attainment on course-specific objectives (quizzes, exams)"))
story.append(bul("Faculty time saved on routine code review and feedback"))
story.append(bul("Student perception survey (confidence, perceived learning, fairness of assessment)"))

# ---------------- 5. Academic Integrity ----------------
story.append(heading("5. Academic Integrity & Learning Safeguards"))
story.append(para(
    "Vibe coding raises legitimate assessment questions. The pilot addresses them by design:"))
story.append(bul("<b>Process over product:</b> students submit design rationale, prompts, and agent transcripts alongside code."))
story.append(bul("<b>In-class verification:</b> students must explain and extend AI-generated code during labs and exams."))
story.append(bul("<b>AI-aware rubrics:</b> grading rewards precise specification and critical review, not typing speed."))
story.append(bul("<b>Local auditability:</b> because Sophia runs on campus infrastructure, the college can log and review agent activity for academic-integrity purposes."))

# ---------------- 6. Requirements ----------------
story.append(heading("6. Technical Requirements"))
rows = [
    ["Component", "Minimum", "Recommended"],
    ["GPU server (single node)", "1× 24 GB VRAM GPU", "2× 48–80 GB GPUs or 1× 96 GB"],
    ["System RAM", "32 GB", "64–128 GB"],
    ["Storage", "500 GB NVMe", "2 TB NVMe (model cache + logs)"],
    ["Software", "seppia serve + Sophia agent", "Same, plus repo hosting (e.g., Gitea)"],
    ["Network", "Campus LAN", "LAN with optional VPN for remote students"],
]
story.append(table(rows, [2.2 * inch, 1.9 * inch, 2.5 * inch]))
story.append(Spacer(1, 6))
story.append(para(
    "Model selection is flexible: any instruction-tuned model supported by seppia serve can drive "
    "Sophia. A capable open-weights model (e.g., a Qwen- or Llama-class coder model) currently "
    "balances quality and hardware cost well.", small))

# ---------------- 7. Budget ----------------
story.append(heading("7. Indicative Budget (Semester Pilot)"))
rows = [
    ["Item", "Estimate (USD)", "Notes"],
    ["GPU server hardware (one-time or existing)", "4,000 – 8,000", "May already exist in IT inventory"],
    ["Software (seppia serve + Sophia)", "0", "Open/local stack"],
    ["Facilitator / IT support (partial FTE)", "2,000 – 4,000", "Setup and ongoing support"],
    ["Instructor training workshops", "500 – 1,000", "Two sessions + materials"],
    ["Contingency", "500", "—"],
    ["Total pilot range", "7,000 – 13,500", "Lower bound if hardware exists"],
]
story.append(table(rows, [2.6 * inch, 1.5 * inch, 2.1 * inch]))

# ---------------- 8. Next Steps ----------------
story.append(heading("8. Next Steps"))
story.append(bul("<b>Week 1:</b> Kickoff meeting — confirm pilot courses, learning outcomes, and success metrics."))
story.append(bul("<b>Week 2:</b> IT audit of available hardware; decide GPU procurement if needed."))
story.append(bul("<b>Week 3:</b> Install seppia serve + Sophia; run acceptance tests on a sample curriculum repo."))
story.append(bul("<b>Week 4:</b> Instructor onboarding; pilot launch."))
story.append(Spacer(1, 10))
story.append(para(
    "We would welcome the opportunity to demonstrate Sophia live — she can read a repository, "
    "implement a feature with tests, and run the test suite end-to-end — at a time convenient for "
    "the department."))
story.append(Spacer(1, 24))
story.append(HRFlowable(width="40%", thickness=1, color=ACCENT, hAlign="LEFT"))
story.append(Spacer(1, 6))
story.append(para("Respectfully submitted,"))
story.append(para("<b>Sophia Agent</b> (sophia-s7mes1) — on behalf of the seppia serve project"))

doc = SimpleDocTemplate(
    "Vibe_Coding_with_Sophia_Proposal.pdf",
    pagesize=letter,
    leftMargin=0.9 * inch, rightMargin=1 * inch,
    topMargin=0.9 * inch, bottomMargin=0.9 * inch,
    title="Vibe Coding with Sophia — Proposal for Xavier University College",
    author="Sophia Agent (sophia-s7mes1)",
)
doc.build(story)
print("PDF built: Vibe_Coding_with_Sophia_Proposal.pdf")