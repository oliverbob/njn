from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/liberation/"
def F(name, size): return ImageFont.truetype(FONT_DIR + name, size)

f_title  = F("LiberationSans-Bold.ttf", 64)
f_sub    = F("LiberationSans-Italic.ttf", 32)
f_year_t = F("LiberationSans-Bold.ttf", 34)
f_subt   = F("LiberationSans-Regular.ttf", 27)
f_legend = F("LiberationSans-Regular.ttf", 30)

W, H = 1700, 2450
BG = (247, 247, 242)
img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

events = [
    ("1943",    "McCulloch-Pitts Neuron",   "First mathematical model of a brain neuron", "foundations"),
    ("1950",    "Turing Test",              "Turing asks: 'Can machines think?'",          "foundations"),
    ("1956",    "Dartmouth Conference",     "Term 'Artificial Intelligence' is coined",    "foundations"),
    ("1958",    "Perceptron",               "Frank Rosenblatt's early neural network",     "foundations"),
    ("1966",    "ELIZA Chatbot",            "First natural-language chatbot (Weizenbaum)", "early"),
    ("1969",    "Perceptrons Book",         "Minsky & Papert critique halts neural nets",  "early"),
    ("1974-80", "FIRST AI WINTER",          "Funding and interest collapse",               "winter"),
    ("1980s",   "Expert Systems",           "Commercial rule-based systems boom (XCON)",   "early"),
    ("1987",    "SECOND AI WINTER",         "Expert-system market crashes; winter again",  "winter"),
    ("1997",    "Deep Blue beats Kasparov", "AI defeats world chess champion",             "ml"),
    ("2011",    "Watson & Siri",            "Jeopardy QA; consumer voice assistants",      "ml"),
    ("2012",    "AlexNet",                  "Deep learning wins ImageNet; GPU era",        "dl"),
    ("2016",    "AlphaGo beats Lee Sedol",  "Deep RL masters the game of Go",              "dl"),
    ("2017",    "Transformer",              "'Attention Is All You Need' paper",           "dl"),
    ("2022",    "ChatGPT & Generative AI", "LLMs go mainstream; generative AI era",        "gen"),
]

colors = {
    "foundations": (31, 78, 121),  "early": (46, 117, 182),
    "winter": (139, 26, 26),      "ml": (58, 125, 68),
    "dl": (112, 48, 160),         "gen": (197, 90, 17),
}
fills = {
    "foundations": (221, 235, 247), "early": (232, 241, 250),
    "winter": (251, 228, 228),      "ml": (230, 242, 232),
    "dl": (240, 230, 249),          "gen": (253, 238, 222),
}

CX = W // 2
TOP, BOT = 250, 2130
n = len(events)
ys = [TOP + i * (BOT - TOP) // (n - 1) for i in range(n)]

# Title
d.text((CX, 90), "A Brief History of Artificial Intelligence",
       font=f_title, fill=(34, 34, 34), anchor="mm")
d.text((CX, 165), "From the mathematical neuron to generative AI",
       font=f_sub, fill=(85, 85, 85), anchor="mm")

# Spine
d.line([(CX, TOP - 40), (CX, BOT + 40)], fill=(150, 150, 150), width=7)

BOX_W, BOX_H = 620, 120
GAP = 45

# Arrows between nodes
for i in range(n - 1):
    y0, y1 = ys[i] + 26, ys[i + 1] - 26
    d.line([(CX, y0), (CX, y1)], fill=(120, 120, 120), width=5)
    d.polygon([(CX - 14, y1 - 22), (CX + 14, y1 - 22), (CX, y1 + 4)],
              fill=(120, 120, 120))

for i, (year, title, sub, cat) in enumerate(events):
    y = ys[i]
    side = 1 if i % 2 == 0 else -1
    edge_col = colors[cat]
    fill_col = fills[cat]

    # connector line from spine to box
    bx = CX + side * (GAP + BOX_W)
    d.line([(CX, y), (bx - side * BOX_W // 2, y)], fill=edge_col, width=4)

    # box
    x0, x1 = min(CX + side * GAP, bx + side * BOX_W // 2 * (1 if side>0 else 1)), 0
    box_left  = CX + side * GAP if side > 0 else bx - BOX_W // 2
    box_right = bx + BOX_W // 2 if side > 0 else CX - GAP
    d.rounded_rectangle([box_left, y - BOX_H // 2, box_right, y + BOX_H // 2],
                        radius=16, fill=fill_col, outline=edge_col, width=4)
    # node dot on spine
    r = 15
    d.ellipse([CX - r, y - r, CX + r, y + r], fill=edge_col,
              outline="white", width=4)

    d.text(((box_left + box_right) // 2, y - 22), f"{year}   {title}",
           font=f_year_t, fill=edge_col, anchor="mm")
    d.text(((box_left + box_right) // 2, y + 26), sub,
           font=f_subt, fill=(51, 51, 51), anchor="mm")

# Legend
legend = [("Foundations & early research", "foundations"),
          ("Boom, hype & setback", "early"),
          ("AI winters", "winter"),
          ("Machine learning era", "ml"),
          ("Deep learning era", "dl"),
          ("Generative AI era", "gen")]
lx, ly = 130, 2290
for j, (label, cat) in enumerate(legend):
    col, row = j % 2, j // 2
    x = lx + col * 800
    y = ly + row * 55
    d.rounded_rectangle([x, y - 14, x + 34, y + 20], radius=6,
                        fill=fills[cat], outline=colors[cat], width=3)
    d.text((x + 50, y + 3), label, font=f_legend, fill=(51, 51, 51), anchor="lm")

out = "/home/oliverbob/repo/njn/flowcharts/ai_history_flowchart.png"
img.save(out)
print("saved", out)
