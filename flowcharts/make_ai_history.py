import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# (year, title, subtitle, category)
events = [
    ("1943", "McCulloch-Pitts Neuron", "First mathematical model of a brain neuron", "foundations"),
    ("1950", "Turing Test", "Turing asks: 'Can machines think?'", "foundations"),
    ("1956", "Dartmouth Conference", "Term 'Artificial Intelligence' is coined", "foundations"),
    ("1958", "Perceptron", "Frank Rosenblatt's early neural network", "foundations"),
    ("1966", "ELIZA Chatbot", "First natural-language chatbot (Weizenbaum)", "early"),
    ("1969", "Perceptrons Book", "Minsky & Papert critique halts neural net funding", "early"),
    ("1974-80", "FIRST AI WINTER", "Funding and interest collapse", "winter"),
    ("1980s", "Expert Systems", "Commercial rule-based systems boom (XCON etc.)", "early"),
    ("1987", "SECOND AI WINTER", "Expert-system market crashes; winter again", "winter"),
    ("1997", "Deep Blue defeats Kasparov", "AI beats world chess champion", "ml"),
    ("2011", "Watson & Siri", "Jeopardy-winning QA; consumer voice assistants", "ml"),
    ("2012", "AlexNet", "Deep learning wins ImageNet; GPU era begins", "dl"),
    ("2016", "AlphaGo beats Lee Sedol", "Deep RL masters the game of Go", "dl"),
    ("2017", "Transformer", "'Attention Is All You Need' paper", "dl"),
    ("2022", "ChatGpt & Generative AI", "LLMs go mainstream; generative AI era", "gen"),
]

colors = {
    "foundations": "#1f4e79",
    "early":       "#2e75b6",
    "winter":      "#8b1a1a",
    "ml":          "#3a7d44",
    "dl":          "#7030a0",
    "gen":         "#c55a11",
}
fills = {
    "foundations": "#ddebf7",
    "early":       "#e8f1fa",
    "winter":      "#fbe4e4",
    "ml":          "#e6f2e8",
    "dl":          "#f0e6f9",
    "gen":         "#fdeede",
}

fig, ax = plt.subplots(figsize=(11, 15))
ax.set_xlim(0, 10)
ax.set_ylim(0, 15)
ax.axis("off")
fig.patch.set_facecolor("#f7f7f2")

# Title
ax.text(5, 14.6, "A Brief History of Artificial Intelligence",
        ha="center", va="center", fontsize=22, fontweight="bold", color="#222")
ax.text(5, 14.15, "From the mathematical neuron to generative AI",
        ha="center", va="center", fontsize=12, style="italic", color="#555")

n = len(events)
top, bottom = 13.6, 0.55
ys = [top - i * (top - bottom) / (n - 1) for i in range(n)]

# Central spine
ax.plot([5, 5], [top - 0.25, bottom + 0.35], color="#999", lw=3, zorder=1,
        solid_capstyle="round")

box_w, box_h = 3.55, 0.86
prev_arrow = None
for i, (year, title, sub, cat) in enumerate(events):
    y = ys[i]
    side = 1 if i % 2 == 0 else -1          # even -> right, odd -> left
    cx = 5 + side * (0.35 + box_w / 2)
    # node on spine
    ax.plot(5, y, "o", ms=11, color=colors[cat], zorder=3,
            mec="white", mew=1.5)
    # box
    box = FancyBboxPatch((cx - box_w/2, y - box_h/2), box_w, box_h,
                         boxstyle="round,pad=0.06,rounding_size=0.12",
                         linewidth=2, edgecolor=colors[cat],
                         facecolor=fills[cat], zorder=2)
    ax.add_patch(box)
    ax.text(cx, y + 0.20, f"{year}  {title}", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=colors[cat], zorder=4)
    ax.text(cx, y - 0.17, sub, ha="center", va="center", fontsize=8.6,
            color="#333", zorder=4, wrap=True)
    # connector line from spine to box
    ax.plot([5, cx - side*box_w/2], [y, y], color=colors[cat], lw=1.5,
            zorder=1)
    # arrow from this node to next node along spine
    if i < n - 1:
        arr = FancyArrowPatch((5, y - 0.14), (5, ys[i+1] + 0.14),
                              arrowstyle="-|>", mutation_scale=16,
                              color="#777", lw=1.8, zorder=1)
        ax.add_patch(arr)

# Legend
legend_items = [
    ("foundations", "Foundations & early research"),
    ("early", "Boom, hype & setback"),
    ("winter", "AI winters"),
    ("ml", "Machine learning era"),
    ("dl", "Deep learning era"),
    ("gen", "Generative AI era"),
]
lx = 0.35
for j, (cat, label) in enumerate(legend_items):
    yy = 1.55 - (j // 2) * 0.0 + 0
for col, (cat, label) in enumerate(legend_items):
    x = 0.5 + (col % 2) * 4.9
    y = 1.35 - (col // 2) * 0.42
    ax.add_patch(FancyBboxPatch((x, y-0.14), 0.28, 0.28,
                 boxstyle="round,pad=0.02", facecolor=fills[cat],
                 edgecolor=colors[cat], lw=1.5))
    ax.text(x + 0.45, y, label, fontsize=9.5, va="center", color="#333")

plt.tight_layout()
out = "/home/oliverbob/repo/njn/flowcharts/ai_history_flowchart.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
print("saved", out)
