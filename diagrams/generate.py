# diagrams/generate.py
# Run  : python diagrams/generate.py
# Needs: matplotlib only (no API key)
# Writes: diagrams/lcel_chain.png, diagrams/rag_pipeline.png

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))

BG    = "#0F172A"
CARD  = "#1E293B"
BLUE  = "#38BDF8"
GREEN = "#22C55E"
AMBER = "#F59E0B"
PURP  = "#A855F7"
TEAL  = "#14B8A6"
GRAY  = "#64748B"
TEXT  = "#E2E8F0"
DGRAY = "#334155"


def rounded_box(ax, x, y, w, h, color, label, sublabel="", fontsize=10):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.15",
        linewidth=1.5,
        edgecolor=color,
        facecolor=color + "22",
        zorder=3,
    )
    ax.add_patch(patch)
    ty = y + h * (0.62 if sublabel else 0.5)
    ax.text(x + w / 2, ty, label,
            fontsize=fontsize, color=color, ha="center", va="center",
            fontweight="bold", zorder=4)
    if sublabel:
        ax.text(x + w / 2, y + h * 0.28, sublabel,
                fontsize=fontsize - 2, color=GRAY, ha="center", va="center", zorder=4)


def arrow(ax, x1, y1, x2, y2, color=GRAY, label=""):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
        zorder=5,
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.12, label,
                fontsize=7.5, color=color, ha="center", va="center", zorder=6)


# ── Diagram 1: LCEL Chain ────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(13, 4.2))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 13)
ax.set_ylim(0, 4.2)
ax.axis("off")

ax.text(6.5, 3.85, "LangChain Expression Language (LCEL)",
        fontsize=13, color=BLUE, ha="center", fontweight="bold")
ax.text(6.5, 3.5, "chain = prompt | llm | output_parser",
        fontsize=10, color=GRAY, ha="center", fontfamily="monospace")

boxes = [
    (0.25, 1.2, 2.1, 1.3, TEAL,   "Input",         "{'concept': '...'}"),
    (2.75, 1.2, 2.1, 1.3, BLUE,   "Prompt Template","ChatPromptTemplate"),
    (5.25, 1.2, 2.1, 1.3, PURP,   "LLM",           "ChatOpenAI"),
    (7.75, 1.2, 2.1, 1.3, GREEN,  "Output Parser",  "StrOutputParser"),
    (10.25,1.2, 2.5, 1.3, AMBER,  "Output",         "str / dict / obj"),
]

for x, y, w, h, c, lbl, sub in boxes:
    rounded_box(ax, x, y, w, h, c, lbl, sub, fontsize=9.5)

for i in range(len(boxes) - 1):
    x1 = boxes[i][0] + boxes[i][2]
    y1 = boxes[i][1] + boxes[i][3] / 2
    x2 = boxes[i + 1][0]
    y2 = boxes[i + 1][1] + boxes[i + 1][3] / 2
    arrow(ax, x1, y1, x2, y2)

ax.text(
    6.5, 0.55,
    "Every step is a Runnable.  All chains support  "
    ".invoke()  .stream()  .batch()  .ainvoke()",
    fontsize=8.5, color=GRAY, ha="center",
)

plt.tight_layout(pad=0.3)
out1 = os.path.join(OUT, "lcel_chain.png")
plt.savefig(out1, dpi=150, bbox_inches="tight", facecolor=BG, edgecolor="none")
plt.close()
print(f"wrote {out1}")


# ── Diagram 2: RAG Pipeline ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(14, 7.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.5)
ax.axis("off")

ax.text(7, 7.1, "RAG Pipeline Architecture",
        fontsize=14, color=BLUE, ha="center", fontweight="bold")

# Phase labels
ax.text(3.4, 6.6, "INDEXING  (offline, runs once)",
        fontsize=9, color=AMBER, ha="center")
ax.text(9.2, 6.6, "QUERY  (online, per request)",
        fontsize=9, color=BLUE, ha="center")

# Vertical divider
ax.plot([6.8, 6.8], [0.3, 6.4], color=DGRAY, linewidth=1, linestyle="--", zorder=2)

# Indexing chain
idx = [
    (0.2,  4.6, 1.9, 1.1, AMBER, "Documents",  "raw files"),
    (2.3,  4.6, 1.9, 1.1, AMBER, "Splitter",   "RecursiveChar"),
    (4.4,  4.6, 1.9, 1.1, AMBER, "Embeddings", "text-embed-3"),
    (4.4,  3.0, 1.9, 1.1, AMBER, "FAISS",      "vector index"),
]

for x, y, w, h, c, l, s in idx:
    rounded_box(ax, x, y, w, h, c, l, s, fontsize=9)

# Indexing arrows
arrow(ax, 2.1,  5.15, 2.3,  5.15)
arrow(ax, 4.2,  5.15, 4.4,  5.15)
arrow(ax, 5.35, 4.6,  5.35, 4.1)  # embeddings -> FAISS

# Query chain
qry = [
    (7.1,  4.6, 1.9, 1.1, BLUE,  "User Query",  "string"),
    (9.2,  4.6, 1.9, 1.1, BLUE,  "Retriever",   "top-k MMR"),
    (11.3, 4.6, 1.9, 1.1, BLUE,  "Prompt",      "context+query"),
    (11.3, 3.0, 1.9, 1.1, PURP,  "LLM",         "gpt-4o-mini"),
    (11.3, 1.4, 1.9, 1.1, GREEN, "Answer",       "grounded text"),
]

for x, y, w, h, c, l, s in qry:
    rounded_box(ax, x, y, w, h, c, l, s, fontsize=9)

# Query arrows
arrow(ax, 9.0,  5.15, 9.2,  5.15)
arrow(ax, 11.1, 5.15, 11.3, 5.15)
arrow(ax, 12.25,4.6,  12.25,4.1)   # prompt -> LLM
arrow(ax, 12.25,3.0,  12.25,2.5)   # LLM -> answer

# FAISS -> Retriever (the lookup)
ax.annotate(
    "", xy=(9.2, 5.15), xytext=(6.3, 3.55),
    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3,
                    connectionstyle="arc3,rad=-0.25"),
    zorder=5,
)
ax.text(7.4, 4.0, "lookup", fontsize=7.5, color=AMBER, ha="center")

# Query also feeds into prompt directly (pass-through)
ax.annotate(
    "", xy=(11.3, 5.15), xytext=(9.05, 5.15),
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
    zorder=5,
)

# Evaluation box
eval_box = FancyBboxPatch(
    (0.2, 0.25), 13.6, 0.9,
    boxstyle="round,pad=0,rounding_size=0.12",
    linewidth=1.2, edgecolor=DGRAY, facecolor=DGRAY + "55", zorder=2,
)
ax.add_patch(eval_box)
ax.text(
    7, 0.7,
    "Evaluate with RAGAS:  "
    "Faithfulness   |   Answer Relevance   |   Context Recall   |   Context Precision",
    fontsize=8.5, color=GRAY, ha="center", va="center",
)

plt.tight_layout(pad=0.3)
out2 = os.path.join(OUT, "rag_pipeline.png")
plt.savefig(out2, dpi=150, bbox_inches="tight", facecolor=BG, edgecolor="none")
plt.close()
print(f"wrote {out2}")
