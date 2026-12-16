"""Generate the system-architecture diagram used in the course report (Section 5).

Reproduces web_project/figures/arch_01_system_architecture.png.

    cd web_project/backend && uv run python scripts/make_architecture_diagram.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "figures" / "arch_01_system_architecture.png"

# palette
BLUE, BLUE_FC = "#2F5D8A", "#ECF3FA"
ORANGE, ORANGE_FC = "#B9661F", "#FDF3E7"
GREEN, GREEN_FC = "#2F6E4E", "#EAF4EE"
GRAY, GRAY_FC = "#5B6470", "#F4F5F7"
DARK = "#1F2933"
SOFT = "#4B5563"


def box(ax, x, y, w, h, fc, ec, lw=1.3, r=0.8, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=SOFT, lw=1.3, style="-|>", rad=0.0, z=4, ls="-"):
    a = FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=11, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=z, linestyle=ls,
        shrinkA=1.5, shrinkB=1.5,
    )
    ax.add_patch(a)


def main() -> None:
    fig = plt.figure(figsize=(13.4, 8.3), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # ------------------------------------------------------------------ title
    ax.text(2.2, 60.6, "FunRec — system architecture: offline training pipeline feeding an online recommendation service",
            fontsize=12.6, fontweight="bold", color=DARK, va="center")
    ax.text(2.2, 58.6,
            "Two-stage deep recommender (YouTubeDNN retrieval + DeepFM ranking) served by FastAPI, with PostgreSQL / Redis / Elasticsearch behind an NGINX-fronted Vue 3 SPA",
            fontsize=7.6, color=SOFT, va="center")

    # ================================================================ ONLINE ==
    ax.text(2.2, 55.3, "ONLINE SERVING PATH", fontsize=8.2, fontweight="bold", color=BLUE, va="center")
    ax.plot([2.2, 97.8], [54.2, 54.2], color="#C9D5E3", lw=0.8, zorder=1)

    # client
    box(ax, 2.2, 38.2, 17.6, 14.2, BLUE_FC, BLUE)
    ax.text(11.0, 50.6, "Client · web browser", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLUE)
    ax.text(11.0, 48.4, "Vue 3 SPA  ·  Vite  ·  Tailwind", ha="center", va="center", fontsize=6.9, color=DARK)
    ax.text(11.0, 46.6, "Pinia store · Vue Router · Axios", ha="center", va="center", fontsize=6.9, color=SOFT)
    for i, lab in enumerate(["Home / For-You feed", "Movie detail + rating", "Instant search", "Profile & sign-in"]):
        ax.text(4.0, 44.3 - i * 1.65, "•", fontsize=7.0, color=BLUE, va="center")
        ax.text(5.0, 44.3 - i * 1.65, lab, fontsize=6.7, color=DARK, va="center")

    # nginx
    box(ax, 23.4, 41.4, 12.6, 7.8, "#FFFFFF", "#6B7C93")
    ax.text(29.7, 47.2, "NGINX :3000", ha="center", va="center", fontsize=8.3, fontweight="bold", color=DARK)
    ax.text(29.7, 45.3, "built Vue bundle", ha="center", va="center", fontsize=6.6, color=SOFT)
    ax.text(29.7, 43.6, "reverse proxy  /api/*", ha="center", va="center", fontsize=6.6, color=SOFT)

    # backend container
    box(ax, 39.8, 30.6, 38.6, 22.0, "#FBFCFE", BLUE, lw=1.6, r=1.0)
    ax.text(40.9, 51.3, "FastAPI backend  ·  Uvicorn :8000", fontsize=8.8, fontweight="bold", color=BLUE, va="center")
    ax.text(77.4, 51.3, "REST API + pipeline", fontsize=6.4, color=SOFT, va="center", ha="right")

    # api chips
    chips = ["Auth / JWT", "Movies", "Ratings", "Search", "Recommend"]
    cw, gap, cx0 = 6.5, 0.55, 40.9
    for i, c in enumerate(chips):
        x = cx0 + i * (cw + gap)
        fc = "#FFFFFF" if i < 4 else BLUE_FC
        ec = "#9FB3C8" if i < 4 else BLUE
        box(ax, x, 47.0, cw, 2.7, fc, ec, lw=0.9, r=0.5, z=3)
        ax.text(x + cw / 2, 48.35, c, ha="center", va="center", fontsize=6.4,
                color=DARK if i < 4 else BLUE, fontweight="bold" if i == 4 else "normal")

    ax.text(40.9, 44.9, "Online recommendation pipeline  (POST /api/recommendations/recommend  ·  top_k, recall_k)",
            fontsize=6.8, fontweight="bold", color=DARK, va="center")

    # pipeline stages
    stages = [
        ("Cold-start\ndetector", "interactions < 5\n→ preference path"),
        ("Multi-channel\nrecall", "preference · YouTubeDNN\nI2I · trending  → 100"),
        ("DeepFM\nranking", "CTR score on 9 field\nembeddings → top 20"),
        ("Dispersion\nreranking", "genre / decade\nspread, then assemble"),
    ]
    widths = [7.9, 10.0, 8.6, 8.6]
    sx = 40.9
    sy, sh = 32.4, 10.6
    centers = []
    for i, ((t1, t2), w) in enumerate(zip(stages, widths)):
        box(ax, sx, sy, w, sh, BLUE_FC if i != 2 else "#DCE9F7", BLUE, lw=1.0, r=0.6, z=3)
        ax.text(sx + w / 2, sy + sh - 1.75, t1, ha="center", va="center", fontsize=6.8,
                fontweight="bold", color=BLUE, linespacing=1.05)
        ax.text(sx + w / 2, sy + 2.6, t2, ha="center", va="center", fontsize=5.7,
                color=SOFT, linespacing=1.25)
        centers.append((sx, sx + w))
        if i < len(stages) - 1:
            arrow(ax, (sx + w + 0.12, sy + sh / 2), (sx + w + 1.05, sy + sh / 2), color=BLUE, lw=1.1)
        sx += w + 1.2

    # stores
    stores = [
        ("PostgreSQL 15", "users · movies · ratings\npeople · genres", 47.6),
        ("Redis 7", "user:{id}:profile / history\nfrequent_genres · UCB stats", 39.4),
        ("Elasticsearch 9.2", "movie search & suggest index\n(title, genre, synopsis)", 31.2),
    ]
    for name, sub, y in stores:
        box(ax, 81.6, y, 16.2, 7.2, GREEN_FC, GREEN, lw=1.1)
        ax.text(83.0, y + 5.3, name, fontsize=7.6, fontweight="bold", color=GREEN, va="center")
        ax.text(83.0, y + 2.6, sub, fontsize=5.9, color=SOFT, va="center", linespacing=1.3)
    ax.text(89.7, 56.0, "DATA STORES", fontsize=7.4, fontweight="bold", color=GREEN, ha="center", va="center")

    # online arrows
    arrow(ax, (19.9, 47.0), (23.3, 46.2), color=DARK, lw=1.4)
    ax.text(21.55, 48.2, "HTTPS", fontsize=5.8, color=SOFT, ha="center")
    arrow(ax, (36.1, 45.6), (39.7, 45.6), color=DARK, lw=1.4)
    ax.text(37.9, 46.8, "JSON", fontsize=5.8, color=SOFT, ha="center")
    # backend -> stores
    arrow(ax, (78.5, 48.2), (81.5, 50.6), color=GREEN, lw=1.2)
    arrow(ax, (78.5, 42.4), (81.5, 42.9), color=GREEN, lw=1.2)
    ax.text(79.9, 46.4, "SQL", fontsize=5.6, color=GREEN, ha="center")
    ax.text(79.9, 43.6, "cache", fontsize=5.6, color=GREEN, ha="center")
    arrow(ax, (78.5, 36.2), (81.5, 34.6), color=GREEN, lw=1.2)
    ax.text(80.0, 37.6, "query", fontsize=5.6, color=GREEN, ha="center")

    # =============================================================== OFFLINE ==
    ax.text(2.2, 27.3, "OFFLINE TRAINING & DEPLOYMENT PATH", fontsize=8.2, fontweight="bold", color=ORANGE, va="center")
    ax.plot([2.2, 97.8], [26.3, 26.3], color="#E8D5BE", lw=0.8, zorder=1)
    ax.text(97.8, 24.6, "batch · make run-offline-pipeline", fontsize=6.6, color=ORANGE, ha="right", va="center", style="italic")

    # raw data
    box(ax, 2.2, 9.6, 15.0, 13.4, GRAY_FC, GRAY)
    ax.text(9.7, 21.0, "Raw dataset", ha="center", va="center", fontsize=8.2, fontweight="bold", color=DARK)
    ax.text(3.6, 18.9, "MovieLens-1M + IMDb metadata", fontsize=6.3, color=DARK, va="center")
    ax.text(3.6, 17.0, "movies.pkl · ratings.pkl", fontsize=6.3, color=SOFT, va="center")
    ax.text(3.6, 15.4, "users.pkl", fontsize=6.3, color=SOFT, va="center")
    ax.text(3.6, 13.0, "1,000,209 ratings", fontsize=6.3, color=DARK, va="center", fontweight="bold")
    ax.text(3.6, 11.3, "6,040 users · 3,883 movies", fontsize=6.3, color=DARK, va="center")

    # offline pipeline container
    box(ax, 20.0, 4.3, 39.6, 20.2, "#FFFDFA", ORANGE, lw=1.5, r=1.0)
    ax.text(21.0, 23.2, "Offline pipeline  (backend/offline/)", fontsize=8.3, fontweight="bold", color=ORANGE, va="center")

    ax.text(21.0, 20.8, "Retrieval track", fontsize=6.4, fontweight="bold", color=SOFT, va="center")
    ax.text(42.4, 20.8, "Ranking track", fontsize=6.4, fontweight="bold", color=SOFT, va="center")

    def step(x, y, title, body):
        box(ax, x, y, 16.4, 6.2, ORANGE_FC, ORANGE, lw=1.0, r=0.6, z=3)
        ax.text(x + 0.7, y + 4.85, title, fontsize=6.8, fontweight="bold", color=ORANGE, va="center")
        ax.text(x + 0.7, y + 2.25, body, fontsize=5.55, color=SOFT, va="center", linespacing=1.3)

    step(21.0, 13.2, "1 · Retrieval preprocessing",
         "time-ordered sequences, L = 10\nvocab encoding (0 = pad / unknown)\nleave-one-out test per user")
    step(21.0, 5.8, "3 · Ranking preprocessing",
         "label: rating ≥ user mean − 1\nnegatives: 1 hard (exposed, not\nclicked) + 2 random per positive\n80 / 20 chronological split")
    step(42.4, 13.2, "2 · Train YouTubeDNN",
         "user tower + item tower, emb 16\nDNN [64, 32], L2-normalised\nsampled softmax · 20 negatives\nAdam 1e-3 · batch 128 · 3 epochs")
    step(42.4, 5.8, "4 · Train DeepFM",
         "9 sparse fields → 16-d each\nFM (1st + 2nd order) + DNN [128,\n64, 32] · BCE · Adam 1e-3\nbatch 128 · 3 epochs")

    # arrows inside pipeline: raw -> steps; step1 -> step2 ; step3 -> step4
    arrow(ax, (17.3, 16.3), (20.9, 16.3), color=ORANGE, lw=1.2)
    arrow(ax, (37.5, 16.3), (42.3, 16.3), color=ORANGE, lw=1.2)
    arrow(ax, (37.5, 8.9), (42.3, 8.9), color=ORANGE, lw=1.2)

    # artifacts
    box(ax, 64.2, 6.4, 15.6, 17.0, ORANGE_FC, ORANGE, lw=1.2)
    ax.text(72.0, 21.7, "deployed_models/", ha="center", va="center", fontsize=7.8, fontweight="bold", color=ORANGE)
    ax.text(72.0, 20.0, "(shared volume)", ha="center", va="center", fontsize=6.1, color=SOFT)
    lines = [
        "model/user_recall/v1/  SavedModel",
        "model/ranking/v1/  DeepFM SavedModel",
        "item_embeddings.npy · movie_ids.npy",
        "vocab_dict.pkl · feature_dict.pkl",
        "active.json  (version pointer)",
    ]
    for i, s in enumerate(lines):
        ax.text(65.5, 17.9 - i * 1.9, "•", fontsize=6.2, color=ORANGE, va="center")
        ax.text(66.4, 17.9 - i * 1.9, s, fontsize=6.0, color=DARK, va="center")

    arrow(ax, (60.0, 15.0), (64.1, 15.0), color=ORANGE, lw=1.3)
    ax.text(62.05, 16.4, "export", fontsize=5.8, color=ORANGE, ha="center")

    # ingestion
    box(ax, 83.0, 6.4, 14.8, 17.0, GREEN_FC, GREEN, lw=1.2)
    ax.text(90.4, 21.6, "Data & feature loading", ha="center", va="center", fontsize=7.5, fontweight="bold", color=GREEN)
    ing = [
        "ingest_data_to_database.py",
        "  → PostgreSQL (tables, ratings)",
        "index_movies_elasticsearch.py",
        "  → Elasticsearch (search index)",
        "redis_ingest.py",
        "  → Redis: profile, history, UCB",
    ]
    for i, s in enumerate(ing):
        ax.text(84.2, 19.3 - i * 2.05, s, fontsize=5.7, color=DARK if not s.startswith("  ") else SOFT, va="center")

    # artifacts -> backend (startup load)
    arrow(ax, (76.0, 23.4), (73.5, 30.4), color=ORANGE, lw=1.4, rad=-0.15)
    ax.text(74.6, 28.5, "loaded at startup\n(SavedModel + embeddings)", fontsize=5.7, color=ORANGE, ha="right", va="bottom", linespacing=1.3)
    # ingestion -> stores
    arrow(ax, (90.4, 23.5), (90.4, 31.0), color=GREEN, lw=1.3)
    ax.text(91.1, 27.0, "bulk write", fontsize=5.7, color=GREEN, ha="left", va="center", rotation=90)

    # raw -> ingestion routed along the bottom
    ax.plot([9.7, 9.7, 90.4], [9.5, 2.2, 2.2], color=SOFT, lw=0.9, ls=(0, (3, 2)), zorder=3)
    arrow(ax, (90.4, 2.6), (90.4, 6.3), color=SOFT, lw=0.9, ls=(0, (3, 2)))
    ax.text(80.0, 1.15, "raw pickles are also read by the ingestion scripts", fontsize=5.7, color=SOFT, ha="center", va="center")

    # legend
    lx, ly = 2.2, 0.2
    ax.plot([lx, lx + 2.2], [ly + 0.45, ly + 0.45], color=DARK, lw=1.3)
    ax.text(lx + 2.7, ly + 0.45, "online request path", fontsize=6.1, color=SOFT, va="center")
    ax.plot([lx + 16.5, lx + 18.7], [ly + 0.45, ly + 0.45], color=ORANGE, lw=1.3)
    ax.text(lx + 19.2, ly + 0.45, "offline batch path", fontsize=6.1, color=SOFT, va="center")
    ax.plot([lx + 32.0, lx + 34.2], [ly + 0.45, ly + 0.45], color=GREEN, lw=1.3)
    ax.text(lx + 34.7, ly + 0.45, "storage read / write", fontsize=6.1, color=SOFT, va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
