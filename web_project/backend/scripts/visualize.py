#!/usr/bin/env python3
"""
数据可视化脚本 —— 为课程 Project 的 "Data Visualization" 章节生成配图

对应报告模板 Data Visualization 的三小节，输出三类图：

  data_*     Data visualization for the data
             data_01_rating_distribution.png      评分分布 / 每电影平均分分布
             data_02_user_activity_longtail.png   用户活跃度长尾（log-log）
             data_03_genre_distribution.png       电影类型分布
             data_04_release_year.png             上映年份分布
             data_05_sequence_length.png          用户交互数 / 10-item 输入窗口的历史覆盖率

  model_*    Data visualization for the model
             model_01_youtubednn_architecture.png YoutubeDNN 双塔结构图
             model_02_deepfm_architecture.png     DeepFM 结构图
             model_03_model_capacity.png          参数量构成 + 特征词表大小

  results_*  Data visualization for the results
             results_01_retrieval_metrics.png     YoutubeDNN vs 热门基线：HR@K / NDCG@K
             results_02_deepfm_ranking.png        DeepFM 预测分数分布 + AUC/gAUC/Acc
             results_03_retrieval_by_activity.png 按用户活跃度分层的 HR@10 / NDCG@10
             results_04_recommendation_examples.png 两个样例用户的 Top-8 推荐（召回→DeepFM 精排）

同时输出 metrics.json（离线评估指标，报告表格可直接引用）。

说明：
  - 评估用**已部署的模型**（deployed_models）在测试集上重算，不重新训练。
  - 召回评估沿用 offline/feature/preprocess_retrieval.py 的留一法协议：
    每个用户按时间排序，最后一个交互为目标物品，历史 = 该用户最早的 10 个交互
    （与预处理时 add_padding 的截断方式一致），全量物品余弦相似度排序。
  - 精排评估直接用 ranking_train_eval_sample.pkl 中的 test 集（467,712 条）。

用法：
    cd web_project/backend
    uv run python scripts/visualize.py                # 生成全部
    uv run python scripts/visualize.py --only data    # 只生成 data 类
    uv run python scripts/visualize.py --only model
    uv run python scripts/visualize.py --only results
    uv run python scripts/visualize.py --out-dir ../figures
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

try:
    from dotenv import load_dotenv

    BACKEND_DIR = Path(__file__).resolve().parents[1]
    load_dotenv(BACKEND_DIR.parent / ".env")
except Exception:  # pragma: no cover
    BACKEND_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = Path(os.getenv("FUNREC_RAW_DATA_PATH", str(Path.home() / "Downloads/funrec-movielens-1m"))).expanduser()
PROCESSED_DIR = (
    Path(os.getenv("FUNREC_PROCESSED_DATA_PATH", str(Path.home() / "Downloads/funrec-movielens-1m-processed"))).expanduser()
    / "web_project"
)
DEPLOY_DIR = Path(os.getenv("MODEL_DEPLOY_DIR", str(PROCESSED_DIR / "deployed_models"))).expanduser()
if not DEPLOY_DIR.exists():  # docker 默认路径在本地不存在时回退
    DEPLOY_DIR = PROCESSED_DIR / "deployed_models"

# ---------------------------------------------------------------- 风格与调色板

C = {
    "blue": "#3B6FB6",
    "orange": "#E08A3C",
    "green": "#4E9A5C",
    "red": "#C0504D",
    "purple": "#8C6BB1",
    "teal": "#3F9C9C",
    "gray": "#9A9A9A",
    "dark": "#2F3B52",
}
GENRE_COLORS = ["#3B6FB6", "#E08A3C", "#4E9A5C", "#C0504D", "#8C6BB1", "#3F9C9C", "#B8860B", "#D37295"]
K_LIST = (5, 10, 20, 50)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": False,
        }
    )


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ---------------------------------------------------------------- 数据加载

_cache: dict = {}


def load_raw():
    """加载原始 MovieLens-1M（含 IMDb 元数据）pickle。"""
    if "raw" not in _cache:
        movies = pd.read_pickle(RAW_DIR / "movies.pkl")
        ratings = pd.read_pickle(RAW_DIR / "ratings.pkl")
        users = pd.read_pickle(RAW_DIR / "users.pkl")
        _cache["raw"] = (movies, ratings, users)
    return _cache["raw"]


# ---------------------------------------------------------------- Data figures


def fig_data_rating_distribution(out: Path) -> None:
    movies, ratings, users = load_raw()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    vc = ratings["rating"].value_counts().sort_index()
    bars = axes[0].bar([f"{v:.0f}" for v in vc.index], vc.values, color=C["blue"], width=0.62)
    for b, v in zip(bars, vc.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v / len(ratings) * 100:.1f}%",
                     ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, vc.max() * 1.16)
    axes[0].set_xlabel("Rating value (1-5 stars, stored on a 2-10 scale)")
    axes[0].set_ylabel("Number of ratings")
    axes[0].set_title("Rating value distribution")

    movie_avg = ratings.groupby("movie_id")["rating"].mean()
    axes[1].hist(movie_avg.values, bins=30, color=C["orange"], edgecolor="white")
    gmean = ratings["rating"].mean()
    axes[1].axvline(gmean, color=C["red"], ls="--", lw=1.5, label=f"Global mean = {gmean:.2f}")
    axes[1].set_xlabel("Average rating per movie (2-10 scale)")
    axes[1].set_ylabel("Number of movies")
    axes[1].set_title("Per-movie average rating")
    axes[1].legend(loc="upper left")

    fig.suptitle(
        f"Data · MovieLens-1M: {len(ratings):,} ratings · {users.shape[0]:,} users · {movies.shape[0]:,} movies",
        fontsize=13, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    _save(fig, out / "data_01_rating_distribution.png")


def fig_data_user_activity(out: Path) -> None:
    _, ratings, _ = load_raw()
    cnt = ratings.groupby("user_id").size().sort_values(ascending=False).values
    n = len(cnt)
    rank = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.loglog(rank, cnt, color=C["blue"], lw=1.8)
    ax.fill_between(rank, cnt, 20, color=C["blue"], alpha=0.10, linewidth=0)

    top10 = max(int(0.10 * n), 1)
    share_top10 = cnt[:top10].sum() / cnt.sum() * 100
    share_bottom50 = cnt[int(0.5 * n):].sum() / cnt.sum() * 100
    ax.axvline(top10, color=C["red"], ls="--", lw=1.2)
    ax.annotate(
        f"Top 10% users ({top10:,}) → {share_top10:.1f}% of all ratings",
        xy=(top10, cnt[top10 - 1]), xytext=(top10 * 2.2, cnt[0] * 0.42),
        fontsize=9.5, color=C["red"],
        arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0),
    )
    ax.annotate(
        f"Bottom 50% users → only {share_bottom50:.1f}% of ratings",
        xy=(n * 0.75, cnt[int(n * 0.75)]), xytext=(n * 0.10, 26),
        fontsize=9.5, color=C["dark"],
        arrowprops=dict(arrowstyle="->", color=C["dark"], lw=1.0),
    )
    ax.text(1.5, cnt.max() * 1.10, f"max = {cnt.max():,} ratings/user\nmedian = {int(np.median(cnt))} · min = {cnt.min()}",
            fontsize=9, color=C["dark"], va="bottom")
    ax.set_ylim(15, cnt.max() * 2.2)
    ax.set_xlim(1, n * 1.15)
    ax.set_xlabel("User rank (sorted by number of ratings, log scale)")
    ax.set_ylabel("Ratings per user (log scale)")
    ax.set_title("Data · Long-tail user activity distribution")
    fig.tight_layout()
    _save(fig, out / "data_02_user_activity_longtail.png")


def fig_data_genre_distribution(out: Path) -> None:
    movies, _, _ = load_raw()
    g = movies["genres"].dropna().str.split("|").explode().value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.barh(g.index, g.values, color=C["blue"], height=0.68)
    for b, v in zip(bars, g.values):
        ax.text(v + max(g.values) * 0.012, b.get_y() + b.get_height() / 2, f"{v:,}",
                va="center", fontsize=9)
    ax.set_xlim(0, g.max() * 1.12)
    ax.set_xlabel("Number of movies")
    ax.set_title("Data · Genre distribution (multi-label, 3,883 movies)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, out / "data_03_genre_distribution.png")


def fig_data_release_year(out: Path) -> None:
    movies, _, _ = load_raw()
    years = pd.to_numeric(movies["startYear"], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.hist(years, bins=np.arange(1915, 2007, 1), color=C["blue"], edgecolor="white", linewidth=0.35)
    counts, edges = np.histogram(years, bins=np.arange(1915, 2007, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    roll = pd.Series(counts).rolling(5, center=True, min_periods=1).mean()
    ax.plot(centers, roll, color=C["orange"], lw=1.6, label="5-year moving average")
    peak_year = int(centers[np.argmax(counts)])
    ax.axvline(peak_year, color=C["red"], ls="--", lw=1.1)
    ax.annotate(f"peak: {peak_year} ({counts.max()} movies)", xy=(peak_year, counts.max()),
                xytext=(peak_year - 27, counts.max() * 0.88), fontsize=9, color=C["red"],
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0))
    ax.set_xlabel("Release year")
    ax.set_ylabel("Number of movies")
    ax.set_title(f"Data · Movie release years (median {int(years.median())}, range {int(years.min())}–{int(years.max())})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, out / "data_04_release_year.png")


def fig_data_sequence_length(out: Path) -> None:
    _, ratings, _ = load_raw()
    cnt = ratings.groupby("user_id").size()
    max_seq_len = 10

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].hist(cnt.values, bins=40, range=(0, 600), color=C["blue"], edgecolor="white")
    axes[0].axvline(cnt.median(), color=C["red"], ls="--", lw=1.3, label=f"median = {int(cnt.median())}")
    axes[0].set_xlabel("Ratings per user (clipped at 600)")
    axes[0].set_ylabel("Number of users")
    axes[0].set_title("Interactions per user")
    axes[0].legend(loc="upper right")

    # 右侧：10-item 输入窗口能覆盖用户历史的比例 = min(n-1, 10) / (n-1)
    cov = np.clip(cnt.values - 1, 1, max_seq_len) / np.maximum(cnt.values - 1, 1) * 100
    axes[1].hist(cov, bins=30, color=C["orange"], edgecolor="white")
    axes[1].axvline(np.median(cov), color=C["red"], ls="--", lw=1.3, label=f"median = {np.median(cov):.1f}%")
    axes[1].set_xlabel("Share of a user's history visible in the fixed 10-item input (%)")
    axes[1].set_ylabel("Number of users")
    axes[1].set_title("History coverage of the 10-item input window")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    _save(fig, out / "data_05_sequence_length.png")


# ---------------------------------------------------------------- 结构图辅助


def _canvas(w: float = 13.0, h: float = 6.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return fig, ax


def _box(ax, x, y, w, h, text, fc="#EAF1FB", ec="#3B6FB6", fs=9.0, bold=False, tc="#1F2937", lw=1.1):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.3)


def _arrow(ax, p_from, p_to, color="#4B5563", lw=1.25, rad=0.0):
    ax.annotate(
        "", xy=p_to, xytext=p_from,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11,
                        shrinkA=1.5, shrinkB=1.5, connectionstyle=f"arc3,rad={rad}"),
    )


# ---------------------------------------------------------------- Model figures


def fig_model_youtubednn_architecture(out: Path) -> None:
    fig, ax = _canvas(13.4, 7.0)
    ax.text(0.01, 0.985, "Model · YoutubeDNN two-tower retrieval model (trained from scratch)",
            fontsize=14.5, fontweight="bold", va="top", color=C["dark"])
    ax.text(0.01, 0.947,
            "TensorFlow 2.15 · emb_dim = 16 · DNN [64, 32] · sampled softmax, 20 negatives · batch 128 · 3 epochs · Adam lr = 1e-3",
            fontsize=9.0, color="#4B5563", va="top")

    # ---- User tower (top row: y 0.66 - 0.85)
    y_top, h_top = 0.66, 0.19
    _box(ax, 0.01, y_top, 0.125, h_top, "User features\nuser_id · gender\nage · occupation\nzip_code", fs=8.4)
    _box(ax, 0.165, y_top + 0.025, 0.125, h_top - 0.05, "Sparse\nembeddings\n(16-d each)", fs=8.4, fc="#F3F7FC")
    _box(ax, 0.325, 0.33, 0.10, 0.52, "Concat\n112-d\n\n5×16 +\n16 + 16", fs=8.4, fc="#F3F7FC")
    _box(ax, 0.455, y_top + 0.02, 0.105, h_top - 0.04, "Dense 64\nReLU", fs=8.8)
    _box(ax, 0.585, y_top + 0.02, 0.105, h_top - 0.04, "Dense 32\nReLU", fs=8.8)
    _box(ax, 0.715, y_top + 0.02, 0.085, h_top - 0.04, "L2\nnormalize", fs=8.4, fc="#F3F7FC")
    _box(ax, 0.825, y_top + 0.02, 0.15, h_top - 0.04, "user vector u\n(16-d)", fs=8.8,
         fc="#FDF1E3", ec="#E08A3C", tc="#7A4A12")

    # ---- History inputs (two stacked rows)
    _box(ax, 0.01, 0.465, 0.125, 0.105, "hist_movie_id\nsequence (len 10)", fs=8.2, fc="#F7F7F7", ec="#9A9A9A")
    _box(ax, 0.165, 0.465, 0.125, 0.105, "Movie embedding\n(shared) +\nmean pooling", fs=7.8, fc="#F3F7FC")
    _box(ax, 0.01, 0.335, 0.125, 0.105, "hist_genres\nsequence (len 10)", fs=8.2, fc="#F7F7F7", ec="#9A9A9A")
    _box(ax, 0.165, 0.335, 0.125, 0.105, "Genre embedding\n+ mean pooling", fs=7.8, fc="#F3F7FC")

    # ---- arrows: user tower
    y_mid = y_top + h_top / 2
    _arrow(ax, (0.135, y_mid), (0.165, y_mid))
    _arrow(ax, (0.29, y_mid), (0.325, 0.74), rad=-0.12)
    _arrow(ax, (0.29, 0.5175), (0.325, 0.575), rad=-0.08)
    _arrow(ax, (0.29, 0.3875), (0.325, 0.455), rad=-0.08)
    _arrow(ax, (0.135, 0.5175), (0.165, 0.5175))
    _arrow(ax, (0.135, 0.3875), (0.165, 0.3875))
    _arrow(ax, (0.425, y_mid), (0.455, y_mid))
    _arrow(ax, (0.56, y_mid), (0.585, y_mid))
    _arrow(ax, (0.69, y_mid), (0.715, y_mid))
    _arrow(ax, (0.80, y_mid), (0.825, y_mid))

    # ---- Item tower (bottom-left row)
    y_bot, h_bot = 0.135, 0.12
    _box(ax, 0.01, y_bot, 0.125, h_bot, "movie_id\n(target item)", fs=8.4, fc="#F7F7F7", ec="#9A9A9A")
    _box(ax, 0.165, y_bot, 0.125, h_bot, "Movie embedding\n16-d (shared)", fs=8.2, fc="#F3F7FC")
    _box(ax, 0.325, y_bot, 0.10, h_bot, "L2\nnormalize", fs=8.4, fc="#F3F7FC")
    _box(ax, 0.455, y_bot, 0.13, h_bot, "item vector v\n(16-d)", fs=8.8, fc="#FDF1E3", ec="#E08A3C", tc="#7A4A12")
    _arrow(ax, (0.135, y_bot + h_bot / 2), (0.165, y_bot + h_bot / 2))
    _arrow(ax, (0.29, y_bot + h_bot / 2), (0.325, y_bot + h_bot / 2))
    _arrow(ax, (0.425, y_bot + h_bot / 2), (0.455, y_bot + h_bot / 2))

    # ---- Loss
    _box(ax, 0.62, y_bot, 0.33, h_bot,
         "Sampled softmax loss\nscore(u, v⁺) vs. 20 sampled negatives", fs=8.4,
         fc="#FBEAE9", ec="#C0504D", tc="#7A1F1D")
    _arrow(ax, (0.90, y_top + 0.02), (0.80, y_bot + h_bot), rad=0.12)
    _arrow(ax, (0.585, y_bot + h_bot / 2), (0.62, y_bot + h_bot / 2))

    # ---- tower labels
    ax.text(0.012, 0.875, "User tower", fontsize=10.5, fontweight="bold", color=C["blue"])
    ax.text(0.012, 0.275, "Item tower", fontsize=10.5, fontweight="bold", color=C["blue"])

    _save(fig, out / "model_01_youtubednn_architecture.png")


def fig_model_deepfm_architecture(out: Path) -> None:
    fig, ax = _canvas(13.4, 7.0)
    ax.text(0.01, 0.985, "Model · DeepFM ranking model for CTR prediction (trained from scratch)",
            fontsize=14.5, fontweight="bold", va="top", color=C["dark"])
    ax.text(0.01, 0.947,
            "emb_dim = 16 · FM (first-order + pairwise) + DNN [128, 64, 32], dropout 0.1 · BCE loss · batch 128 · 3 epochs · Adam lr = 1e-3",
            fontsize=9.0, color="#4B5563", va="top")

    fields = ["user_id", "gender", "age", "occupation", "zip_code", "movie_id", "genres", "isAdult", "startYear"]
    w = 0.086
    gap = (0.976 - len(fields) * w) / (len(fields) - 1)
    x0, y_in, h_in = 0.012, 0.775, 0.09
    for i, name in enumerate(fields):
        x = x0 + i * (w + gap)
        is_user = i < 5
        _box(ax, x, y_in, w, h_in, name, fs=7.8,
             fc="#EAF1FB" if is_user else "#FDF1E3",
             ec="#3B6FB6" if is_user else "#E08A3C")
    ax.text(x0 + (5 * w + 4 * gap) / 2, y_in + h_in + 0.012, "User features", ha="center",
            fontsize=8.6, color=C["blue"], fontweight="bold")
    ax.text(x0 + 5 * (w + gap) + (4 * w + 3 * gap) / 2, y_in + h_in + 0.012, "Item features", ha="center",
            fontsize=8.6, color="#A25A10", fontweight="bold")

    # shared embedding band (y 0.625 - 0.72)
    _box(ax, 0.012, 0.625, 0.976, 0.095,
         "Shared sparse embedding lookup: 9 fields → 16-d each (flattened = 9 × 16 = 144-d)",
         fs=9.0, fc="#F3F7FC")
    for i in range(9):
        xc = x0 + i * (w + gap) + w / 2
        ax.plot([xc, xc], [y_in, 0.625 + 0.095], color="#9AA7B8", lw=0.9, zorder=1)

    # ---- branch boxes row (y 0.45 - 0.56)
    y_row, h_row = 0.45, 0.11
    y_mid = y_row + h_row / 2
    # FM branch (left)
    ax.text(0.012, 0.592, "FM component", fontsize=9.6, fontweight="bold", color=C["dark"])
    _box(ax, 0.015, y_row, 0.21, h_row, "First-order (linear)\nΣ wᵢ xᵢ", fs=8.8)
    _box(ax, 0.245, y_row, 0.21, h_row, "Second-order FM\nΣ ⟨vᵢ, vⱼ⟩ xᵢxⱼ\n(pairwise inner products)", fs=8.0)
    _arrow(ax, (0.19, 0.625), (0.19, 0.56))
    _arrow(ax, (0.36, 0.625), (0.36, 0.56))

    # Deep branch (right)
    ax.text(0.70, 0.592, "Deep component", fontsize=9.6, fontweight="bold", color=C["dark"])
    _box(ax, 0.50, y_row, 0.095, h_row, "Concat\n144-d", fs=8.4, fc="#F3F7FC")
    _box(ax, 0.615, y_row, 0.105, h_row, "Dense 128\nReLU", fs=8.6)
    _box(ax, 0.74, y_row, 0.105, h_row, "Dense 64\nReLU", fs=8.6)
    _box(ax, 0.865, y_row, 0.105, h_row, "Dense 32\nReLU", fs=8.6)
    _arrow(ax, (0.5475, 0.625), (0.5475, 0.56))
    for x_a, x_b in ((0.595, 0.615), (0.72, 0.74), (0.845, 0.865)):
        _arrow(ax, (x_a, y_mid), (x_b, y_mid))

    # ---- merge
    _box(ax, 0.15, 0.27, 0.40, 0.095, "Concatenate: linear output + FM output + DNN output", fs=8.8,
         fc="#F3F7FC")
    _arrow(ax, (0.12, y_row), (0.24, 0.365), rad=-0.1)
    _arrow(ax, (0.35, y_row), (0.35, 0.365))
    _arrow(ax, (0.9175, y_row), (0.53, 0.365), rad=0.1)

    _box(ax, 0.17, 0.115, 0.36, 0.09, "Dense(1) → Sigmoid", fs=9.4, fc="#FBEAE9", ec="#C0504D", tc="#7A1F1D", bold=True)
    _arrow(ax, (0.35, 0.27), (0.35, 0.205))
    ax.text(0.70, 0.16, "Output: click probability\np(click | user, item) → ranked candidates",
            fontsize=9.0, color=C["dark"], va="center")
    _arrow(ax, (0.53, 0.16), (0.60, 0.16))

    ax.text(0.012, 0.03,
            "Training data: 1.87M train / 0.47M test rows (positive = rating ≥ user mean − 1; negatives: 1 hard + 2 random per positive)",
            fontsize=8.4, color="#4B5563")
    _save(fig, out / "model_02_deepfm_architecture.png")


def fig_model_capacity(out: Path) -> None:
    """模型容量：两个模型的参数量构成 + 各特征字段的词表大小（数值来自 feature_dict，与已部署 checkpoint 的变量逐一核对一致）。"""
    fd = pickle.load(open(PROCESSED_DIR / "feature_dict.pkl", "rb"))
    rfd = pickle.load(open(PROCESSED_DIR / "ranking_feature_dict.pkl", "rb"))
    emb_dim = 16

    # YoutubeDNN 用户塔：7 张 embedding 表 + Dense 112→64→32→16
    yt_fields = ["user_id", "gender", "age", "occupation", "zip_code", "movie_id", "genres"]
    yt_emb = emb_dim * sum(fd[k] for k in yt_fields)
    yt_dense = (112 * 64 + 64) + (64 * 32 + 32) + (32 * 16 + 16)

    # DeepFM：9 张 16-d embedding 表 + 9 张 1-d linear 表 + Dense 144→128→64→32→1
    dm_emb = emb_dim * sum(rfd.values())
    dm_linear = sum(rfd.values())
    dm_dense = (144 * 128 + 128) + (128 * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    names = ["YoutubeDNN\n(user tower)", "DeepFM\n(ranking)"]
    emb_v = [yt_emb, dm_emb]
    lin_v = [0, dm_linear]
    dns_v = [yt_dense, dm_dense]
    y = np.arange(len(names))
    h = 0.52
    ax.barh(y, emb_v, height=h, color=C["blue"], label="Embedding tables")
    ax.barh(y, lin_v, height=h, left=emb_v, color=C["teal"], label="Linear (FM 1st order)")
    ax.barh(y, dns_v, height=h, left=np.array(emb_v) + np.array(lin_v), color=C["orange"], label="Dense layers")
    for i, (a, b, c) in enumerate(zip(emb_v, lin_v, dns_v)):
        total = a + b + c
        ax.text(total + 4000, i, f"{total:,}\n({a:,} + {b:,} + {c:,})", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_xlim(0, max(yt_emb + yt_dense, dm_emb + dm_linear + dm_dense) * 1.50)
    ax.set_xlabel("Trainable parameters")
    ax.set_title("Parameter budget by component", fontsize=11.5)
    ax.legend(fontsize=7.8, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.16))
    ax.grid(axis="y", visible=False)

    ax2 = axes[1]
    vc = pd.Series({k: rfd[k] for k in rfd}).sort_values()
    bars = ax2.barh(vc.index, vc.values, color=C["purple"], height=0.66)
    ax2.set_xscale("log")
    for b, v in zip(bars, vc.values):
        ax2.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8)
    ax2.set_xlim(1, max(vc.values) * 4.0)
    ax2.set_xlabel("Vocabulary size (incl. padding index 0, log scale)")
    ax2.set_title("Feature vocabularies (shared by both models)", fontsize=11.2)
    ax2.grid(axis="y", visible=False)

    fig.suptitle("Model · Model capacity and feature vocabulary sizes (counted from the deployed checkpoints)",
                 fontsize=12.6, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out / "model_03_model_capacity.png")


# ---------------------------------------------------------------- Results：模型推理与评估

TF_KEYS_USER = ["user_id", "gender", "age", "occupation", "zip_code"]
TF_KEYS_RANK = ["user_id", "gender", "age", "occupation", "zip_code", "movie_id", "genres", "isAdult", "startYear"]


def _encoder(classes) -> dict:
    """LabelEncoder.classes_ → {str(value): index+1}（0 留给 padding / 未知）。"""
    return {str(c): i + 1 for i, c in enumerate(classes)}


def _load_signature(subdir: str, default_rel: str):
    import tensorflow as tf

    path = DEPLOY_DIR / default_rel
    active = DEPLOY_DIR / subdir / "active.json"
    if active.exists():
        path = DEPLOY_DIR / json.loads(active.read_text())["path"]
    model = tf.saved_model.load(str(path))
    return model.signatures["serving_default"]


def _predict_user_embeddings(inputs: dict) -> np.ndarray:
    import tensorflow as tf

    fn = _load_signature("model/user_recall", "model/user_recall/v1/user_model")
    keys = ["user_id", "gender", "age", "occupation", "zip_code", "hist_movie_id", "hist_genres"]
    n = len(inputs["user_id"])
    outs = []
    for i in range(0, n, 2048):
        sl = slice(i, i + 2048)
        feed = {}
        for k in keys:
            arr = np.asarray(inputs[k][sl]).astype(np.int32)
            # 标量特征 (None, 1)；序列特征 (None, 10)
            feed[k] = tf.constant(arr if k.startswith("hist_") else arr.reshape(-1, 1))
        res = fn(**feed)
        outs.append(next(iter(res.values())).numpy())
    return np.vstack(outs).astype(np.float32)


def _predict_ctr(feats: dict) -> np.ndarray:
    import tensorflow as tf

    fn = _load_signature("model/ranking", "model/ranking/v1/ranking_model")
    n = len(feats["user_id"])
    outs = []
    for i in range(0, n, 16384):
        sl = slice(i, i + 16384)
        feed = {k: tf.constant(np.asarray(feats[k][sl]).astype(np.int32).reshape(-1, 1)) for k in TF_KEYS_RANK}
        res = fn(**feed)
        outs.append(next(iter(res.values())).numpy().reshape(-1))
    return np.concatenate(outs).astype(np.float32)


def _build_retrieval_eval(max_seq_len: int = 10):
    """按 preprocess_retrieval.py 的留一法协议构造测试输入。"""
    movies, ratings, users = load_raw()
    vocab = pickle.load(open(PROCESSED_DIR / "vocab_dict.pkl", "rb"))
    enc_user = {k: _encoder(vocab[k]) for k in TF_KEYS_USER}
    enc_movie = _encoder(vocab["movie_id"])
    enc_genre = _encoder(vocab["genres"])

    genre_map = {}
    for mid, gs in zip(movies["movie_id"].astype(str), movies["genres"].fillna("")):
        genre_map[mid] = [enc_genre.get(g, 0) for g in str(gs).split("|") if g]

    rt = ratings.copy()
    rt["timestamp"] = pd.to_numeric(rt["timestamp"], errors="coerce")
    rt = rt.sort_values("timestamp", kind="mergesort")
    user_meta = users.set_index("user_id")

    rows = {k: [] for k in ("user_id", "gender", "age", "occupation", "zip_code", "hist_movie_id", "hist_genres",
                            "target_encoded", "activity")}
    for uid, grp in rt.groupby("user_id", sort=False):
        seq = grp["movie_id"].astype(str).tolist()
        if len(seq) < 2:
            continue
        target = seq[-1]
        hist = seq[:-1][:max_seq_len]  # 与 add_padding 一致：取序列前 10 个
        hist_ids = [enc_movie.get(m, 0) for m in hist]
        hist_ids = [0] * (max_seq_len - len(hist_ids)) + hist_ids
        genre_flat = list(itertools.chain(*[genre_map.get(m, []) for m in hist]))[:max_seq_len]
        hist_genres = [0] * (max_seq_len - len(genre_flat)) + genre_flat

        meta = user_meta.loc[uid]
        rows["user_id"].append(enc_user["user_id"].get(str(uid), 0))
        rows["gender"].append(enc_user["gender"].get(str(meta["gender"]), 0))
        rows["age"].append(enc_user["age"].get(str(meta["age"]), 0))
        rows["occupation"].append(enc_user["occupation"].get(str(meta["occupation"]), 0))
        rows["zip_code"].append(enc_user["zip_code"].get(str(meta["zip_code"]), 0))
        rows["hist_movie_id"].append(hist_ids)
        rows["hist_genres"].append(hist_genres)
        rows["target_encoded"].append(enc_movie.get(target, 0))
        rows["activity"].append(len(seq))

    out = {k: np.asarray(v, dtype=np.int32) for k, v in rows.items()}
    return out


def _rank_metrics(ranks: np.ndarray, ks=K_LIST) -> dict:
    """ranks: 每个用户的目标物品排名（1-based，越靠前越好）。"""
    res = {}
    for k in ks:
        hit = ranks <= k
        res[f"hr@{k}"] = float(hit.mean())
        res[f"ndcg@{k}"] = float(np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
    return res


def evaluate_retrieval() -> dict:
    inputs = _build_retrieval_eval()
    user_emb = _predict_user_embeddings(inputs)              # (n_users, 16)，模型已做 L2 归一化
    item_emb = np.load(DEPLOY_DIR / "item_embeddings.npy")   # (n_items, 16)，已 L2 归一化

    scores = user_emb @ item_emb.T                           # (n_users, n_items) 余弦相似度
    n_users, n_items = scores.shape
    target_rows = inputs["target_encoded"] - 1
    target_scores = scores[np.arange(n_users), target_rows]
    ranks = (scores > target_scores[:, None]).sum(axis=1) + 1  # 乐观并列处理（并列算命中）

    model_metrics = _rank_metrics(ranks.astype(np.int64))

    # 覆盖率：全部用户 Top-10 推荐并集占物品库比例
    top10 = np.argpartition(-scores, 10, axis=1)[:, :10]
    model_metrics["coverage@10"] = float(len(np.unique(top10)) / n_items)

    # 热门基线：非个性化，推荐训练集中出现次数最多的物品
    pop_counts = np.zeros(n_items, dtype=np.int64)
    history = inputs["hist_movie_id"]
    valid = history[history > 0] - 1
    np.add.at(pop_counts, valid, 1)
    pop_order = np.argsort(-pop_counts, kind="stable")
    pop_rank_of_item = np.empty(n_items, dtype=np.int64)
    pop_rank_of_item[pop_order] = np.arange(1, n_items + 1)
    pop_ranks = pop_rank_of_item[target_rows]
    popularity_metrics = _rank_metrics(pop_ranks.astype(np.int64))
    popularity_metrics["coverage@10"] = float(10 / n_items)

    # 按用户活跃度分层（四分位）
    activity = inputs["activity"]
    q = pd.qcut(activity, 4, labels=["Q1 lightest", "Q2", "Q3", "Q4 heaviest"])
    quartiles = {}
    for label in q.categories:
        m = np.asarray(q == label)
        quartiles[str(label)] = {
            "n_users": int(m.sum()),
            "activity_range": [int(activity[m].min()), int(activity[m].max())],
            "hr@10": float((ranks[m] <= 10).mean()),
            "ndcg@10": float(np.where(ranks[m] <= 10, 1.0 / np.log2(ranks[m] + 1.0), 0.0).mean()),
            "popularity_hr@10": float((pop_ranks[m] <= 10).mean()),
        }

    return {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "model": model_metrics,
        "popularity_baseline": popularity_metrics,
        "by_activity_quartile": quartiles,
    }


def evaluate_ranking() -> dict:
    from sklearn.metrics import roc_auc_score

    data = pickle.load(open(PROCESSED_DIR / "ranking_train_eval_sample.pkl", "rb"))
    te = data["test"]
    n = len(te["user_id"])
    preds = _predict_ctr({k: te[k] for k in TF_KEYS_RANK})
    y = te["is_click"].astype(np.float64)

    auc = float(roc_auc_score(y, preds))
    acc = float(((preds >= 0.5) == y.astype(bool)).mean())
    per_user = []
    for _, g in pd.DataFrame({"u": te["user_id"], "y": y, "p": preds}).groupby("u"):
        if g["y"].nunique() < 2:
            continue
        per_user.append(roc_auc_score(g["y"], g["p"]))
    gauc = float(np.mean(per_user))

    return {
        "n_test_rows": int(n),
        "positive_rate": float(y.mean()),
        "auc": auc,
        "gauc": gauc,
        "accuracy": acc,
        "n_users_with_both_classes": int(len(per_user)),
        "preds_pos": preds[y == 1],
        "preds_neg": preds[y == 0],
    }


# ---------------------------------------------------------------- Results figures


def fig_results_retrieval_metrics(out: Path, ret: dict) -> None:
    ks = list(K_LIST)
    model = ret["model"]
    pop = ret["popularity_baseline"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    x = np.arange(len(ks))
    width = 0.36

    for ax, metric, title in (
        (axes[0], "hr", "Hit Rate@K (Recall@K, one relevant item)"),
        (axes[1], "ndcg", "NDCG@K"),
    ):
        mv = [model[f"{metric}@{k}"] for k in ks]
        pv = [pop[f"{metric}@{k}"] for k in ks]
        b1 = ax.bar(x - width / 2, mv, width, color=C["blue"], label="YoutubeDNN (trained)")
        b2 = ax.bar(x + width / 2, pv, width, color=C["gray"], label="Popularity baseline")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in ks])
        ax.set_ylim(0, max(mv + pv) * 1.22)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=11.5)
    axes[0].legend(fontsize=8.6, loc="upper left")

    fig.suptitle(
        f"Results · Retrieval offline evaluation (leave-one-out, full-catalog ranking · {ret['n_users']:,} users × {ret['n_items']:,} items)\n"
        f"catalog coverage@10: YoutubeDNN {model['coverage@10'] * 100:.1f}% vs. popularity {pop['coverage@10'] * 100:.1f}%",
        fontsize=12, fontweight="bold", y=1.07,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(
        0.5, 0.005,
        f"Reference: random ranking gives HR@10 ≈ {10 / ret['n_items'] * 100:.2f}% (10/{ret['n_items']:,}). "
        "YoutubeDNN was trained for only 3 epochs with 16-d embeddings — see Challenges (§ model collapse).",
        ha="center", fontsize=8.4, color="#6B7280",
    )
    _save(fig, out / "results_01_retrieval_metrics.png")


def fig_results_deepfm(out: Path, rank_res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})

    bins = np.linspace(0, 1, 45)
    axes[0].hist(rank_res["preds_neg"], bins=bins, density=True, alpha=0.62, color=C["gray"], label="Negative (not clicked)")
    axes[0].hist(rank_res["preds_pos"], bins=bins, density=True, alpha=0.62, color=C["blue"], label="Positive (clicked)")
    axes[0].set_xlabel("DeepFM predicted CTR")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"Predicted CTR distribution · test set ({rank_res['n_test_rows']:,} rows)", fontsize=11.5)
    axes[0].legend(fontsize=8.8, loc="upper right")

    names = ["AUC", "gAUC", "Binary\naccuracy"]
    vals = [rank_res["auc"], rank_res["gauc"], rank_res["accuracy"]]
    bars = axes[1].bar(names, vals, color=[C["orange"], C["green"], C["purple"]], width=0.58)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Ranking metrics (test set)", fontsize=11.5)
    axes[1].axhline(0.5, color=C["gray"], ls=":", lw=1)
    axes[1].text(2.35, 0.51, "random", fontsize=7.5, color=C["gray"], ha="right", va="bottom")

    fig.suptitle("Results · DeepFM click-through-rate prediction", fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out / "results_02_deepfm_ranking.png")


def fig_results_retrieval_by_activity(out: Path, ret: dict) -> None:
    q = ret["by_activity_quartile"]
    labels = list(q.keys())
    x = np.arange(len(labels))
    w = 0.26
    hr = [q[l]["hr@10"] for l in labels]
    ndcg = [q[l]["ndcg@10"] for l in labels]
    pop = [q[l]["popularity_hr@10"] for l in labels]

    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    b1 = ax.bar(x - w, hr, w, color=C["blue"], label="YoutubeDNN HR@10")
    b2 = ax.bar(x, ndcg, w, color=C["orange"], label="YoutubeDNN NDCG@10")
    b3 = ax.bar(x + w, pop, w, color=C["gray"], label="Popularity HR@10")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n({q[l]['activity_range'][0]}–{q[l]['activity_range'][1]} ratings)" for l in labels], fontsize=9)
    ax.set_ylim(0, max(hr + ndcg + pop) * 1.22)
    ax.set_ylabel("Score")
    ax.set_title("Results · Retrieval quality by user activity quartile (test users)", fontsize=12)
    ax.legend(fontsize=8.6, loc="upper right", ncol=3)
    fig.tight_layout()
    _save(fig, out / "results_03_retrieval_by_activity.png")


def _recommend_for_user(user_id: str, top_n: int = 8):
    """用已部署模型走一遍 召回(YoutubeDNN) → 精排(DeepFM) 的离线演示。"""
    movies, ratings, users = load_raw()
    vocab = pickle.load(open(PROCESSED_DIR / "vocab_dict.pkl", "rb"))
    rvocab = pickle.load(open(PROCESSED_DIR / "ranking_vocab_dict.pkl", "rb"))
    enc_user = {k: _encoder(vocab[k]) for k in TF_KEYS_USER}
    enc_movie = _encoder(vocab["movie_id"])
    enc_genre = _encoder(vocab["genres"])
    renc_movie = _encoder(rvocab["movie_id"])
    renc_genre = _encoder(rvocab["genres"])
    renc_adult = _encoder(rvocab["isAdult"])
    renc_year = _encoder(rvocab["startYear"])

    mv = movies.assign(mid=movies["movie_id"].astype(str)).drop_duplicates("mid").set_index("mid")
    title_map = mv["title"].to_dict()
    prim_genre = mv["genres"].fillna("").str.split("|").str[0].to_dict()
    genre_map = {}
    for mid, gs in zip(movies["movie_id"].astype(str), movies["genres"].fillna("")):
        genre_map[mid] = [enc_genre.get(g, 0) for g in str(gs).split("|") if g]

    rt = ratings[ratings["user_id"].astype(str) == str(user_id)].copy()
    rt["timestamp"] = pd.to_numeric(rt["timestamp"], errors="coerce")
    seq = rt.sort_values("timestamp", kind="mergesort")["movie_id"].astype(str).tolist()
    hist = seq[-10:]  # 在线服务用最近 10 个交互
    hist_enc = [0] * (10 - len(hist)) + [enc_movie.get(m, 0) for m in hist]
    genre_flat = list(itertools.chain(*[genre_map.get(m, []) for m in hist]))[:10]
    hist_genres = [0] * (10 - len(genre_flat)) + genre_flat

    meta = users.set_index("user_id").loc[str(user_id)]
    u_in = {
        "user_id": [enc_user["user_id"].get(str(user_id), 0)],
        "gender": [enc_user["gender"].get(str(meta["gender"]), 0)],
        "age": [enc_user["age"].get(str(meta["age"]), 0)],
        "occupation": [enc_user["occupation"].get(str(meta["occupation"]), 0)],
        "zip_code": [enc_user["zip_code"].get(str(meta["zip_code"]), 0)],
        "hist_movie_id": [hist_enc],
        "hist_genres": [hist_genres],
    }
    u = _predict_user_embeddings(u_in)[0]
    item_emb = np.load(DEPLOY_DIR / "item_embeddings.npy")
    mids = np.load(DEPLOY_DIR / "movie_ids.npy", allow_pickle=True).astype(str)

    recall_scores = item_emb @ u
    seen = set(seq)
    seen_idx = [i for i, m in enumerate(mids) if m in seen]
    recall_scores[seen_idx] = -np.inf
    cand_idx = np.argsort(-recall_scores)[:100]
    cand_mids = mids[cand_idx]

    # DeepFM 精排
    def _adult_key(v):
        return "False" if pd.isna(v) else str(float(v))

    feats = {k: [u_in[k][0]] * len(cand_mids) for k in TF_KEYS_USER}
    feats["movie_id"] = [renc_movie.get(m, 0) for m in cand_mids]
    feats["genres"] = [renc_genre.get(prim_genre.get(m, ""), 0) for m in cand_mids]
    feats["isAdult"] = [renc_adult.get(_adult_key(mv["isAdult"].get(m)), 0) for m in cand_mids]
    feats["startYear"] = [renc_year.get(str(mv["startYear"].get(m, "0")), 0) for m in cand_mids]
    ctr = _predict_ctr(feats)

    order = np.argsort(-ctr)[:top_n]
    results = []
    for j in order:
        m = cand_mids[j]
        results.append(
            {
                "movie_id": m,
                "title": str(title_map.get(m, m)),
                "genre": prim_genre.get(m, ""),
                "ctr": float(ctr[j]),
                "recall_cos": float(recall_scores[cand_idx[j]]),
            }
        )
    return results, meta.to_dict(), hist


def fig_results_recommendation_examples(out: Path) -> None:
    movies, ratings, users = load_raw()
    # 选两个有代表性的真实用户做样例：最活跃用户 + 中位活跃用户
    counts = ratings.groupby("user_id").size()
    sample_users = [counts.sort_values(ascending=False).index[0], counts.sort_values().index[len(counts) // 2]]
    sample_users = [str(u) for u in sample_users]

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 8.0))
    for ax, uid in zip(axes, sample_users):
        recs, meta, hist = _recommend_for_user(uid)
        labels = [f"{r['title'][:44]}" for r in recs][::-1]
        vals = [r["ctr"] for r in recs][::-1]
        colors = plt.cm.Oranges(np.linspace(0.45, 0.85, len(vals)))
        bars = ax.barh(labels, vals, color=colors, height=0.66)
        for b, r in zip(bars, list(reversed(recs))):
            ax.text(b.get_width() + 0.004, b.get_y() + b.get_height() / 2,
                    f"CTR {r['ctr']:.3f} · cos {r['recall_cos']:.2f}", va="center", fontsize=8.2)
        ax.set_xlim(0, max(vals) * 1.42)
        ax.set_xlabel("DeepFM predicted CTR")
        hist_titles = ", ".join(str(m) for m in hist[-3:])
        ax.set_title(
            f"User {uid} ({meta['gender']}, {meta['age']}, {meta['occupation']}) — Top-{len(recs)} after recall → DeepFM\n"
            f"recent history (last 3 movie ids): {hist_titles}",
            fontsize=10.5, loc="left",
        )
        ax.grid(axis="y", visible=False)

    fig.suptitle("Results · Example recommendations (YoutubeDNN recall top-100 → DeepFM ranking)",
                 fontsize=12.8, fontweight="bold", y=1.005)
    fig.tight_layout()
    _save(fig, out / "results_04_recommendation_examples.png")


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="生成课程 Project 的数据可视化图表（data / model / results）")
    parser.add_argument("--only", choices=["data", "model", "results", "all"], default="all",
                        help="只生成某一类图，默认全部")
    parser.add_argument("--out-dir", type=Path, default=BACKEND_DIR.parent / "figures",
                        help="输出目录，默认 web_project/figures")
    args = parser.parse_args()

    out: Path = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    _setup_style()

    do_all = args.only == "all"
    print(f"输出目录: {out}")
    print(f"原始数据: {RAW_DIR}")
    print(f"模型目录: {DEPLOY_DIR}")

    if do_all or args.only == "data":
        print("\n[Data visualization]")
        fig_data_rating_distribution(out)
        fig_data_user_activity(out)
        fig_data_genre_distribution(out)
        fig_data_release_year(out)
        fig_data_sequence_length(out)

    if do_all or args.only == "model":
        print("\n[Model visualization]")
        fig_model_youtubednn_architecture(out)
        fig_model_deepfm_architecture(out)
        fig_model_capacity(out)

    if do_all or args.only == "results":
        print("\n[Results visualization]  (loading TensorFlow models, may take a minute)")
        ret = evaluate_retrieval()
        rank_res = evaluate_ranking()
        fig_results_retrieval_metrics(out, ret)
        fig_results_deepfm(out, rank_res)
        fig_results_retrieval_by_activity(out, ret)
        fig_results_recommendation_examples(out)

        metrics = {
            "retrieval": ret,
            "ranking": {k: v for k, v in rank_res.items() if not k.startswith("preds_")},
        }
        with open(out / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print("  ✓ metrics.json")
        print("\nRetrieval:", json.dumps(ret["model"], indent=2))
        print("Ranking:", json.dumps({k: v for k, v in rank_res.items() if not k.startswith("preds_")}, indent=2))

    print("\n完成.")


if __name__ == "__main__":
    main()
