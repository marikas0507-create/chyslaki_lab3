import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris


SEED = 67
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = ["Длина чашелистика", "Ширина чашелистика",
          "Длина лепестка", "Ширина лепестка"]
COLORS = ["#23629a", "#b74721", "#278064"]


def load_data(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(c)
    samples = pd.DataFrame({"A": a, "B": b, "C": c})

    source = load_iris(as_frame=True)
    iris = source.data.copy()
    iris.columns = FEATURES
    iris["species"] = source.target.map(dict(enumerate(source.target_names)))
    return samples, iris


def summary(data):
    result = data.describe().T
    result = result.rename(columns={"25%": "q25", "50%": "median", "75%": "q75"})
    result["range"] = result["max"] - result["min"]
    result["iqr"] = result["q75"] - result["q25"]
    return result[["count", "min", "max", "mean", "median", "std",
                   "q25", "q75", "range", "iqr"]]


def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def save_html(fig, folder, name):
    fig.write_html(folder / f"{name}.html", include_plotlyjs=True, full_html=True)


def histogram(ax, values, edges, color, title, xlabel):
    ax.hist(values, bins=edges, color=color, edgecolor="white", linewidth=0.7)
    ax.set(title=title, xlabel=xlabel, ylabel="Число наблюдений")


def samples_histograms(samples, folder):
    edges = np.linspace(samples.min().min(), samples.max().max(), 21)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
    interactive = make_subplots(rows=1, cols=3, subplot_titles=list(samples.columns),
                                shared_yaxes=True)
    for i, (name, ax, color) in enumerate(zip(samples, axes, COLORS), 1):
        values = samples[name]
        histogram(ax, values, edges, color, name, "Значение")
        ax.axvline(values.mean(), color="#111827", label="Среднее")
        ax.axvline(values.median(), color="#9b1c50", linestyle="--", label="Медиана")
        ax.legend(fontsize=8, loc="upper right")

        # Используем одни и те же границы интервалов для PNG и HTML.
        counts, _ = np.histogram(values, bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2
        interactive.add_trace(go.Bar(x=centers, y=counts, width=np.diff(edges),
                                     marker_color=color, showlegend=False), row=1, col=i)
        interactive.add_vline(x=values.mean(), line_color="#111827", row=1, col=i)
        interactive.add_vline(x=values.median(), line_color="#9b1c50",
                              line_dash="dash", row=1, col=i)
        interactive.update_xaxes(title_text="Значение", row=1, col=i)
    interactive.update_yaxes(title_text="Число наблюдений", row=1, col=1)
    interactive.update_layout(
        title="Выборки A, B и C · сплошная линия — среднее, пунктир — медиана",
        template="plotly_white", height=430)
    fig.suptitle("Гистограммы A, B и C")
    save_figure(fig, folder, "01_samples")
    save_html(interactive, folder, "01_samples")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, bins in zip(axes, [5, 15, 40]):
        edges = np.linspace(samples["C"].min(), samples["C"].max(), bins + 1)
        histogram(ax, samples["C"], edges, COLORS[2], f"{bins} интервалов", "Значение C")
    fig.suptitle("Как число интервалов меняет гистограмму C")
    save_figure(fig, folder, "02_bins")


def iris_charts(iris, correlation, folder):
    groups = list(iris.groupby("species", sort=True))
    names = [name for name, _ in groups]
    sizes = [len(group) for _, group in groups]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars = ax.bar(names, sizes, color=COLORS)
    ax.bar_label(bars, labels=[f"{n} ({n/len(iris):.1%})" for n in sizes], padding=3)
    ax.set(title="Количество растений по видам", xlabel="Вид",
           ylabel="Число растений", ylim=(0, max(sizes)*1.24))
    save_figure(fig, folder, "03_species")

    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    ax.boxplot([group["petal_length"] for _, group in groups], whis=1.5)
    ax.set_xticks(range(1, len(names)+1), names)
    ax.set(title="Длина лепестка у трёх видов Iris", xlabel="Вид",
           ylabel="Длина лепестка, см")
    save_figure(fig, folder, "04_boxplot")

    fig, ax = plt.subplots(figsize=(6.1, 3.8), layout="constrained")
    interactive = go.Figure()
    for (name, group), color in zip(groups, COLORS):
        x, y = group["petal_length"], group["petal_width"]
        ax.scatter(x, y, label=name, color=color, alpha=0.73, s=22)
        interactive.add_scatter(x=x, y=y, mode="markers", name=name,
                                marker=dict(color=color, opacity=0.73))
    ax.set(title="Связь размеров лепестка", xlabel="Длина лепестка, см",
           ylabel="Ширина лепестка, см")
    ax.legend()
    interactive.update_layout(title="Связь размеров лепестка", template="plotly_white",
                              xaxis_title="Длина лепестка, см",
                              yaxis_title="Ширина лепестка, см")
    save_figure(fig, folder, "05_scatter")
    save_html(interactive, folder, "05_scatter")

    values = correlation.to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    heat = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(4), LABELS, rotation=25, ha="right")
    ax.set_yticks(range(4), LABELS)
    for row in range(4):
        for col in range(4):
            value = values[row, col]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.68 else "#111827")
    ax.set_title("Корреляции Пирсона между измерениями Iris")
    fig.colorbar(heat, ax=ax, label="Коэффициент корреляции")
    interactive = go.Figure(go.Heatmap(
        z=values, x=LABELS, y=LABELS, zmin=-1, zmax=1, zmid=0,
        colorscale="RdBu_r", text=np.round(values, 2), texttemplate="%{z:.2f}",
        colorbar=dict(title="r")))
    interactive.update_layout(title="Корреляции Пирсона между измерениями Iris",
                              template="plotly_white", margin=dict(l=145, b=100))
    interactive.update_yaxes(autorange="reversed")
    save_figure(fig, folder, "06_correlations")
    save_html(interactive, folder, "06_correlations")


def ecdf_plot(groups, folder, name, title, xlabel, threshold=None):
    fig, ax = plt.subplots(figsize=(6.6, 3.7), layout="constrained")
    left = min(values.min() for values in groups.values())
    right = max(values.max() for values in groups.values())
    margin = (right - left) * 0.05
    ax.axhline(0.5, color="#68768a", linestyle="--", linewidth=1)
    if threshold is not None:
        ax.axvline(threshold, color="#68768a", linestyle=":", linewidth=1)
    for (label, values), color in zip(groups.items(), COLORS):
        unique, counts = np.unique(values, return_counts=True)
        fractions = counts.cumsum() / len(values)
        ax.step(np.r_[left-margin, unique, right+margin], np.r_[0, fractions, 1],
                where="post", label=label, color=color)
        median = np.median(values)
        at_median = np.searchsorted(np.sort(values), median, side="right") / len(values)
        ax.scatter(median, at_median, color=color, edgecolor="white", zorder=4)
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля", ylim=(-0.03, 1.03))
    ax.legend(loc="lower right")
    save_figure(fig, folder, name)


def bootstrap(iris, rng, folder):
    values = iris.loc[iris["species"] == "versicolor", "petal_length"].to_numpy()
    estimates = []
    for _ in range(1000):
        trial = rng.choice(values, size=len(values), replace=True)
        estimates.append((trial.mean(), np.median(trial)))
    results = pd.DataFrame(estimates, columns=["mean_cm", "median_cm"])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    original = [values.mean(), np.median(values)]
    edges = np.linspace(results.min().min(), results.max().max(), 21)
    for col, ax, title, value, color in zip(
            results, axes, ["Средние", "Медианы"], original, COLORS):
        histogram(ax, results[col], edges, color, title, "Длина лепестка, см")
        ax.axvline(value, label="Исходная выборка", color="#111827")
        ax.legend(fontsize=8)
    fig.suptitle("1000 бутстреп-выборок для versicolor")
    save_figure(fig, folder, "09_bootstrap")
    return results, original


def main():
    parser = argparse.ArgumentParser(description="Сводные таблицы и графики для лабораторной № 3")
    parser.add_argument("--output", type=Path, default=Path("results"))
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples, iris = load_data(rng)
    sample_summary = summary(samples)
    iris_summary = summary(iris[FEATURES])
    species = iris.groupby("species")["petal_length"]
    by_species = species.agg(["count", "mean", "median", "std"])
    by_species["q25"] = species.quantile(0.25)
    by_species["q75"] = species.quantile(0.75)
    by_species["iqr"] = by_species["q75"] - by_species["q25"]
    by_species["count_le_4"] = species.apply(lambda values: (values <= 4).sum())
    by_species["fraction_le_4"] = by_species["count_le_4"] / by_species["count"]
    profile = pd.DataFrame({"dtype": iris.dtypes.astype(str), "missing": iris.isna().sum()})
    correlation = iris[FEATURES].corr(method="pearson")
    off_diagonal = correlation.where(np.triu(np.ones((4, 4), dtype=bool), k=1))
    pair = off_diagonal.abs().stack().idxmax()
    print(iris.head().to_string(index=False))
    print("Размер:", iris.shape)
    print(profile.to_string())
    print(by_species.to_string())
    ordered = np.sort(samples["A"])
    print("Начало ряда A:", ordered[:5], "Конец:", ordered[-5:])
    print("Наибольшее стандартное отклонение:", sample_summary["std"].idxmax())
    print("Наибольший IQR среди измерений:", iris_summary["iqr"].idxmax())
    print("Наибольшая корреляция разных признаков:", pair, correlation.loc[pair[0], pair[1]])

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    samples_histograms(samples, folder)
    iris_charts(iris, correlation, folder)
    ecdf_plot({name: samples[name] for name in samples}, folder, "07_ecdf_samples",
              "Эмпирические функции распределения выборок A, B и C", "Значение")
    ecdf_plot({name: group["petal_length"] for name, group in iris.groupby("species")},
              folder, "08_ecdf_iris", "Эмпирические функции распределения по видам Iris",
              "Длина лепестка, см", threshold=4)
    estimates, original = bootstrap(iris, rng, folder)
    print("Исходные среднее и медиана:", original)
    print("Разброс бутстреп-оценок:\n", estimates.std().to_string())
    for name, data, index in [
        ("synthetic", samples, False), ("iris", iris, False), ("iris_profile", profile, True),
        ("synthetic_summary", sample_summary, True), ("iris_summary", iris_summary, True),
        ("petal_by_species", by_species, True), ("pearson", correlation, True),
        ("a_sorted", pd.DataFrame({"A": ordered}), False), ("bootstrap", estimates, False),
    ]:
        data.to_csv(folder / f"{name}.csv", index=index, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
