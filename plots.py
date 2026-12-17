"""Графики для GitHub и самостоятельная интерактивная страница Plotly."""

import argparse
import csv
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
# Color Hunt — https://colorhunt.co/palette/432e544b4376ae445ae8bcb9
PLUM = "#432E54"
INDIGO = "#4B4376"
BERRY = "#AE445A"
ROSE = "#E8BCB9"
MUTED = "#645976"
GRID = "#E7E4EE"
HIGHLIGHT = "#FAEEED"


def read_rows(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def num(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def label(fig, x, y, text, color=PLUM, size=21, anchor="center", **extra):
    fig.add_annotation(
        x=x, y=y, xref="paper", yref="paper", text=text, showarrow=False,
        xanchor=anchor, yanchor="middle", font=dict(size=size, color=color), **extra
    )


def frame(fig, height, left, right, top, bottom):
    fig.update_layout(
        template="none", width=1040, height=height, paper_bgcolor="white",
        plot_bgcolor="white", separators=", ", showlegend=False,
        font=dict(family="Segoe UI, Arial, sans-serif", size=21, color=PLUM),
        margin=dict(l=left, r=right, t=top, b=bottom, autoexpand=False),
        hoverlabel=dict(bgcolor="white", bordercolor=PLUM, font_color=PLUM, font_size=16),
    )
    fig.update_xaxes(showgrid=True, zeroline=False, gridcolor=GRID, ticks="",
                     automargin=False, tickfont=dict(size=19, color=MUTED))
    fig.update_yaxes(showgrid=False, zeroline=False, ticks="", automargin=False)
    return fig


def transfer(metrics):
    fig = frame(make_subplots(1, 2, horizontal_spacing=.15), 340, 186, 51, 105, 46)
    label(fig, -.12, 1.42, "●  UCI, внутренняя проверка", INDIGO, 21, "left")
    label(fig, .38, 1.42, "◆  ExAIS, без дообучения", BERRY, 21, "left")
    models = [("rules", "Словарь"), ("bayes", "Байес"), ("logreg", "Регрессия")]
    for col, (metric, title, low, high, ticks) in enumerate([
        ("recall", "Найдено спама, %", -8, 110, [0, 25, 50, 75, 100]),
        ("fpr", "Ложные тревоги, %", -3, 34, [0, 10, 20, 30]),
    ], 1):
        axis = fig.layout.xaxis if col == 1 else fig.layout.xaxis2
        axis.update(range=[low, high], tickvals=ticks)
        start, end = axis.domain
        label(fig, (start + end)/2, 1.16, f"<b>{title}</b>", size=23)
        for i, (key, name) in enumerate(models):
            values = [100 * float(metrics[stage, key][metric]) for stage in ("uci", "transfer")]
            y = (2.5 - i) / 3
            if col == 1:
                label(fig, -.03, y, name, anchor="right")
            fig.add_trace(go.Scatter(
                x=values, y=[y, y], mode="lines+markers",
                line=dict(width=5, color=ROSE),
                marker=dict(color=[INDIGO, BERRY], size=18, symbol=["circle", "diamond"],
                            line=dict(width=1.5, color="white")),
                text=["UCI", "ExAIS"], hovertemplate=name+" · %{text}<br>%{x:.2f} %<extra></extra>",
            ), 1, col)
            for k, val in enumerate(values):
                right = val > values[1-k]
                pos = start + (end-start)*(val-low)/(high-low)
                label(fig, pos, y, "<b>"+num(val)+"</b>", (INDIGO, BERRY)[k], 21,
                      "left" if right else "right", xshift=11 if right else -11)
    fig.update_yaxes(visible=False, range=[0, 1])
    return fig


def prevalence(metrics):
    """Сколько ошибок ожидалось бы на ExAIS при прежних долях ошибок каждого типа."""
    ref, observed = (metrics[stage, "logreg"] for stage in ("uci", "transfer"))
    expected = []
    actual = []
    for mistake, correct in (("fp", "tn"), ("fn", "tp")):
        rate = int(ref[mistake]) / (int(ref[correct]) + int(ref[mistake]))
        count = int(observed[correct]) + int(observed[mistake])
        expected.append(count * rate)
        actual.append(int(observed[mistake]))
    fig = frame(go.Figure(), 350, 78, 40, 66, 54)
    label(fig, -.06, 1.17, "■  При частоте ошибок UCI", INDIGO, 21, "left")
    label(fig, .49, 1.17, "■  Реальные ошибки на ExAIS", BERRY, 21, "left")
    groups = ["Ложные тревоги", "Пропущенный спам"]
    for values, dx, color, name in [(expected, -.15, INDIGO, "Расчёт"),
                                    (actual, .15, BERRY, "В эксперименте")]:
        x = [dx, 1+dx]
        fig.add_trace(go.Bar(x=x, y=values, width=.27, marker_color=color, customdata=groups,
                             hovertemplate="%{customdata}<br>"+name+" · %{y:.0f} SMS<extra></extra>"))
        for pos, value in zip(x, values):
            label(fig, (pos+.5)/2, value/730, f"<b>{value:.0f}</b>", color, 23, yshift=18)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[-.5, 1.5], tickvals=[0, 1], ticktext=groups, showgrid=False,
                     tickfont=dict(size=22, color=PLUM), ticklabelstandoff=7)
    fig.update_yaxes(range=[0, 730], tickvals=[0, 200, 400, 600], showgrid=True,
                     gridcolor=GRID, tickfont=dict(size=18, color=MUTED))
    return fig


def cutoff(rows):
    fig = frame(go.Figure(), 380, 88, 52, 70, 76)
    label(fig, -.055, 1.19, "●  Ложные тревоги", INDIGO, 22, "left")
    label(fig, .38, 1.19, "◆  Пропущенный спам", BERRY, 22, "left")
    label(fig, 1.015, 1.19, "Число SMS", MUTED, 20, "right")
    label(fig, .5, -.245, "Порог срабатывания фильтра", MUTED, 21)
    fig.add_vrect(x0=.465, x1=.635, fillcolor=HIGHLIGHT, line_width=0, layer="below")
    xs = [float(r["threshold"]) for r in rows]
    for key, name, color, symbol in [("fp", "Ложные тревоги", INDIGO, "circle"),
                                     ("fn", "Пропуски", BERRY, "diamond")]:
        ys = [int(r[key]) for r in rows]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers",
                                 line=dict(color=color, width=4.5),
                                 marker=dict(size=15, color=color, symbol=symbol,
                                             line=dict(width=1.5, color="white")),
                                 hovertemplate="Порог %{x:.2f}<br>"+name+" · %{y} SMS<extra></extra>"))
        for x, y in zip(xs, ys):
            if x in (.1, .3, .5, .6, .9):
                top = x == .9 or (x <= .3) == (key == "fp")
                label(fig, (x-.06)/.88, y/1200, f"<b>{y:,}</b>".replace(",", " "), color, 21,
                      yshift=23 if top else -23)
    fig.update_xaxes(range=[.06, .94], tickvals=xs, ticktext=[num(v, 2) for v in xs],
                     showgrid=False, ticklabelstandoff=6)
    fig.update_yaxes(range=[0, 1200], tickvals=[0, 250, 500, 750, 1000], showgrid=True,
                     gridcolor=GRID, tickfont=dict(size=18, color=MUTED))
    return fig


def words(rows):
    fig = frame(go.Figure(), 360, 165, 112, 80, 14)
    label(fig, -.18, 1.19, "<b>Доля спама среди SMS с этим словом</b>", size=23, anchor="left")
    label(fig, .67, 1.19, "■  UCI", INDIGO, 21)
    label(fig, .88, 1.19, "■  ExAIS", BERRY, 21)
    for i, word in enumerate(["cash", "customer", "life"]):
        y = 2.5-i
        label(fig, -.04, y/3, "<b>"+word+"</b>", anchor="right", size=23)
        for source, shift, color in [("UCI", .178, INDIGO), ("ExAIS", -.178, BERRY)]:
            row = rows[source, word]
            value = int(row["spam"]) * 100 / int(row["total"])
            desc = f'{source} · {row["spam"]} из {row["total"]} SMS'
            fig.add_trace(go.Bar(
                x=[value], y=[y+shift], width=.278, orientation="h",
                marker_color=color, hovertemplate=desc+"<extra></extra>",
            ))
            label(fig, value/100, (y+shift)/3, "<b>"+num(value)+" %</b>",
                  color, 20, "left", xshift=6)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], showticklabels=False)
    fig.update_yaxes(visible=False, range=[0, 3])
    return fig


def controls(metrics):
    fig = frame(go.Figure(), 300, 385, 60, 62, 18)
    label(fig, -.60, 1.16, "<b>Что помогло регрессии на ExAIS</b>", size=23, anchor="left")
    label(fig, .97, 1.16, "F1, %", MUTED, 21, "right")
    for i, (stage, name, color) in enumerate([
        ("transfer", "Только данные UCI", INDIGO),
        ("fixed_tfidf_20", "Новые SMS, старый словарь", ROSE),
        ("local_20", "Новые SMS, новый словарь", BERRY),
    ]):
        y = 2.5-i
        value = float(metrics[stage, "logreg"]["f1"])*100
        label(fig, -.035, y/3, name, anchor="right")
        fig.add_trace(go.Bar(
            x=[value], y=[y], width=.58, orientation="h", marker_color=color,
            hovertemplate=name+"<br>F1 = %{x:.2f} %<extra></extra>",
        ))
        text_color = PLUM if color == ROSE else color
        label(fig, value/100, y/3, "<b>"+num(value, 2)+" %</b>", text_color, 22, "left", xshift=8)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(range=[0, 100], visible=False)
    fig.update_yaxes(range=[0, 3], visible=False)
    return fig


def adaptation(metrics):
    fig = frame(go.Figure(), 355, 88, 54, 68, 71)
    stages = ("transfer", "local_20", "local_40", "local_60", "local_80")
    label(fig, -.04, 1.18, "<b>F1 на ExAIS, %</b>", size=22, anchor="left")
    label(fig, .29, 1.18, "◆  Наивный Байес", INDIGO, 20, "left")
    label(fig, .61, 1.18, "●  Логистическая регрессия", BERRY, 20, "left")
    label(fig, .5, -.224, "Среднее число SMS из ExAIS, добавленных при обучении", MUTED, 20)
    counts = [float(metrics[s, "logreg"]["local_mean"]) for s in stages]
    for model, color, name in [("bayes", INDIGO, "Байес"), ("logreg", BERRY, "Регрессия")]:
        values = [100*float(metrics[s, model]["f1"]) for s in stages]
        fig.add_trace(go.Scatter(
            x=list(range(5)), y=values, mode="lines+markers",
            marker=dict(size=15, symbol="diamond" if model == "bayes" else "circle",
                        line=dict(width=1.5, color="white")),
            line=dict(width=4.5, color=color, dash="dot" if model == "bayes" else "solid"),
            customdata=counts, hovertemplate=name+"<br>В среднем %{customdata} SMS"
            "<br>F1 = %{y:.2f} %<extra></extra>",
        ))
        for i, v in enumerate(values):
            label(fig, (i+.27)/4.54, (v-33)/63, "<b>"+num(v)+"</b>", color, 21,
                  yshift=-20 if model == "bayes" else 21)
    fig.update_yaxes(range=[33, 96], tickvals=[40, 50, 60, 70, 80, 90],
                     tickfont=dict(size=19, color=MUTED), showgrid=True, gridcolor=GRID)
    fig.update_xaxes(range=[-.27, 4.27], showgrid=False, tickvals=list(range(5)),
                     ticktext=[f"{n:,.0f}".replace(",", " ") for n in counts])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true", help="Вместо PNG собрать интерактивный HTML")
    args = parser.parse_args()
    m = {(r["scenario"], r["model"]): r for r in read_rows("metrics.csv")}
    w = {(r["dataset"], r["word"]): r for r in read_rows("words.csv")}
    figures = {"transfer": transfer(m), "prevalence": prevalence(m),
               "words": words(w), "cutoff": cutoff(read_rows("thresholds.csv")),
               "controls": controls(m), "adaptation": adaptation(m)}
    if args.html:
        chunks = ['<!doctype html><html lang="ru"><meta charset="utf-8">',
                  '<title>Перенос SMS-фильтра</title><body style="max-width:1080px;margin:auto">']
        for i, fig in enumerate(figures.values()):
            chunks.append(fig.to_html(full_html=False, include_plotlyjs=(i == 0),
                                      config={"displaylogo": False}))
        (ROOT / "interactive.html").write_text("\n".join(chunks)+"</body></html>", encoding="utf-8")
    else:
        folder = ROOT / "figures"
        folder.mkdir(exist_ok=True)
        graphs = list(figures.values())
        pio.write_images(
            graphs, [str(folder/f"{key}.png") for key in figures], scale=2,
            width=[g.layout.width for g in graphs], height=[g.layout.height for g in graphs],
        )


if __name__ == "__main__":
    main()
