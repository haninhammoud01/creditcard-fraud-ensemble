"""Interactive demo: fraud prediction and the effect of class imbalance."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from shiny import App, reactive, render, ui
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE.parent / "models" / "v2"

scaler = json.loads((MODEL_DIR / "scaler.json").read_text())
FEATURES = scaler["features"]
MEAN, SCALE = np.array(scaler["mean"]), np.array(scaler["scale"])
model = XGBClassifier()
model.load_model(str(MODEL_DIR / "xgb_tuned.ubj"))

SAMPLE = pd.read_csv(BASE / "data" / "sample.csv")
SCORES = pd.read_csv(BASE / "data" / "test_scores.csv")
POS = SCORES.loc[SCORES["y"] == 1, "score"].to_numpy()
NEG = SCORES.loc[SCORES["y"] == 0, "score"].to_numpy()
N_FRAUD = int((SAMPLE["Class"] == 1).sum())
N_NORMAL = len(SAMPLE) - N_FRAUD

KEY = ["Amount", "V14", "V4", "V12", "V10"]
GREEN, RED, BLUE, NEUTRAL = "#198754", "#dc3545", "#0d6efd", "#212529"
PREVALENCES = {
    "0.00173": "0.173% (original dataset)",
    "0.01": "1%",
    "0.1": "10%",
    "0.5": "50% (this balanced dataset)",
}


def scale(X):
    return (X - MEAN) / SCALE


def proba_batch(row, shifts):
    base = row[FEATURES].astype(float).to_numpy()
    X = np.tile(base, (len(shifts), 1))
    X[:, FEATURES.index("V14")] += shifts
    return model.predict_proba(pd.DataFrame(scale(X), columns=FEATURES))[:, 1]


def predict_proba(row, shift=0.0):
    return float(proba_batch(row, np.array([shift]))[0])


def contributions(row, shift):
    """TreeSHAP values (log-odds) from XGBoost itself."""
    x = row[FEATURES].astype(float).to_numpy().copy()
    x[FEATURES.index("V14")] += shift
    dm = xgb.DMatrix(pd.DataFrame(scale(x[None, :]), columns=FEATURES))
    c = model.get_booster().predict(dm, pred_contribs=True)[0][:-1]
    return pd.Series(c, index=FEATURES)


def at_prevalence(threshold, prevalence):
    """Expected metrics when the balanced test set is reweighted to `prevalence`."""
    tpr = float((POS >= threshold).mean())
    fpr = float((NEG >= threshold).mean())
    tp, fp = tpr * prevalence, fpr * (1 - prevalence)
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    f1 = 2 * precision * tpr / (precision + tpr) if tp > 0 else 0.0
    return {
        "precision": precision,
        "recall": tpr,
        "f1": f1,
        "alerts": 1e5 * (tp + fp),
        "false_alarms": 1e5 * fp,
        "missed": 1e5 * prevalence * (1 - tpr),
    }


def card(title, value, color, sub, bar=None):
    kids = [
        ui.div(title, class_="text-muted small"),
        ui.div(value, style=f"font-size:2rem;font-weight:600;color:{color};"),
    ]
    if bar is not None:
        kids.append(ui.div(
            ui.div(style=f"width:{bar * 100:.1f}%;height:100%;background:{color};border-radius:4px;"),
            style="height:8px;background:#e9ecef;border-radius:4px;margin:4px 0;"))
    kids.append(ui.div(sub, class_="text-muted small"))
    return ui.card(*kids)


def row_choices(idx):
    return {str(i): f"Transaction #{i}" for i in idx}


def pct(v):
    return "n/a" if v != v else f"{v:.1%}"


app_ui = ui.page_navbar(
    ui.nav_panel(
        "Predict",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_radio_buttons(
                    "filter", "Show transactions",
                    {"all": "All", "1": "Fraud only", "0": "Normal only"}, selected="all"),
                ui.input_select("row", "Transaction", row_choices(SAMPLE.index)),
                ui.input_slider("shift", "What-if: shift V14 by", -5, 5, 0, step=0.1),
                ui.p(f"{len(SAMPLE)} sample transactions ({N_FRAUD} fraud, {N_NORMAL} normal). "
                     "V14 is the most important feature of the tuned XGBoost model.",
                     class_="text-muted"),
                open="always",
            ),
            ui.output_ui("cards"),
            ui.p("V1-V28 are anonymized PCA components, so they have no direct real-world "
                 "meaning. In the contribution chart, red bars push the fraud probability up "
                 "and blue bars push it down.", class_="text-muted small"),
            ui.layout_columns(
                ui.output_plot("whatif_plot", height="320px"),
                ui.output_plot("contrib_plot", height="320px"),
                col_widths=(6, 6),
            ),
            ui.output_table("features"),
        ),
    ),
    ui.nav_panel(
        "Imbalance simulator",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_slider("threshold", "Decision threshold", 0.01, 0.99, 0.5, step=0.01),
                ui.input_select("prevalence", "Fraud prevalence", PREVALENCES,
                                selected="0.00173"),
                ui.p("Expected values: the balanced test set is reweighted to the "
                     "chosen prevalence.", class_="text-muted"),
                open="always",
            ),
            ui.output_ui("settings"),
            ui.output_ui("metric_cards"),
            ui.output_plot("prevalence_plot", height="360px"),
            ui.output_ui("tradeoff"),
        ),
    ),
    title="Credit Card Fraud Detection",
)


def server(input, output, session):
    @reactive.effect
    @reactive.event(input.filter)
    def _update_rows():
        if input.filter() == "all":
            idx = SAMPLE.index
        else:
            idx = SAMPLE.index[SAMPLE["Class"] == int(input.filter())]
        ui.update_select("row", choices=row_choices(idx))

    @reactive.calc
    def current_row():
        return SAMPLE.iloc[int(input.row())]

    @render.ui
    def cards():
        row, shift = current_row(), input.shift()
        p, p0 = predict_proba(row, shift), predict_proba(row, 0.0)
        pred, base, truth = p >= 0.5, p0 >= 0.5, row["Class"] == 1
        label = lambda f: "FRAUD" if f else "NORMAL"
        color = lambda f: RED if f else GREEN
        note = "decision changed by the shift" if pred != base else "same decision as baseline"
        return ui.layout_columns(
            card("Fraud probability", f"{p:.1%}", color(pred),
                 f"Baseline (shift 0): {p0:.1%}", bar=p),
            card("Model prediction", label(pred), color(pred),
                 f"Baseline: {label(base)} - {note}"),
            card("Actual label", label(truth), color(truth),
                 "Ground truth of this transaction"),
            col_widths=(4, 4, 4),
        )

    @render.plot
    def whatif_plot():
        row, shift = current_row(), input.shift()
        grid = np.linspace(-5, 5, 41)
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(grid, proba_batch(row, grid))
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.scatter([0], [predict_proba(row, 0.0)], color="gray", zorder=3, label="baseline")
        ax.scatter([shift], [predict_proba(row, shift)], color=RED, zorder=3, label="current")
        ax.set(xlabel="V14 shift", ylabel="Fraud probability", ylim=(-0.02, 1.02),
               title="What-if: V14 sensitivity")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    @render.plot
    def contrib_plot():
        c = contributions(current_row(), input.shift())
        top = c.reindex(c.abs().sort_values(ascending=False).index[:8])[::-1]
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.barh(top.index, top.values, color=[RED if v > 0 else BLUE for v in top.values])
        ax.axvline(0, color="black", lw=0.8)
        for i, v in enumerate(top.values):
            ax.text(v, i, f" {v:+.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8)
        ax.margins(x=0.18)
        ax.set(xlabel="Log-odds contribution (positive = toward fraud)",
               title="Top 8 feature contributions")
        fig.tight_layout()
        return fig

    @render.table
    def features():
        row, shift = current_row(), input.shift()
        normal = SAMPLE[SAMPLE["Class"] == 0][KEY].mean()
        fraud = SAMPLE[SAMPLE["Class"] == 1][KEY].mean()

        def val(f):
            v = row[f]
            return f"{v:.2f} -> {v + shift:.2f}" if f == "V14" and shift else f"{v:.2f}"

        return pd.DataFrame({
            "Feature": KEY,
            "This transaction": [val(f) for f in KEY],
            "Sample mean (normal)": normal.round(2).values,
            "Sample mean (fraud)": fraud.round(2).values,
        })

    @render.ui
    def settings():
        return ui.p(ui.tags.b("Simulating: "),
                    f"fraud prevalence {float(input.prevalence()):.3%} | "
                    f"decision threshold {input.threshold():.2f}")

    @render.ui
    def metric_cards():
        m = at_prevalence(input.threshold(), float(input.prevalence()))
        prec_bar = None if m["precision"] != m["precision"] else m["precision"]
        return ui.TagList(
            ui.layout_columns(
                card("Precision", pct(m["precision"]), BLUE,
                     "share of alerts that are real fraud", bar=prec_bar),
                card("Recall", pct(m["recall"]), BLUE,
                     "share of fraud that is caught", bar=m["recall"]),
                card("F1", f"{m['f1']:.3f}", BLUE,
                     "harmonic mean of precision and recall"),
                col_widths=(4, 4, 4),
            ),
            ui.layout_columns(
                card("Alerts per 100k", f"{m['alerts']:,.0f}", NEUTRAL,
                     "transactions flagged as fraud"),
                card("False alarms per 100k", f"{m['false_alarms']:,.0f}",
                     RED if m["false_alarms"] >= 1 else GREEN,
                     "normal transactions wrongly flagged"),
                card("Frauds missed per 100k", f"{m['missed']:,.1f}",
                     RED if m["missed"] >= 0.5 else GREEN,
                     "frauds that slip through"),
                col_widths=(4, 4, 4),
            ),
        )

    @render.plot
    def prevalence_plot():
        th = input.threshold()
        cur = float(input.prevalence())
        x = np.logspace(-4, np.log10(0.5), 200)
        y = [at_prevalence(th, p)["precision"] for p in x]
        cur_p = at_prevalence(th, cur)["precision"]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, y)
        if cur_p == cur_p:
            ax.vlines(cur, 0, cur_p, color=RED, ls="--", lw=1)
            ax.hlines(cur_p, x.min(), cur, color=RED, ls="--", lw=1)
            ax.scatter([cur], [cur_p], color=RED, zorder=3)
            right = cur > 0.05
            ax.annotate(f"{cur:.3%} fraud | precision {cur_p:.2f}", (cur, cur_p),
                        textcoords="offset points", xytext=(-10 if right else 10, -18),
                        ha="right" if right else "left", color=RED)
        ax.set_xscale("log")
        ax.set(xlabel="Fraud prevalence", ylabel="Precision", ylim=(0, 1.02),
               title=f"Precision vs. prevalence at threshold {th:.2f}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    @render.ui
    def tradeoff():
        th, cur = input.threshold(), float(input.prevalence())
        m = at_prevalence(th, cur)
        low = at_prevalence(th, 1e-4)["precision"]
        share = m["false_alarms"] / m["alerts"] if m["alerts"] else 0.0
        low_txt = "n/a" if low != low else f"{low:.2f}"
        return ui.p(
            f"At {cur:.3%} fraud prevalence, about {share:.0%} of the alerts raised are false alarms. "
            "Precision falls as fraud gets rarer because the false-positive rate applies to a "
            f"much larger pool of normal transactions: at 0.01% prevalence this threshold would "
            f"give a precision of {low_txt}. Raising the threshold cuts false alarms but risks "
            "missing fraud.",
            class_="text-muted")


app = App(app_ui, server)

