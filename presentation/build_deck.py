"""Build the 20-minute presentation deck from the project's figures.

    pip install python-pptx
    python presentation/build_deck.py

Every slide carries a speaking script in its notes. Formulas are typeset with
matplotlib and placed as images.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FORM = Path(__file__).resolve().parent / "formulas"
FORM.mkdir(exist_ok=True)
OUT = Path(__file__).resolve().parent / "MAT422_presentation_20min.pptx"

INK, MUTED = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x5B, 0x61, 0x6B)
ACCENT, ACCENT_DK = RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0x1F, 0x6F, 0x66)
SOFT, WHITE = RGBColor(0xEE, 0xF4, 0xF3), RGBColor(0xFF, 0xFF, 0xFF)
GOOD, WARN, BAD = RGBColor(0xD9, 0xEE, 0xE1), RGBColor(0xFB, 0xEB, 0xC8), RGBColor(0xF6, 0xD5, 0xCF)
SECTIONS = ["Problem", "Methods", "Experiments", "Results", "Discussion"]

plt.rcParams["mathtext.fontset"] = "stix"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
counter = [0]
words = []
PFIG = {}  # filled by deck_figures() below
SCRIPT = []  # (slide number, title, speaking script), written to script.md
WPM = 150


def formula(name, tex, size=30):
    path = FORM / f"{name}.png"
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=size, color="#1a1a1a")
    fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    return path


def deck_figures():
    """Single-panel versions of the E1 figures for the slides.

    The report's figures show two masking schemes side by side. The talk only
    describes the masks that follow the real missing patterns ("empirical"),
    so the slides show that panel alone, drawn from the same result tables.
    """
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    tables = ROOT / "results" / "tables"
    grey, yellow, orange, red, green, blue = "#8a9099", "#d9a200", "#f58518", "#e4572e", "#2a9d8f", "#4c78a8"
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    sweep = pd.read_csv(tables / "e1_validation_sweep.csv")
    sw = sweep[sweep.mechanism == "empirical"].set_index("method")["nrmse"]

    def reference_lines(ax, sw, x):
        """Mean and EM as labelled reference lines, so they are not told apart by colour alone."""
        ax.axhline(sw["mean"], color="#444444", ls="--", lw=1.4, label="Mean imputation")
        ax.axhline(sw["em_raw"], color=green, ls=":", lw=2.2, label="EM")
        ax.annotate("Mean imputation", (x, sw["mean"]), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=10, color="#1a1a1a")
        ax.annotate("EM", (x, sw["em_raw"]), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=10, color="#1a1a1a")

    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    ranks = list(range(1, 8))
    ax.plot(ranks, [sw[f"svd_raw_r{r}"] for r in ranks], "o-", color=yellow, lw=2, label="SVD, raw scale")
    ax.plot(ranks, [sw[f"svd_std_r{r}"] for r in ranks], "o-", color=red, lw=2, label="SVD, standardized")
    reference_lines(ax, sw, x=6.3)
    ax.set_xlabel("SVD rank r")
    ax.set_ylabel("Normalized RMSE (lower is better)")
    ax.grid(axis="y", color="#e6e8eb", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out / "rank_sweep.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    soft = sorted(m for m in sw.index if m.startswith("svd_soft_l"))
    ax.plot([int(m.split("_l")[1]) / 100 for m in soft], [sw[m] for m in soft], "o-", color=red, lw=2, label="SVD Soft-Impute")
    ax.axhline(sw[[m for m in sw.index if m.startswith("svd_std_r")]].min(), color=orange, ls="-.", lw=1.8,
               label="Best rank-truncated SVD")
    reference_lines(ax, sw, x=0.8)
    ax.set_xlabel("Shrinkage λ as a fraction of the largest singular value")
    ax.set_ylabel("Normalized RMSE (lower is better)")
    ax.grid(axis="y", color="#e6e8eb", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out / "soft_sweep.png", dpi=170)
    plt.close(fig)

    summ = pd.read_csv(tables / "e1_reconstruction_summary.csv")
    summ = summ[summ.mechanism == "empirical"]

    def style(name):
        if name.startswith("EM"):
            return "EM (maximum likelihood)", green
        if name.startswith("SVD Soft"):
            return "SVD Soft-Impute", red
        if "standardized" in name:
            return "SVD rank-truncated, standardized", orange
        if "raw scale" in name:
            return "SVD rank-truncated, raw scale (plan)", yellow
        if name.startswith("kNN"):
            return "kNN (k = 25)", blue
        return name + " imputation", "#c4c7cc" if name == "Median" else grey

    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    labels, colors = zip(*[style(m) for m in summ["method"]])
    ax.barh(labels, summ["nrmse_mean"], xerr=summ["nrmse_sd"], color=colors, height=0.72,
            error_kw={"lw": 1, "capsize": 3, "ecolor": "#444"})
    for i, (v, r) in enumerate(zip(summ["nrmse_mean"], summ["pct_reduction_vs_mean"])):
        change = "" if abs(r) < 1e-9 else f"   ({-r:+.1f}% vs mean)"
        ax.text(0.015, i, f"{v:.3f}{change}", va="center", fontsize=11, color="#1a1a1a")
    ax.invert_yaxis()
    ax.set_xlabel("Normalized RMSE of hidden values (lower is better)")
    fig.tight_layout()
    fig.savefig(out / "nrmse.png", dpi=170)
    plt.close(fig)
    return {"rank": out / "rank_sweep.png", "soft": out / "soft_sweep.png", "nrmse": out / "nrmse.png"}


def text(slide, x, y, w, h, lines, size, bold=False, color=INK, gap=6, align=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
        p.space_after = Pt(gap)
    return tb


def bullets(slide, x, y, w, h, items, size=20, gap=10):
    return text(slide, x, y, w, h, ["•  " + b for b in items], size, gap=gap)


def picture(slide, path, x, y, w, h):
    """Place an image inside the box (x, y, w, h), centred, keeping its aspect ratio."""
    pw, ph = Image.open(path).size
    iw = min(w, h * pw / ph)
    ih = iw * ph / pw
    slide.shapes.add_picture(str(path), Inches(x + (w - iw) / 2), Inches(y + (h - ih) / 2), Inches(iw), Inches(ih))


def note(slide, script):
    slide.notes_slide.notes_text_frame.text = script
    words.append(len(script.split()))
    title = next(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip())
    SCRIPT.append((counter[0], title, script))


def band_slide():
    counter[0] += 1
    s = prs.slides.add_slide(BLANK)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.3))
    band.fill.solid()
    band.fill.fore_color.rgb = ACCENT
    band.line.fill.background()
    return s


def base(title, section, script):
    counter[0] += 1
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.2), prs.slide_height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    text(s, 0.6, 0.35, 12.2, 0.9, [title], 30, bold=True)
    x = 0.6
    for name in SECTIONS:  # shows which part of the talk the slide belongs to
        on = name == section
        text(s, x, 6.98, 1.7, 0.35, [name], 11, bold=on, color=ACCENT_DK if on else RGBColor(0xB5, 0xBA, 0xC2))
        x += 1.45
    text(s, 12.1, 6.98, 0.9, 0.35, [str(counter[0])], 11, color=MUTED, align=PP_ALIGN.RIGHT)
    note(s, script)
    return s


def fig_slide(title, section, image, items, script, box_h=3.7, size=17):
    s = base(title, section, script)
    picture(s, image if isinstance(image, Path) else FIG / image, 0.6, 1.3, 12.1, box_h)
    bullets(s, 0.6, 1.3 + box_h + 0.15, 12.1, 1.7, items, size, gap=5)
    return s


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.42, fills=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = shape.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            para = c.text_frame.paragraphs[0]
            run = para.runs[0] if para.runs else para.add_run()
            run.font.size, run.font.name = Pt(size), "Calibri"
            run.font.bold = i == 0
            run.font.color.rgb = WHITE if i == 0 else INK
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = ACCENT_DK
            elif fills and (i, j) in fills:
                c.fill.fore_color.rgb = fills[(i, j)]
            else:
                c.fill.fore_color.rgb = WHITE if i % 2 else SOFT
    return t


def box(slide, x, y, w, h, label, fill=SOFT, size=14):
    b = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = fill
    b.line.color.rgb = ACCENT
    b.line.width = Pt(1.25)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        r.font.size, r.font.color.rgb, r.font.name, r.font.bold = Pt(size), INK, "Calibri", i == 0


def arrow(slide, x, y, w=0.45, h=0.3):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = ACCENT
    a.line.fill.background()


PFIG.update(deck_figures())

# ============================================================ 1 title
s = band_slide()
text(s, 0.9, 1.9, 11.5, 1.4, ["How Much Does Zero-Handling Matter?"], 46, bold=True)
text(s, 0.9, 3.3, 11.5, 1.0, ["Mean, kNN, SVD and EM imputation on the Pima Indians Diabetes dataset"], 24, color=MUTED)
text(s, 0.9, 5.1, 11.5, 1.3, ["Edwin Huang", "MAT 422: Mathematical Methods in Data Science, Fall 2026",
                              "AI-assisted modeling project (agent: Claude Code)  |  github.com/ehuangasu/MAT422project"],
     18, color=MUTED, gap=4)
note(s, "Hi, I'm Edwin Huang, and this is my MAT 422 term project. I worked with the Pima Indians Diabetes dataset. The "
        "dataset has a lot of missing values that are recorded as zeros, and different papers deal with them in "
        "different ways. My project looks at how much that choice matters. I did the AI-agent track of the project and "
        "used Claude Code as the agent. I'll talk about how that went near the end.")

# ============================================================ 2 outline
s = base("Outline", "Problem",
         "This is the outline. I'll start with the problem and my hypotheses. Then I'll go over the methods, which are SVD "
         "imputation and maximum likelihood with the EM algorithm, both from this course. After that I'll explain how the "
         "experiments were set up, go through the results for each one, and finish with how I used the AI agent, the "
         "limitations, and my conclusions. The whole talk is about twenty minutes.")
rows = [["Part", "What it covers", "Slides", "Time"],
        ["1  Problem", "The dataset, the zeros, research questions and hypotheses", "3 to 6", "3 min"],
        ["2  Methods", "Baselines, SVD imputation, EM imputation, testing the code", "7 to 10", "4 min"],
        ["3  Experiments", "Design of experiments E1 to E4", "11", "1 min"],
        ["4  Results", "E1 to E4 results and a summary", "12 to 21", "8 min"],
        ["5  Discussion", "AI agent, limitations, conclusions, questions", "22 to 26", "4 min"]]
table(s, 0.9, 1.7, 11.5, rows, [2.0, 6.7, 1.4, 1.4], size=17, row_h=0.62)

# ============================================================ 3 dataset
fig_slide("The Pima Indians Diabetes Dataset", "Problem", "eda_missingness.png",
          ["768 women, 8 clinical measurements, 268 with diabetes.",
           "Zeros in glucose, blood pressure, skin thickness, insulin and BMI are missing values.",
           "Insulin is missing in 48.7% of rows, skin thickness in 29.6%. Only 392 rows are complete."],
          "The dataset has eight measurements for 768 women, including glucose, blood pressure, BMI and insulin, and "
          "whether each woman developed diabetes. The file has no blank entries, but five of the columns have zeros that "
          "are not possible. A blood pressure or a BMI of zero is not a real measurement, so these are missing values. The "
          "chart on the left shows how many there are. Insulin is zero in almost half of the rows and skin thickness in "
          "about thirty percent. Altogether there are 652 of these zeros, and only 392 of the 768 rows have none.")

# ============================================================ 4 other papers
s = base("How Other Papers Handle the Zeros", "Problem",
         "Papers that use this dataset handle the zeros in different ways. Olaniyi and Khashman keep them as real "
         "values. The example paper for this course, by Rajendra and Latifi, replaces them with the column mean, and it "
         "does this before splitting the data into training and test sets, so the test data is used in preprocessing. "
         "Other papers use the median. The accuracies these papers report for standard classifiers are between about 74 "
         "and 79 percent, so they differ by a few points. The handling of the zeros could be part of that difference, and "
         "I wanted to measure how large its effect is.")
rows = [["Study", "Handling of zeros", "Evaluation", "Reported accuracy"],
        ["Olaniyi & Khashman (2014)", "kept as real values", "one split", "82% (neural network)"],
        ["Rajendra & Latifi (2021), example paper", "column mean, before splitting", "one 70:30 split", "74.0% (logistic regression)"],
        ["Mujumdar & Vaidehi (2019)", "imputed, method not named", "one random split", "76% (logistic regression)"],
        ["Maniruzzaman et al. (2018)", "median or group median", "cross-validation", "(imputation study)"]]
table(s, 0.6, 1.5, 12.1, rows, [3.9, 3.3, 2.2, 2.7], size=15, row_h=0.6)
bullets(s, 0.6, 4.8, 12.1, 1.8,
        ["Reported accuracies for standard classifiers are between about 74% and 79%.",
         "Goal of this project: measure the effect of the imputation method under one evaluation protocol."], 19)

# ============================================================ 5 hypotheses
s = base("Research Questions and Hypotheses", "Problem",
         "I had two questions. The first is about reconstruction: if I hide a value that I know, how close does each "
         "method get? The second is about prediction: does a better imputation method give a better classifier? I wrote "
         "four hypotheses in my research plan in October, before I had any code. H1 is that SVD and EM reduce the "
         "reconstruction error by more than 15 percent compared to the mean. H2 is that the imputation method changes "
         "the AUC by less than 0.02. H3 is that indicator features for missing values do not help. H4 is that the "
         "feature selection gain in the example paper is within noise. Before the results, think about which of these "
         "you expect to hold.")
rows = [["", "Question", "Hypothesis"],
        ["H1", "Do SVD and EM reconstruct hidden values better than the mean?", "RMSE is reduced by more than 15%"],
        ["H2", "Does the imputation method change classification?", "Test AUC differs by less than 0.02 across imputers"],
        ["H3", "Do indicator features for missing values help?", "No significant change in AUC or accuracy"],
        ["H4", "Does the example paper's feature-selection gain (0.740 to 0.753) hold?", "95% confidence interval of the gain includes zero"]]
table(s, 0.6, 1.5, 12.1, rows, [0.8, 6.3, 5.0], size=17, row_h=0.72)
text(s, 0.6, 5.4, 12.1, 0.8, ["Written in the research plan on October 25, before any code or results."], 19, color=MUTED)

# ============================================================ 6 mechanism
s = base("Why Are the Values Missing?", "Problem",
         "Before choosing a method I looked at whether the values are missing at random, since the methods make "
         "assumptions about that. This table compares the women with missing insulin to the women with recorded insulin. "
         "The women with missing insulin are about five years older on average and have had more pregnancies, so the "
         "values are not missing completely at random. Glucose is about the same in both groups, and the diabetes rate "
         "is also not significantly different. So the missingness depends on features that are observed, and it does not "
         "seem to be related to the outcome. This is relevant to H3 later.")
rows = [["", "Insulin missing (374 rows)", "Insulin recorded (394 rows)", "Significant difference?"],
        ["Age (years)", "35.8", "30.8", "yes (p < 0.0001)"],
        ["Pregnancies", "4.4", "3.3", "yes (p < 0.0001)"],
        ["Blood pressure (mm Hg)", "74.4", "70.7", "yes (p < 0.0001)"],
        ["Glucose (mg/dL)", "120.7", "122.6", "no (p = 0.39)"],
        ["Diabetes rate", "36.9%", "33.0%", "no (p = 0.29)"]]
fills = {(1, 3): WARN, (2, 3): WARN, (3, 3): WARN, (4, 3): GOOD, (5, 3): GOOD}
table(s, 0.6, 1.5, 12.1, rows, [3.0, 3.1, 3.1, 2.9], size=17, row_h=0.56, fills=fills)
bullets(s, 0.6, 5.1, 12.1, 1.6,
        ["Not missing completely at random: missingness depends on age and number of pregnancies.",
         "Missingness is not significantly related to the diabetes outcome."], 19)

# ============================================================ 7 baselines
s = base("Baseline Methods", "Methods",
         "The baseline is mean imputation, where each missing value is replaced by the mean of its column. The mean is "
         "the constant with the smallest squared error, but it does not use any of the other features. It also changes "
         "the data. If a fraction m of a column is missing, the correlation between that column and another feature is "
         "multiplied by the square root of one minus m. For insulin, m is 0.487, and the correlation between glucose and "
         "insulin is 0.58, so the formula gives 0.42. I checked this on the mean-filled data and got 0.42, and the heat "
         "map in the example paper shows 0.40. I also used the median, and k nearest neighbours, which fills a value "
         "with the average from the most similar patients.")
bullets(s, 0.6, 1.4, 12.1, 1.6,
        ["Mean imputation: replace each missing value with the column mean. Does not use the other features.",
         "If a fraction m of a column is missing, its correlation with another feature z is reduced:"], 20)
picture(s, formula("atten", r"\mathrm{corr}(x^{\mathrm{imp}},\,z)=\sqrt{1-m}\;\,\mathrm{corr}(x,\,z)"), 0.6, 2.95, 12.1, 0.8)
picture(s, formula("atten_num", r"\mathrm{glucose,\ insulin:}\quad 0.58\times\sqrt{1-0.487}=0.42", 26), 0.6, 3.85, 12.1, 0.7)
bullets(s, 0.6, 4.8, 12.1, 1.9,
        ["Measured on the mean-filled data: 0.42. Heat map in the example paper: 0.40.",
         "Other baselines: median imputation, and kNN imputation (average of the k most similar patients)."], 20)

# ============================================================ 8 SVD
s = base("SVD Imputation", "Methods",
         "The first method from the course is SVD imputation, based on the low-rank approximation from Section 1.4. If "
         "the features depend on a few underlying factors, the data matrix is close to low rank. By the Eckart-Young "
         "theorem, the best rank r approximation is the truncated SVD. Because the matrix has missing entries, the "
         "method is iterative. The missing entries are filled with the column means, the rank r SVD is computed, and "
         "only the missing entries are replaced with the reconstruction. This repeats until the values stop changing. I "
         "also used Soft-Impute, which subtracts a value lambda from every singular value instead of keeping only the "
         "first r.")
bullets(s, 0.6, 1.3, 12.1, 0.9, ["Eckart-Young theorem (Section 1.4): the truncated SVD is the best rank-r approximation."], 20)
picture(s, formula("eckart", r"Z_r=\sum_{k\leq r}\sigma_k\,u_k v_k^{T}\;=\;\mathrm{argmin}_{\,\mathrm{rank}(B)\leq r}\;\|Z-B\|_F"),
        0.6, 1.9, 12.1, 0.95)
bullets(s, 0.6, 3.05, 12.1, 0.9, ["Iteration: keep the observed entries, replace the missing entries with the rank-r reconstruction."], 20)
picture(s, formula("iter", r"Z^{(t+1)}=P_{\Omega}(Z)+P_{\Omega}^{\perp}\left(Z^{(t)}_r\right)"), 0.6, 3.65, 12.1, 0.8)
bullets(s, 0.6, 4.65, 12.1, 0.9, ["Soft-Impute: subtract λ from every singular value instead of truncating."], 20)
picture(s, formula("soft", r"S_{\lambda}(Z)=U\,\mathrm{diag}\left((\sigma_k-\lambda)_+\right)V^{T}"), 0.6, 5.25, 12.1, 0.8)

# ============================================================ 9 EM
s = base("EM Imputation (Maximum Likelihood)", "Methods",
         "The second method uses maximum likelihood from Section 2.4. I assume each row comes from a multivariate normal "
         "distribution with mean mu and covariance Sigma. With missing values there is no closed form for the "
         "estimates, so I use the EM algorithm. In the E-step, the missing values in each row are replaced by their "
         "expected value given the observed values, which is the first formula. The matrix in that formula is the "
         "regression coefficients of the missing features on the observed ones, so this step is a linear regression on "
         "the features observed in that row. In the M-step, mu and Sigma are updated, with an extra term C for the "
         "uncertainty in the imputed values. The log-likelihood increases at every iteration, and on this dataset it "
         "converged in 14 iterations.")
bullets(s, 0.6, 1.3, 12.1, 0.9, ["Model: each row is N(μ, Σ). E-step: expected value of the missing entries given the observed entries."], 20)
picture(s, formula("estep", r"\hat{x}_M=\mu_M+\Sigma_{MO}\,\Sigma_{OO}^{-1}\,(x_O-\mu_O)", 32), 0.6, 1.95, 12.1, 0.9)
bullets(s, 0.6, 3.05, 12.1, 0.9, ["This is a linear regression of the missing features on the observed features."], 20)
bullets(s, 0.6, 3.8, 12.1, 0.9, ["M-step: update μ and Σ. C is the conditional covariance of the imputed entries."], 20)
picture(s, formula("mstep", r"\mu=\frac{1}{n}\sum_i \hat{x}_i\,,\qquad \Sigma=\frac{1}{n}\sum_i\left[(\hat{x}_i-\mu)(\hat{x}_i-\mu)^{T}+C_i\right]", 28),
        0.6, 4.45, 12.1, 1.1)
bullets(s, 0.6, 5.75, 12.1, 0.9, ["The log-likelihood increases at every iteration. Converged in 14 iterations on the full dataset."], 20)

# ============================================================ 10 testing
s = base("Testing the Imputer Code", "Methods",
         "The SVD and EM imputers were written from scratch with numpy instead of using a library. To make sure they were "
         "correct, they were tested on synthetic data where the answer is known. For example, one test creates a matrix "
         "that is exactly rank 2, hides 20 percent of the entries, and checks that the SVD imputer recovers them. Another "
         "generates normal data with a known mean and covariance, hides 30 percent, and checks that EM recovers the "
         "parameters and that the log-likelihood never decreases. There are seven tests and they run each time the "
         "pipeline runs. One of them failed the first time, which I'll come back to.")
rows = [["Test on synthetic data", "Result"],
        ["SVD imputer recovers an exactly rank-2 matrix with 20% of entries hidden", "max error 0.00002"],
        ["SVD: imputing new rows gives the same values as the training completion", "gap 0.000001"],
        ["Soft-Impute: same check for new rows", "gap 4 x 10^-10"],
        ["Soft-Impute: small values of λ give the same completion", "difference 2 x 10^-10"],
        ["EM with no missing data equals the sample mean and covariance", "exact"],
        ["EM recovers the true mean and covariance; log-likelihood never decreases", "error under 3%"],
        ["Imputers do not change observed values and leave no missing values", "holds exactly"]]
table(s, 0.6, 1.45, 12.1, rows, [8.9, 3.2], size=17, row_h=0.55)
text(s, 0.6, 6.05, 12.1, 0.6, ["The first test failed on the first run (see slide 23)."], 19, color=MUTED)

# ============================================================ 11 design
s = base("Experiment Design", "Experiments",
         "There are four experiments. E1 measures reconstruction error. The true value is only known where a value was "
         "recorded, so I use the 392 complete rows, hide some of the values, impute them, and compare to the true values. "
         "This is repeated for 20 random masks, and the masks follow the missing patterns in the real data. E2 and E3 "
         "measure classification with 10-fold cross-validation repeated 10 times, using logistic regression and an SVM. "
         "E4 repeats the comparison from the example paper over 100 random 70:30 splits. In all of them the imputer, the "
         "scaler and the classifier are fit only on the training data. The tuning parameters were chosen on separate "
         "validation masks.")
box(s, 0.6, 1.5, 2.6, 1.15, "392 complete rows\ntrue values known")
arrow(s, 3.3, 1.93)
box(s, 3.85, 1.5, 2.6, 1.15, "Hide values\nreal missing patterns")
arrow(s, 6.55, 1.93)
box(s, 7.1, 1.5, 2.6, 1.15, "Impute\n7 methods")
arrow(s, 9.8, 1.93)
box(s, 10.35, 1.5, 2.35, 1.15, "Compare to truth\nRMSE, 20 masks", fill=GOOD)
text(s, 0.6, 2.75, 12.1, 0.4, ["E1: reconstruction"], 15, bold=True, color=ACCENT_DK)
box(s, 0.6, 3.45, 2.6, 1.15, "All 768 rows\nsplit into folds")
arrow(s, 3.3, 3.88)
box(s, 3.85, 3.45, 2.6, 1.15, "Fit imputer and scaler\non training fold only")
arrow(s, 6.55, 3.88)
box(s, 7.1, 3.45, 2.6, 1.15, "Train classifier\nLR and SVM")
arrow(s, 9.8, 3.88)
box(s, 10.35, 3.45, 2.35, 1.15, "Score held-out fold\nAUC, accuracy", fill=GOOD)
text(s, 0.6, 4.7, 12.1, 0.4, ["E2, E3: classification with 10 x 10-fold cross-validation.   E4: 100 random 70:30 splits."], 15,
     bold=True, color=ACCENT_DK)
bullets(s, 0.6, 5.3, 12.1, 1.5,
        ["SVD rank, shrinkage and k were chosen on 10 validation masks. Results are reported on 20 different masks.",
         "Paired comparisons use the Nadeau-Bengio corrected t-test because folds and splits share training rows."], 18, gap=6)

# ============================================================ 12 rank sweep
fig_slide("E1: Choosing the SVD Rank", "Results", PFIG["rank"],
          ["Raw scale (yellow): worse than mean imputation at almost every rank, because insulin has the largest values.",
           "Standardized (red): best at rank 2, about 6% better than the mean. Rank 3 and above is worse than the mean.",
           "A row with insulin and skin thickness missing has only 6 observed values, so higher ranks overfit."],
          "I'll start with choosing the rank for the SVD imputer. The x axis is the rank and the y axis is the "
          "reconstruction error on the validation masks. The dashed line is mean imputation. The yellow line is the SVD "
          "method on the raw data, as in my plan. It is worse than the mean at almost every rank, because insulin has "
          "much larger values than the other features. The red line standardizes the features first. Its best result is "
          "at rank 2, about 6 percent better than the mean, and for rank 3 and above it is worse than the mean. I think "
          "this is overfitting, since a row with insulin and skin thickness missing has only six observed values.",
          box_h=3.6)

# ============================================================ 13 soft sweep
fig_slide("E1: Soft-Impute", "Results", PFIG["soft"],
          ["Soft-Impute (red) has lower error than the best rank-truncated SVD (orange) and is close to EM (green).",
           "The error is the same for every λ from 0.05 to 0.30 of the largest singular value.",
           "For λ below the smallest singular value no singular value becomes zero, so the result has full rank (8)."],
          "Because the truncated SVD was overfitting, I added Soft-Impute, which shrinks the singular values. The red "
          "curve is its error for different values of lambda. It is much better than the truncated SVD and close to EM. "
          "The error is exactly the same for lambda from 0.05 to 0.30, which at first looked like a bug. It turned out "
          "that when lambda is smaller than the smallest singular value, none of the singular values become zero and "
          "lambda cancels out of the condition for the solution. So the completed matrix has full rank, and the "
          "improvement comes from the shrinkage, not from reducing the rank.", box_h=3.6)

# ============================================================ 14 E1 result
fig_slide("E1 Results: Reconstruction Error", "Results", PFIG["nrmse"],
          ["EM: 16.4% lower normalized RMSE than mean imputation, lower on all 20 masks. In original units: 14.2%.",
           "kNN: 15.0%. Soft-Impute: 14.2%. Rank-truncated SVD from the plan: 3.6%.",
           "H1 (more than 15%): not supported for SVD. For EM the result is close to 15% and depends on the metric."],
          "These are the final results for E1 on 20 new masks. Lower is better. EM has the lowest error, 16.4 percent "
          "lower than mean imputation, and it was lower on all 20 masks. kNN and Soft-Impute are close. The truncated SVD "
          "from my plan is only 3.6 percent better than the mean, so H1 is not supported for SVD. For EM, the 16.4 "
          "percent is for normalized RMSE, where each feature's error is divided by its standard deviation. In the "
          "original units, where insulin has the largest errors, the reduction is 14.2 percent. So for EM the result is "
          "right around the 15 percent threshold and depends on which version of RMSE is used. I also repeated this "
          "with values hidden completely at random, and the ranking of the methods was the same.")

# ============================================================ 15 size check
backup = lambda: fig_slide("Backup: Checking the Size of the E1 Improvement", "Results", "e1_per_feature.png",  # noqa: E731
          ["With one predictor of correlation r, the largest possible RMSE reduction is 1 - sqrt(1 - r²).",
           "Skin thickness from BMI (r = 0.66): 25% possible, EM got 23%.   Insulin from glucose (r = 0.58): 19% possible, EM got 14%.",
           "EM on log(insulin) had a higher error: the back-transformed value is a median, which is lower than the mean."],
          "I wanted to check whether an improvement of about 16 percent is reasonable. If one feature is predicted from "
          "another feature with correlation r, the largest possible reduction in RMSE is one minus the square root of one "
          "minus r squared. Skin thickness and BMI have a correlation of 0.66, which gives 25 percent, and EM got 23 "
          "percent. Insulin and glucose have a correlation of 0.58, which gives 19 percent, and EM got 14 percent. So the "
          "results are close to what the correlations allow. I also tried running EM on the log of insulin, because "
          "insulin is very skewed. The error was higher. The reason is that converting back from the log scale gives the "
          "median, which is lower than the mean for skewed data, and RMSE is minimized by the mean.", box_h=3.6)

# ============================================================ 16 spectrum
fig_slide("Why Low Rank Does Not Fit This Data", "Results", "eda_correlation_spectrum.png",
          ["Only three correlations are above 0.5: age and pregnancies, BMI and skin thickness, glucose and insulin.",
           "Cumulative variance of the singular components: 32%, 51%, 66%, 78%, 87%.",
           "EM uses the full covariance matrix, so it does not need the data to be low rank."],
          "This slide shows why the low-rank SVD did not work well here. The left side is the correlation matrix of the "
          "eight features for the complete rows. Only three pairs have a correlation above 0.5, which are age and "
          "pregnancies, BMI and skin thickness, and glucose and insulin. The right side shows how much variance each "
          "singular component explains. If the data were close to low rank, the first one or two components would "
          "explain most of the variance. Here the first two explain only 51 percent. So the data is not close to low "
          "rank, and a rank 2 approximation loses a lot of information. EM does not have this problem because it uses "
          "the full covariance matrix.", box_h=3.7)

# ============================================================ 17 E2
fig_slide("E2 Results: Classification", "Results", "e2_auc.png",
          ["Range of AUC across mean, median, kNN, SVD and EM: 0.0009 for logistic regression, 0.0025 for SVM.",
           "H2 (less than 0.02) is supported. The differences are smaller than the variation between CV repeats (about 0.004).",
           "Computing the mean on all rows before splitting, as in the example paper, changes AUC by 0.0001."],
          "E2 looks at whether the imputation method changes classification. Each point is the mean test AUC for one "
          "imputation method over 100 folds, for logistic regression on the left and the SVM on the right. The shaded "
          "band is the 0.02 range from my hypothesis. All five imputers give almost the same AUC. The range is 0.0009 "
          "for logistic regression and 0.0025 for the SVM, which is smaller than the variation between repeats of the "
          "cross-validation. So H2 is supported. Computing the mean on all rows before splitting, like the example "
          "paper, only changed the AUC by 0.0001.", box_h=3.6)

# ============================================================ 18 why
s = base("Why Better Imputation Did Not Improve Classification", "Results",
         "EM reconstructs the values better than the mean, but it did not improve classification. I think the reason "
         "comes from the E-step formula. The imputed insulin value is a linear function of the other features in the "
         "same row, such as glucose, BMI and age. The classifier already has those features, so the imputed value does "
         "not give it any new information. Mean imputation fills in a constant, which also adds no information. The "
         "part of insulin that would help the classifier is the part that cannot be predicted from the other features, "
         "and none of the imputation methods can recover that. This was also my reasoning for H2 in the plan.")
picture(s, formula("estep2", r"\hat{x}_{\mathrm{insulin}}=\mu+\Sigma_{MO}\,\Sigma_{OO}^{-1}\,(x_{\mathrm{observed}}-\mu_O)", 30), 0.6, 1.5, 12.1, 0.9)
bullets(s, 0.6, 2.8, 12.1, 3.6,
        ["The imputed value is a linear function of features the classifier already has (glucose, BMI, age, ...).",
         "It does not add new information for the classifier. A constant (the mean) does not either.",
         "The part of insulin that is not predictable from the other features cannot be recovered by imputation.",
         "For logistic regression and SVM on this dataset, mean imputation fit on the training data is sufficient."], 21, gap=14)

# ============================================================ 19 E3
fig_slide("E3 Results: Missing-Value Indicators", "Results", "e3_indicator_effect.png",
          ["Five 0/1 features were added, one for each column with zeros.",
           "AUC changed by about -0.002. With mean imputation, every confidence interval includes zero. H3 is supported.",
           "This agrees with slide 6: missingness is not significantly related to the diabetes outcome."],
          "E3 tests adding indicator features. For each of the five columns with zeros, I added a feature that is 1 if "
          "the value was missing and 0 otherwise. Each row in this figure is the change in AUC or accuracy after adding "
          "the indicators, with a 95 percent confidence interval. The changes are all close to zero. AUC went down "
          "slightly in every case. Accuracy went up a little for logistic regression and down a little for the SVM. With "
          "mean imputation all of the confidence intervals include zero, so H3 is supported. This matches what I showed "
          "on slide 6, where the diabetes rate was about the same for rows with missing and recorded values.", box_h=3.8)

# ============================================================ 20 E4 setup
s = base("E4: Replicating the Example Paper", "Results",
         "E4 is about the example paper. The authors create five new binary features, shown in the table. For example, "
         "NF1 is 1 if age is 30 or less and glucose is 140 or less. They keep eight of the thirteen features, which are "
         "shown in Figure 5 of their paper. On one 70:30 split, the accuracy of logistic regression goes from 0.7403 to "
         "0.7532, and they conclude that feature selection improves performance. The test set has 231 patients, so this "
         "is a change from 171 correct to 174 correct, a difference of 3 patients on a single split. To test this, I ran "
         "the same comparison with the same eight features on 100 random splits.")
rows = [["New feature", "Definition in the paper"],
        ["NF1", "age ≤ 30 and glucose ≤ 140"],
        ["NF2", "BMI ≤ 30"],
        ["NF3", "age ≤ 30 and pregnancies ≤ 3"],
        ["NF4", "glucose ≤ 140 and blood pressure ≤ 80"],
        ["NF5", "glucose ≤ 140 and BMI ≤ 45"]]
table(s, 0.6, 1.45, 5.6, rows, [1.6, 4.0], size=16, row_h=0.5)
bullets(s, 6.6, 1.4, 6.1, 3.4,
        ["Features kept by the paper (its Fig. 5): glucose, insulin, BMI, age, NF1, NF2, NF4, NF5.",
         "Reported accuracy on one 70:30 split: 0.7403 before, 0.7532 after.",
         "With 231 test patients this is 171 correct and 174 correct."], 19, gap=12)
bullets(s, 0.6, 5.0, 12.1, 1.6,
        ["The reported gain is 3 test patients on one split.",
         "This experiment: the same 8 features compared with the 8 original features on 100 random 70:30 splits."], 20)

# ============================================================ 21 E4 result
fig_slide("E4 Results", "Results", "e4_paired_difference.png",
          ["Mean gain over 100 splits: 0.0000 (95% CI -0.0036 to +0.0036). Higher in 47 splits, lower in 46, equal in 7.",
           "A gain at least as large as the paper's (dashed line) occurred in 30 of the 100 splits.",
           "The accuracy has a standard deviation of 0.024 across splits. H4 is supported."],
          "This figure shows the result. The x axis is the accuracy with the paper's eight features minus the accuracy "
          "with the original eight, and the bars count the splits. The left panel follows the paper's procedure and the "
          "right panel computes the means on the training data only. The distribution is centered at zero. The mean gain "
          "is 0.0000, and the accuracy was higher in 47 splits and lower in 46. The dashed line is the gain reported in "
          "the paper, and 30 of my 100 splits had a gain at least that large. So a gain of that size can happen on a "
          "single split by chance, and H4 is supported.", box_h=3.7)

# ============================================================ 22 summary
s = base("Summary of Results", "Results",
         "This table summarizes the four hypotheses. H1 was not supported for SVD, and for EM it was close to the "
         "threshold. H2, H3 and H4 were supported. The second table compares my results with the example paper. My "
         "logistic regression accuracy with the original features averaged 0.768 over 100 splits, with a range from "
         "0.675 to 0.827. The paper's value of 0.7403 is inside that range. The gain from feature selection was 0.0129 "
         "in the paper and 0.0000 in my experiment. Overall, the imputation method made a difference for reconstructing "
         "the values, but it did not make a difference for classification.")
rows = [["Hypothesis", "Result", "Evidence"],
        ["H1: SVD and EM reduce RMSE by more than 15%", "SVD: not supported.  EM: borderline", "EM 16.4% normalized, 14.2% in original units; SVD 3.6%"],
        ["H2: AUC differs by less than 0.02", "Supported", "range 0.0009 (LR), 0.0025 (SVM)"],
        ["H3: indicators do not help", "Supported", "all confidence intervals include zero"],
        ["H4: the paper's gain is within noise", "Supported", "mean gain 0.0000 over 100 splits"]]
fills = {(1, 1): WARN, (2, 1): GOOD, (3, 1): GOOD, (4, 1): GOOD}
table(s, 0.6, 1.4, 12.1, rows, [4.5, 3.2, 4.4], size=16, row_h=0.62, fills=fills)
rows = [["Comparison with the example paper", "Rajendra & Latifi (2021)", "This project"],
        ["Evaluation", "one 70:30 split", "100 splits; 10 x 10-fold CV"],
        ["LR accuracy, 8 original features", "0.7403", "0.768 (SD 0.024, range 0.675 to 0.827)"],
        ["Gain from feature selection", "+0.0129", "0.0000"]]
table(s, 0.6, 4.75, 12.1, rows, [4.5, 3.2, 4.4], size=15, row_h=0.48)

# ============================================================ 23 AI workflow
s = base("AI Agent Workflow", "Discussion",
         "For the AI-agent track I used Claude Code. The research questions, hypotheses and experiment designs came from "
         "my research plan. The agent read the plan and the data and proposed the details that the plan did not specify, "
         "such as how to hide the values in E1 and which error metric to use. It then wrote the Python code, ran it, "
         "looked at the output, and made changes when there were problems. The whole project can be rerun with one "
         "command, and when I ran it on my own computer all the tables matched. There were seven rounds of finding and "
         "fixing problems. These are documented in the repository along with the prompts.")
box(s, 0.6, 1.5, 2.2, 1.3, "Research plan\nquestions, hypotheses,\nexperiment designs", size=13)
arrow(s, 2.9, 2.0)
box(s, 3.45, 1.5, 2.2, 1.3, "Agent proposes\nmethods and\nmissing details", size=13)
arrow(s, 5.75, 2.0)
box(s, 6.3, 1.5, 2.2, 1.3, "Agent writes\nand runs code\nand tests", size=13)
arrow(s, 8.6, 2.0)
box(s, 9.15, 1.5, 2.2, 1.3, "Check results\ntables, logs,\nfigures", size=13)
arrow(s, 11.45, 2.0, w=0.4)
box(s, 11.95, 1.5, 1.0, 1.3, "Revise\n(7 times)", fill=WARN, size=12)
bullets(s, 0.6, 3.3, 12.1, 3.2,
        ["From the research plan: topic, research questions, hypotheses and thresholds, experiment designs.",
         "From the agent: masking method, error metric, statistical tests, code, first draft of the report.",
         "The project reruns with one command (python run_all.py). The tables matched when I ran it on my computer.",
         "Prompts, the seven iterations and the agent's errors are documented in the repository."], 19, gap=12)

# ============================================================ 24 errors
s = base("AI Errors and Corrections", "Discussion",
         "The agent made several errors. The first SVD imputer stopped at its iteration limit before converging and "
         "returned wrong values. This was found because the rank 2 test failed. The agent also suggested using the log "
         "of insulin for EM, which made the error higher, so it was removed. After the project was mostly done, I had a "
         "second agent review it independently. That review found two larger problems. E4 had used the wrong set of "
         "eight features, because the first agent could not read the figure in the paper. With the correct features the "
         "gain changed from 0.0052 to 0.0000. It also found that H1 for EM only passed with the normalized metric, "
         "which the agent had chosen. Both were corrected.")
rows = [["Error", "How it was found", "Correction"],
        ["SVD imputer stopped at the iteration limit and returned wrong values", "the rank-2 recovery test failed", "convergence is now checked and recorded"],
        ["Suggested log-transforming insulin before EM", "error on validation masks was higher", "removed"],
        ["E4 used the wrong 8 features (could not read the paper's figure)", "independent review by a second agent", "E4 rerun: gain changed from +0.0052 to 0.0000"],
        ["H1 reported as supported for EM using a metric the agent chose", "independent review by a second agent", "both metrics reported; result changed to borderline"]]
fills = {(1, 1): GOOD, (2, 1): GOOD, (3, 1): BAD, (4, 1): BAD}
table(s, 0.6, 1.45, 12.1, rows, [5.0, 3.5, 3.6], size=15, row_h=0.78, fills=fills)
bullets(s, 0.6, 5.55, 12.1, 1.2,
        ["The two largest errors were found by the independent review, not by the first agent's own tests."], 19)

# ============================================================ 25 limitations
s = base("Limitations", "Discussion",
         "There are several limitations. The reconstruction error was measured only on the complete rows, because that "
         "is where the true values are known. The incomplete rows have older women with more pregnancies, so the errors "
         "could be different for them. The normal distribution is not a good fit for insulin, which is very skewed. The "
         "classification results are only for logistic regression and an SVM, and tree-based models might respond "
         "differently to the imputation method. This is also one small dataset where the features are not strongly "
         "correlated, so the results might be different on other data.")
bullets(s, 0.6, 1.45, 12.1, 5.0,
        ["Reconstruction error was measured on the 392 complete rows only. The incomplete rows may be different, and "
         "missing-not-at-random cannot be ruled out.",
         "The Gaussian model does not fit insulin, the pedigree function or age well.",
         "Classification was tested with logistic regression and an RBF SVM only.",
         "One dataset with 768 rows and 8 weakly correlated features.",
         "Each missing value is filled with a single value, so its uncertainty is not included.",
         "Three of the related studies were only available as abstracts."], 20, gap=13)

# ============================================================ 26 conclusions
s = base("Conclusions and Future Work", "Discussion",
         "To conclude, EM imputation was the best method for reconstructing the missing values, about 14 to 16 percent "
         "better than mean imputation. The rank-truncated SVD did not work well because the data is not close to low "
         "rank, and Soft-Impute worked better because of the shrinkage. For classification with logistic regression and "
         "an SVM, the imputation method did not change the results, so mean imputation on the training data is enough. "
         "The feature selection gain in the example paper did not hold over 100 splits. For future work I would try "
         "multiple imputation, tree-based classifiers, and datasets with stronger correlations. I also learned to test "
         "code on cases with known answers and to have results checked independently.")
bullets(s, 0.6, 1.45, 12.1, 3.3,
        ["Reconstruction: EM imputation had the lowest error, 14 to 16% lower than mean imputation.",
         "Rank-truncated SVD did not work well because the data is not close to low rank. Soft-Impute worked better.",
         "Classification: the imputation method did not change AUC for logistic regression or SVM.",
         "The example paper's feature-selection gain did not hold over 100 random splits."], 20, gap=13)
text(s, 0.6, 4.9, 12.1, 0.5, ["Future work"], 20, bold=True, color=ACCENT_DK)
bullets(s, 0.6, 5.5, 12.1, 1.3,
        ["Multiple imputation, tree-based classifiers, a transformed model for insulin, datasets with stronger correlations."], 19)

# ============================================================ 27 questions
s = band_slide()
text(s, 0.9, 1.3, 11.5, 1.0, ["Questions"], 40, bold=True)
bullets(s, 0.9, 2.6, 11.5, 2.6,
        ["Which of the four hypotheses did you expect to be supported?",
         "If better imputation does not improve classification, when is it still worth doing?",
         "How much should results from an AI agent be checked before they are trusted?"], 24, gap=16)
text(s, 0.9, 5.7, 11.5, 1.0, ["Thank you.   Code, data, results and report:  github.com/ehuangasu/MAT422project"],
     18, color=MUTED)
note(s, "I have a few questions to end with. Earlier I asked which hypotheses you expected to be supported, and the "
        "result was three of the four, with H1 only partly. Another question is when better imputation is still worth "
        "doing if it does not improve classification. I think it matters when the imputed values are used directly, for "
        "example to report average insulin levels. The last one is how much AI results should be checked. In this "
        "project the independent review changed two of my results, so I think it is necessary. The code, data and report "
        "are in the repository on the slide. Thank you, and I'm happy to answer any questions.")

total, spoken = sum(words), len(words)
backup()  # extra slide for questions; not part of the timed talk
prs.save(OUT)

# The same script as a plain page that is easy to read on a phone or tablet.
lines = ["# Presentation script", "",
         f"{spoken} slides, {total} words, about {total / WPM:.0f} minutes at a normal reading pace. "
         "The time after each title is where the clock should be when that slide ends.", ""]
elapsed = 0.0
for number, title, script in SCRIPT:
    if number > spoken:
        lines += ["---", "", f"## Backup slide {number}: {title.replace('Backup: ', '')}", "",
                  "Not part of the timed talk. Use it if someone asks why the improvement is about 16%.", "", script, ""]
        continue
    elapsed += len(script.split()) / WPM * 60
    lines += [f"## {number}. {title}", "", f"*ends at {int(elapsed // 60)}:{int(elapsed % 60):02d}*", "", script, ""]
(Path(__file__).resolve().parent / "script.md").write_text("\n".join(lines), encoding="utf-8")
print(f"saved {OUT.name}: {len(prs.slides)} slides ({spoken} in the talk + 1 backup), {total} words of script")
print(f"  about {total / 150:.1f} min at 150 words per minute, {total / 135:.1f} min at 135")
print("  words per slide:", words[:spoken])
