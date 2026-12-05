import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(sys.argv[1])
FIG = ROOT / "results" / "figures"
OUT = ROOT / "presentation" / "MAT422_presentation.pptx"
OUT.parent.mkdir(exist_ok=True)

INK, MUTED, ACCENT = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x55, 0x5B, 0x66), RGBColor(0x2A, 0x9D, 0x8F)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size, bold=False, color=INK, gap=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
        p.space_after = Pt(gap)
    return tb


def base(title, n, notes):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, Inches(0.22), prs.slide_height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    text(s, 0.6, 0.35, 12.2, 1.1, [title], 30, bold=True)
    text(s, 12.2, 6.95, 0.9, 0.4, [str(n)], 12, color=MUTED)
    s.notes_slide.notes_text_frame.text = notes
    return s


def fig_slide(title, n, image, bullets, notes, box_h=3.75):
    s = base(title, n, notes)
    path = FIG / image
    w, h = Image.open(path).size
    bw = 12.1
    iw = min(bw, box_h * w / h)
    ih = iw * h / w
    s.shapes.add_picture(str(path), Inches(0.6 + (bw - iw) / 2), Inches(1.5), Inches(iw), Inches(ih))
    text(s, 0.6, 1.5 + box_h + 0.2, 12.1, 1.9, ["•  " + b for b in bullets], 17, gap=5)
    return s


def text_slide(title, n, bullets, notes, size=21):
    s = base(title, n, notes)
    text(s, 0.6, 1.6, 12.1, 5.2, ["•  " + b for b in bullets], size, gap=12)
    return s


# 1 ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.3))
bar.fill.solid()
bar.fill.fore_color.rgb = ACCENT
bar.line.fill.background()
text(s, 0.9, 2.0, 11.5, 2.2, ["How Much Does Zero-Handling Matter?"], 44, bold=True)
text(s, 0.9, 3.5, 11.5, 1.0, ["Mean, kNN, SVD and EM imputation on the Pima Indians Diabetes dataset"], 24, color=MUTED)
text(s, 0.9, 5.2, 11.5, 1.2, ["Edwin Huang   |   MAT 422, Fall 2026   |   AI-assisted modeling project (agent: Claude Code)",
                              "github.com/ehuangasu/MAT422project"], 18, color=MUTED)
s.notes_slide.notes_text_frame.text = (
    "[~20 sec] Hi, I'm Edwin Huang. My project asks a simple question about a dataset almost everyone in machine "
    "learning has used: the Pima Indians Diabetes dataset. It is full of missing values that are written as zero. "
    "I wanted to know how much the way you fill those zeros actually matters. I did this on the AI-agent track, "
    "using Claude Code as the modeling agent, and I'll be upfront about what it got right and wrong.")

# 2 ---------------------------------------------------------------
fig_slide("The dataset has 652 impossible zeros, and only half its rows are complete", 2, "eda_missingness.png",
          ["768 women, 8 clinical features, 268 with diabetes. A BMI or blood pressure of 0 is a missing value.",
           "Insulin is missing in 48.7% of rows and skin thickness in 29.6%. Only 392 rows are complete.",
           "Papers keep the zeros, fill the mean, or fill before splitting. Results differ by 1 to 2 points."],
          "[~40 sec] The left chart shows how much is missing. Insulin is zero in almost half the rows, skin thickness "
          "in about 30 percent. In total 652 entries are impossible zeros and only 392 of 768 rows are complete. "
          "The right chart asks whether missingness itself predicts diabetes. It doesn't: the diabetes rate is about "
          "the same whether a value is missing or not, and none of the differences is significant. Keep that in mind "
          "for hypothesis three. Published papers handle these zeros differently, and their accuracies differ by one "
          "or two points, which is about the size of effect this choice could have.")

# 3 ---------------------------------------------------------------
text_slide("Two questions, four hypotheses fixed before any code was written", 3,
           ["Question A: which method reconstructs the missing values best?   Question B: does that change prediction?",
            "H1: SVD and EM cut reconstruction RMSE by more than 15% compared with mean imputation.",
            "H2: test AUC differs by less than 0.02 across imputers (logistic regression and SVM).",
            "H3: adding missing-value indicator features does not significantly change AUC or accuracy.",
            "H4: the example paper's feature-selection gain (accuracy 0.740 to 0.753) is within noise.",
            "Each hypothesis has a number attached, so each one could fail."],
           "[~40 sec] I separated two questions people usually mix together. First, reconstruction: if I hide a value I "
           "know, how close does each method get? Second, prediction: does a better reconstruction make a better "
           "diabetes classifier? I wrote four hypotheses in my research plan in October, before any code existed, each "
           "with a numerical threshold. H1 says SVD and EM beat the mean by more than 15 percent. H2 says the imputer "
           "will not change AUC by more than 0.02. H3 says indicator features won't help. H4 says the gain reported in "
           "the example paper for this course is just noise.", size=20)

# 4 ---------------------------------------------------------------
text_slide("Methods: the imputers come straight from the course", 4,
           ["Baselines: mean, median, k-nearest neighbours.",
            "SVD imputation (Section 1.4): fill with means, take a low-rank SVD, replace only the missing entries, repeat. "
            "Soft-Impute shrinks the singular values instead of cutting them off.",
            "EM imputation (Section 2.4): fit a multivariate normal by maximum likelihood; impute the conditional mean  "
            "x_M = mu_M + S_MO S_OO^-1 (x_O - mu_O),  which is linear regression on whatever is observed.",
            "Classifiers: logistic regression (3.4) and an RBF support vector machine (3.6).",
            "Evaluation: hide known values and measure RMSE; 10 x 10-fold cross-validation with every imputer fit inside "
            "the fold; 100 random 70:30 splits.",
            "SVD and EM written from scratch and verified by 7 numerical checks on data with known answers."],
           "[~50 sec] The methods connect directly to the course. SVD imputation uses the low-rank approximation from "
           "chapter one: fill the gaps with means, compute a low-rank SVD, replace only the missing entries with the "
           "reconstruction, and repeat until it stops changing. EM imputation uses maximum likelihood from chapter two: "
           "assume the rows are multivariate normal, estimate the mean and covariance with the EM algorithm, and impute "
           "each missing value with its conditional mean, which is really a linear regression on the values that are "
           "observed in that row. I wrote both from scratch and tested them on synthetic data where the right answer is "
           "known. One important design rule: every imputer is fit on the training fold only, so there is no leakage.",
           size=19)

# 5 ---------------------------------------------------------------
fig_slide("E1: EM reconstructs best. The SVD from my plan barely beats the mean", 5, "e1_nrmse.png",
          ["EM: 16.4% lower normalized RMSE than the mean (14.2% in original units). Better on all 20 masks.",
           "Rank-truncated SVD as planned: only 3.6%. With shrinkage (Soft-Impute): 14.2%.",
           "H1: rejected for SVD. For EM it sits at the 15% threshold and depends on the metric."],
          "[~50 sec] Here is experiment one. I took the 392 complete rows, hid values on purpose, imputed them, and "
          "compared with the truth, over 20 random masks. Lower is better. EM in green is the best: 16.4 percent lower "
          "error than mean imputation, and it won on all 20 masks. The surprise is the SVD from my plan, in orange: "
          "only 3.6 percent, and on the raw scale it was worse than the mean. Adding shrinkage, the Soft-Impute "
          "version, brought it up to 14.2 percent. So H1 fails for SVD. For EM I have to be honest: 16.4 percent is on "
          "normalized RMSE. On plain RMSE in original units it is 14.2 percent, so EM sits right at my 15 percent "
          "threshold rather than clearly above it.")

# 6 ---------------------------------------------------------------
fig_slide("Why SVD struggled: this data is not low rank", 6, "eda_correlation_spectrum.png",
          ["Only three correlations exceed 0.5. Two singular components explain just 51% of the variance.",
           "Rank 3 and above overfit: worse than filling in the mean.",
           "Soft-Impute's best answer here is full rank (8 of 8). The gain comes from shrinkage, not low rank."],
          "[~45 sec] Why did SVD struggle? Low-rank methods assume a few hidden factors drive all the features. On the "
          "left is the correlation matrix: only three pairs are strongly correlated, age with pregnancies, BMI with "
          "skin thickness, and glucose with insulin. On the right is the singular value spectrum: two components "
          "explain only 51 percent of the variance. So the data simply is not low rank. With rank three or more the "
          "SVD imputer overfit and did worse than the mean. The interesting finding is that Soft-Impute worked, but "
          "its best solution kept all eight singular values. The improvement came from shrinking, not from reducing "
          "rank. In the report I show why its tuning parameter drops out of the optimality condition in that regime.")

# 7 ---------------------------------------------------------------
fig_slide("E2: the imputer makes no difference to predicting diabetes", 7, "e2_auc.png",
          ["AUC spread across mean, median, kNN, SVD, EM: 0.0009 (logistic regression), 0.0025 (SVM). Threshold was 0.02.",
           "Why: an EM-imputed value is a linear function of features the classifier already has.",
           "H2 supported. For these classifiers, mean imputation fit on the training data is enough."],
          "[~45 sec] Experiment two asks whether any of that matters for prediction. This is test AUC from ten times "
          "ten-fold cross-validation, with each imputer fit inside the fold. Every method lands in the same place. The "
          "spread across the five imputers is 0.0009 for logistic regression and 0.0025 for the SVM, far inside my "
          "0.02 threshold. The reason is neat: an EM-imputed insulin value is computed from that same patient's "
          "glucose, BMI and age. The classifier already has those, so the imputed column adds no new information. "
          "The best reconstructor is 16 percent better at reconstruction and indistinguishable at prediction. H2 is "
          "supported.")

# 8 ---------------------------------------------------------------
fig_slide("E3: missing-value indicator features do not help", 8, "e3_indicator_effect.png",
          ["Adding five 0/1 'was missing' features changes AUC by about -0.002. Every interval contains zero.",
           "Consistent with slide 2: missingness is not associated with the diabetes outcome.",
           "H3 supported."],
          "[~30 sec] Experiment three adds five indicator features that flag which values were originally missing. "
          "Each line is the change in AUC or accuracy from adding them, with confidence intervals. Everything is "
          "centered near zero, AUC actually drops slightly, and every interval contains zero. That fits what we saw at "
          "the start: missingness is not related to the outcome, so a flag for it carries no signal, just extra "
          "variance. H3 is supported.", box_h=3.9)

# 9 ---------------------------------------------------------------
fig_slide("E4: the example paper's feature-selection gain does not replicate", 9, "e4_paired_difference.png",
          ["Paper: accuracy 0.7403 to 0.7532 on one 70:30 split. That is 3 of 231 test patients.",
           "Same 8 features, 100 random splits: mean gain 0.0000 (95% CI -0.0036 to +0.0036). 47 gains, 46 losses.",
           "H4 supported. Split-to-split SD of accuracy is 0.024, almost twice the reported gain."],
          "[~50 sec] Experiment four revisits the example paper for this course. It adds five hand-made features, keeps "
          "eight, and reports logistic regression accuracy going from 74.0 to 75.3 percent on one split. On 231 test "
          "patients that is three patients. I repeated the comparison over 100 random splits using the same eight "
          "features the paper kept. This histogram is the difference in accuracy. It is centered on zero: the average "
          "gain is 0.0000, with 47 splits better and 46 worse. The green dashed line is what the paper reported; about "
          "30 percent of splits are at least that good just by chance. Accuracy varies by 2.4 points from split to "
          "split, almost twice the reported gain. So H4 is supported: one split cannot establish a 1.3 point effect "
          "on this dataset.")

# 10 --------------------------------------------------------------
text_slide("The AI agent: fast, mostly right, and wrong in ways that had to be caught", 10,
           ["Workflow: my plan -> agent proposes methods -> writes and runs Python -> reads results -> revises. "
            "Everything reruns from one command and reproduces exactly.",
            "Caught by a check: the first SVD imputer silently stopped at an iteration cap and returned wrong values.",
            "Caught by the data: the agent's suggestion to log-transform insulin made the score worse.",
            "Caught only by an independent review I requested: E4 used the wrong feature set (+0.0052 instead of 0.0000), "
            "and H1 for EM passed only on a metric the agent had chosen itself.",
            "Lesson: fix hypotheses in advance, test against known answers, and have someone other than the author check."],
           "[~50 sec] A word on the AI workflow, since that is the track I chose. I used Claude Code as the agent: it "
           "read my plan, proposed concrete methods, wrote and ran the code, and revised based on real output. It was "
           "fast, but the most important moments were its mistakes. A numerical check caught an imputer that had "
           "silently stopped before converging. The data rejected its suggestion to log-transform insulin. And the two "
           "biggest errors were only caught when I asked a second, independent agent to review the project: the "
           "replication experiment had used the wrong feature set, which changed that result from plus half a point "
           "to exactly zero, and one verdict depended on a metric the agent chose itself. Both made the story look "
           "cleaner than it was. All of this is documented in the repository.", size=19)

# 11 --------------------------------------------------------------
text_slide("Conclusions, and a question for you", 11,
           ["Reconstruction: Gaussian EM is best, about 14 to 16% better than the mean. Low-rank SVD is the wrong tool here.",
            "Prediction: the imputer does not matter for logistic regression or SVM. Use the training-fold mean.",
            "Replication: a 1.3-point accuracy gain on one split of Pima is not evidence.",
            "Next: multiple imputation, tree-based classifiers, datasets with stronger correlations.",
            "Question for you: before seeing slide 7, would you have expected a 16% better reconstruction "
            "to move AUC by more than 0.001?",
            "Code, results, report and AI log: github.com/ehuangasu/MAT422project"],
           "[~40 sec] To conclude. For reconstructing values, the EM imputer is the best choice, but the low-rank SVD I "
           "planned is the wrong tool because this data is not low rank. For predicting diabetes, the imputer does not "
           "matter: mean imputation fit on the training data does just as well. And a one-point accuracy gain on a "
           "single split of Pima is not evidence of anything. Future work would be multiple imputation, tree-based "
           "classifiers, and datasets with stronger correlations. I'll leave you with a question: before seeing the "
           "result, would you have guessed that a 16 percent better reconstruction changes AUC by less than a "
           "thousandth? I'd be glad to take questions. Thank you.", size=20)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
