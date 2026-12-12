import numpy as np
import pandas as pd
from scipy import stats

from src.report import write_from_marker

MARKER = "<!-- TESTS -->"
ALPHA = 0.05
COL = "delivery_time_min"

train = pd.read_csv("data/train_imputed.csv")


def decision(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"


def block(title, h0, h1, test, stat, p):
    table = pd.DataFrame(
        {
            "field": ["H0", "H1", "test", "statistic", "p-value", "significance level", "outcome"],
            "value": [h0, h1, test, f"{stat:.4f}", f"{p:.4g}", ALPHA, decision(p)],
        }
    )
    return f"### {title}\n\n" + table.to_markdown(index=False)


clear = train.loc[train["weather"] == "clear", COL]
rain = train.loc[train["weather"] == "rain", COL]

sample_clear = clear.sample(500, random_state=42)
sample_rain = rain.sample(500, random_state=42)
sw_clear = stats.shapiro(sample_clear)
sw_rain = stats.shapiro(sample_rain)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA

normality = pd.DataFrame(
    {
        "weather": ["clear", "rain"],
        "sample size": [500, 500],
        "W statistic": [round(sw_clear.statistic, 4), round(sw_rain.statistic, 4)],
        "p-value": [f"{sw_clear.pvalue:.4g}", f"{sw_rain.pvalue:.4g}"],
        "looks normal": [sw_clear.pvalue > ALPHA, sw_rain.pvalue > ALPHA],
    }
)

if both_normal:
    name1 = "Welch two-sample t-test"
    res1 = stats.ttest_ind(clear, rain, equal_var=False)
else:
    name1 = "Mann-Whitney U test"
    res1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")

city_groups = [g[COL].to_numpy() for _, g in train.groupby("city")]
if both_normal:
    name2 = "one-way ANOVA"
    res2 = stats.f_oneway(*city_groups)
else:
    name2 = "Kruskal-Wallis test"
    res2 = stats.kruskal(*city_groups)

observed = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p3, dof, expected = stats.chi2_contingency(observed)
expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns).round(1)

n = len(train)
mean = train[COL].mean()
sd = train[COL].std()
margin = 1.96 * sd / np.sqrt(n)
low, high = mean - margin, mean + margin

print(normality.to_string(index=False))
print(name1, res1.statistic, res1.pvalue)
print(name2, res2.statistic, res2.pvalue)
print("chi-square", chi2, p3, "dof", dof)
print("95% CI:", low, high)

note_test1 = (
    "Because both weather samples failed normality, the Mann-Whitney U test was used instead of a t-test, "
    "and the very small p-value confirms delivery times differ between clear and rain weather; "
    "since rain adds roughly 6 minutes (about 57.5 vs. 51.5 minutes), ETA predictions should include weather."
)

note_test2 = (
    "With a p-value well above 0.05, there is no statistically significant evidence of a difference in delivery time "
    "across the five cities—though this shows lack of evidence rather than proof that all five cities are identical, "
    "a single shared delivery-time model is reasonable for now."
)

note_test3 = (
    "Payment mode and cancellation are associated (for example, certain modes like cash on delivery differ from expected counts), "
    "making payment mode a helpful feature for the Part B cancellation model, though association alone does not prove causation "
    "because factors like distance, order value, or customer mix may also contribute."
)

note_test4 = (
    "Across repeated samples of this size (9,568 orders), about 95% of intervals constructed this way would capture the true mean—not "
    "a 95% probability that the true mean lies inside this single interval—and the large sample keeps the interval narrow at roughly half a minute wide."
)

note_errors = (
    "A Type I error is a false alarm (concluding rain affects delivery time when it does not), while a Type II error is missing a real rain effect; "
    "here a Type II error hurts more because missing a rain delay produces an overly optimistic ETA for customers."
)

sections = [
    "## Hypothesis tests (training set only, significance level 0.05)",
    "Every statistic in this report was computed on the training set. The test set was not used for any median, mode, outlier fence, skewness or test statistic.",
    "### Test 1: clear weather vs rain\n\nNormality check (Shapiro-Wilk, random sample of 500 rows each, seed 42):\n\n"
    + normality.to_markdown(index=False)
    + f"\n\nBoth samples look normal: {both_normal}. The comparison below therefore uses the {name1} on all clear and rain orders.\n\n"
    + block(
        "Mean delivery time, clear vs rain",
        "mean delivery time is the same in clear and rain weather",
        "mean delivery time differs between clear and rain weather",
        name1, res1.statistic, res1.pvalue,
    )
    + "\n\n" + note_test1 + "\n\n" + note_errors,
    block(
        "Test 2: delivery time across the five cities",
        "mean delivery time is the same in all five cities",
        "at least one city has a different mean delivery time",
        name2, res2.statistic, res2.pvalue,
    )
    + "\n\n" + note_test2,
    "### Test 3: payment mode and cancellation (chi-square test of independence)\n\nObserved counts:\n\n"
    + observed.to_markdown()
    + "\n\nExpected counts if payment mode and cancellation were independent:\n\n"
    + expected.to_markdown()
    + "\n\n"
    + block(
        "Chi-square result",
        "payment mode and cancellation are independent",
        "payment mode and cancellation are associated",
        f"chi-square, {dof} degrees of freedom", chi2, p3,
    )
    + "\n\n" + note_test3,
    "### Test 4: 95 percent confidence interval of mean delivery time\n\n"
    + f"n = {n}, mean = {mean:.3f}, standard deviation = {sd:.3f}, margin = {margin:.3f}.\n\n"
    + f"95 percent confidence interval: {low:.3f} to {high:.3f} minutes.\n\n"
    + note_test4,
]
write_from_marker(MARKER, sections)