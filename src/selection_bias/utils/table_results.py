"""
LaTeX table of the re-audits: one block per paper, one row per theoretical eps, columns: the paper's own bound, then
Union, DKW, Hold-out and K-fold on the same scores (mean over the repetitions, one std as a subscript), the change of
the best valid bound against the paper's (raw, with the std of the per-repetition difference, and relative), and the
number of repetitions where the uncorrected Max exceeds the theoretical value. The rows of the one-run audits
(Steinke, Mahloujifar) come from one_run_audits/, the others from bounds.csv.

Also three small tables (SMALL_TABLES: multi-run, one-run and tight audits), each with the paper's bound, two of the
corrected methods, and Delta (with the std of the per-repetition difference) and Delta% of the best valid bound
against the paper's.

Run: python -m selection_bias.utils.table_results [--family eps_delta|mu_gdp] [--csv path]
Input: results/experiments/lower_bounds/bounds.csv (compute_bounds.py) and one_run_audits/ (the one-run scripts)
Output: results/tables/prior_audits_results.tex and prior_audits_{multi_run,one_run,tight}.tex (with a _mu suffix for
the mu_gdp family); they need \\usepackage{tabularx}, \\usepackage{booktabs}, \\usepackage{multirow} and
\\usepackage[table]{xcolor}; the small tables also need \\usepackage{threeparttable} and the colour DELTA_COLOR defined.
Every file is a complete table float, to \\input as is.
"""
import argparse
import datetime
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import BOUNDS_DIR, ROOT, TABLES_DIR
from .utils import eps_of_mu, mu_theory   # the GDP conversions of compute_bounds.py, for the GDP-based estimators

BOUNDS_PATH = BOUNDS_DIR / "bounds.csv"
ONE_RUN_DIR = BOUNDS_DIR / "one_run_audits"             # one CSV file per run
ONE_RUN_GAMMA = 0.05                                 # P of steinke2023.py / mahloujifar2024.py (not in their CSV)

METHODS = {"cp_max": "Max", "cp_union": "Union", "dkw": "DKW", "holdout": "Hold-out", "k_fold": "K-fold"}
MAIN_METHODS = ["cp_union", "dkw", "holdout", "k_fold"]   # columns of the main table, after the paper's own bound
MAIN_TABLE = {   # the papers of the main table: regex of the settings shown, theoretical eps of the protocol (one row
                 # per eps in this order, "--" when not run yet), confidence 1 - gamma of the paper, and whether the
                 # paper's own bound is valid (False: threshold or number of guesses chosen on the same scores without
                 # correction; the bound is then marked with INVALID_MARK and never in bold)
    "jagielski2020": dict(settings=r"fmnist_eps[\d.]+_k4", eps=[1, 2, 4, 8], confidence=0.99,
                          valid=True),        # ClipBKD canary inserted k = 4 times, threshold chosen on other runs
    "nasr2023": dict(settings=r"whitebox_eps[\d.]+", eps=[1, 4, 8, 16], confidence=0.95,
                     valid=False),            # white-box Dirac canaries, best threshold on the same runs
    "steinke2023": dict(settings=r"wrn16-4_eps[\d.]+", eps=[1, 2, 4, 8], confidence=0.95,
                        valid=False),         # one run, WRN-16-4, best number of guesses on the same run
    "mahloujifar2024": dict(settings=r"wrn16-4_eps[\d.]+", eps=[1, 2, 4, 8], confidence=0.95,
                            valid=False),     # same runs, their estimator, best number of guesses on the same run
    "annamalai2024_blackbox": dict(settings=r"finetune_worst_eps[\d.]+", eps=[1, 2, 4, 10], confidence=0.95,
                                   valid=False, via_mu=True),
    "cebere2025": dict(settings=r"GC-R_k1_eps[\d.]+", eps=[1, 4, 8, 12, 24], confidence=0.95,
                       valid=False, via_mu=True),
}
MIN_REPETITIONS = 16
INVALID_MARK = r"\cellcolor{lightgray}"
FOOTNOTE = (r"\textcolor{lightgray}{\rule[0ex]{3ex}{1.5ex}} Threshold or number of guesses chosen on the same scores without correction: not a valid lower bound at confidence $1-\gamma$.")
ORDER = ["jagielski2020", "nasr2023", "steinke2023", "mahloujifar2024", "annamalai2024_blackbox", "cebere2025"]
PAPER_NAMES = {
    "jagielski2020": r"Jagielski et al.~\cite{jagielskiAuditingDifferentiallyPrivate2020a}",
    "nasr2023": r"Nasr et al.~\cite{nasrTightAuditingDifferentially2023}",
    "steinke2023": r"Steinke et al.~\cite{steinkePrivacyAuditingOne2023}",
    "mahloujifar2024": r"Mahloujifar et al.~\cite{mahloujifarAuditingfDifferentialPrivacy2024}",
    "annamalai2024_blackbox": r"Annamalai \& De Cristofaro~\cite{annamalaiNearlyTightBlackBox2024}",
    "cebere2025": r"Cebere et al.~\cite{cebereTighterPrivacyAuditing2025}",
}
SMALL_TABLES = {
    "multi_run": dict(papers=["jagielski2020", "nasr2023"], methods=["dkw", "k_fold"],
                      note="Threshold chosen on the same scores without correction",
                      kind="multi-run", label="tab:prior_audits_multi_run"),
    "one_run": dict(papers=["steinke2023", "mahloujifar2024"], methods=["holdout", "k_fold"],
                    note="Number of guesses chosen on the same run without correction",
                    kind="one-run", label="tab:prior_audits_one_run"),
    "tight": dict(papers=["annamalai2024_blackbox", "cebere2025"], methods=["dkw", "k_fold"],
                  note="Threshold chosen on the same scores without correction",
                  kind="tight black-box", label="tab:prior_audits_tight"),
}
COLUMN_LABELS = {"cp_union": "Union", "dkw": "DKW", "holdout": "Holdout", "k_fold": "$K$-fold"}
DELTA_COLOR = "revision"


# Formatting
def setting_label(setting):
    """'finetune_average_eps1.0' -> 'average, $\\varepsilon{=}1$'; 'GC-R_k1' -> 'GC-R, $k{=}1$'."""
    symbols = {"eps": r"\varepsilon", "sigma": r"\sigma", "k": "k", "K": "K", "T": "T", "q": "q"}
    parts = []
    for token in setting.split("_"):
        m = re.fullmatch(r"(eps|sigma|k|K|T|q)(\d+(?:\.\d+)?|inf)", token)
        if m:
            value = r"\infty" if m[2] == "inf" else m[2].rstrip("0").rstrip(".") if "." in m[2] else m[2]
            parts.append(f"${symbols[m[1]]}{{=}}{value}$")
        elif token != "finetune":
            parts.append(token.replace("_", r"\_"))
    return ", ".join(parts)

def value(mean, std=0.0, bold=False, mark=""):
    """'$1.23$', '$1.23_{\\pm0.05}$' when std > 0, the mean in bold when bold, mark ('^{*}') appended; '--' when
    undefined."""
    if mean is None or not np.isfinite(mean):
        return "--"
    text = rf"\mathbf{{{mean:.2f}}}" if bold else f"{mean:.2f}"
    if np.isfinite(std) and std > 0:
        text += rf"_{{\pm{std:.2f}}}"
    return f"${text}{mark}$"

def number(x):
    """A theoretical value or a confidence level: '$4$', '$0.95$', '$0.27$'; '--' when undefined."""
    if x is None or not np.isfinite(x):
        return "--"
    return f"${round(x, 2):g}$" if float(round(x, 2)).is_integer() else f"${x:.2f}$"

def change(ours, theirs):
    """Relative change of ours against theirs in %, signed: '$+28\\%$'; '--' when theirs is not a positive bound."""
    if not (np.isfinite(ours) and np.isfinite(theirs)) or theirs <= 0:
        return "--"
    return rf"${100 * (ours - theirs) / theirs:+.0f}\%$"

def difference(ours, theirs, std=0.0):
    """Raw change of ours against theirs, signed, one std as a subscript when std > 0: '$+0.42_{\\pm0.10}$'; '--'
    when undefined."""
    if not (np.isfinite(ours) and np.isfinite(theirs)):
        return "--"
    text = f"{ours - theirs:+.2f}"
    if np.isfinite(std) and std > 0:
        text += rf"_{{\pm{std:.2f}}}"
    return f"${text}$"

def count(k, n):
    """k out of n repetitions: '$2/16$'; '--' when there is none."""
    if not (np.isfinite(k) and np.isfinite(n)) or n == 0:
        return "--"
    return f"${int(k)}/{int(n)}$"

def paper_name(paper):
    return PAPER_NAMES.get(paper, paper.replace("_", r"\_"))

def colored(text):
    """text in DELTA_COLOR, '--' left as is."""
    return rf"\textcolor{{{DELTA_COLOR}}}{{{text}}}" if DELTA_COLOR and text != "--" else text

# The Diff column, written the same way in every table
def delta_symbol(symbol):
    """'$\\Delta \\,\\underline{\\varepsilon}$'."""
    return rf"$\Delta \,\underline{{{symbol}}}$"

def delta_cell(delta, delta_pct, color=False):
    """The raw change (in DELTA_COLOR when color), then the relative one in parentheses: '$-1.28_{\\pm0.58}$ ($-41\\%$)'."""
    return (colored(delta) if color else delta) + (f" ({delta_pct})" if delta_pct != "--" else "")

def delta_caption(symbol, std, color=False):
    """The caption sentence on the Diff column; std: the raw change has one std as a subscript; color: its
    definition in DELTA_COLOR."""
    definition = rf"{delta_symbol(symbol)}, difference between the best valid bound and the bound of the paper's method"
    if std:
        definition += ", on the means (one std of the per-repetition difference as a subscript)"
    definition += ";"
    return "Diff: " + (colored(definition) if color else definition) + r" in parentheses, the relative difference, in \%."

def header(csv_path, notes=()):
    """The comment lines at the top of a table, notes as extra comment lines."""
    return (f"% Generated by table_results.py from {csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path}"
            f" on {datetime.date.today()}; do not edit by hand.\n"
            "% Requires \\usepackage{tabularx}, \\usepackage{booktabs}, \\usepackage{multirow} and "
            "\\usepackage[table]{xcolor}.\n" + "".join(f"% {n}\n" for n in notes))

def summarize(df, family):
    """One row per (paper, setting) of the family: theoretical eps, claimed value of the family (eps or mu), gamma,
    the paper's bound (NaN if not of the family), the mean and std over repetitions of every method, the std over
    repetitions of each method minus the paper's bound (<method>_diff_std), and the number of repetitions where
    the paper's bound exceeds the claimed value (n_above, out of n_max: the repetitions with a bound of the family).
    For a paper of MAIN_TABLE with via_mu (an estimator that goes through mu-GDP), the eps rows hold the mu-family
    bounds of every method converted to eps with the GDP formula the paper uses (per repetition), and the mu rows
    hold the paper's eps bound converted to mu, so that both families compare like with like."""
    rows = []
    for (paper, setting), g in df[df.family == family].groupby(["paper", "setting"], sort=True):
        via_mu = MAIN_TABLE.get(paper, {}).get("via_mu", False)
        if via_mu and family == "eps_delta":
            mu_rows = df[(df.paper == paper) & (df.setting == setting) & (df.family == "mu_gdp")].set_index("repetition").loc[g.repetition]
            g = g.copy()
            for m in METHODS:
                g[m] = [eps_of_mu(mu, d) if mu > 0 else 0.0 for mu, d in zip(mu_rows[m], mu_rows.delta)]
        if (family == "mu_gdp") == (g.family_paper.iloc[0] == "mu_gdp"):
            theirs = g.bound_paper
        elif via_mu and family == "mu_gdp":
            theirs = pd.Series([mu_theory(b, d) for b, d in zip(g.bound_paper, g.delta)])
        else:
            theirs = pd.Series([np.nan])
        theirs_reps = theirs.to_numpy() if len(theirs) == len(g) else np.full(len(g), np.nan)   # aligned with g
        eps = df[(df.paper == paper) & (df.setting == setting) & (df.family == "eps_delta")].true_value.iloc[0]
        row = {"paper": paper, "setting": setting, "n_reps": len(g), "eps": eps, "claimed": g.true_value.iloc[0],
               "gamma": g.gamma.iloc[0], "theirs": theirs.mean(), "theirs_std": theirs.std() if len(g) > 1 else 0.0,
               "theirs_diff_std": 0.0}
        for m in METHODS:
            row[m], row[m + "_std"] = g[m].mean(), g[m].std() if len(g) > 1 else 0.0
            row[m + "_diff_std"] = pd.Series(g[m].to_numpy() - theirs_reps).std() if len(g) > 1 else 0.0
        row["n_above"], row["n_max"] = int((theirs_reps > row["claimed"]).sum()), int(np.isfinite(theirs_reps).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["paper", "claimed", "setting"], na_position="last")

def one_run_summary(folder):
    """Rows of the main table for the one-run papers, from the files of one_run_audits/ (one per run): their best
    sweep (max, "theirs"), the union-corrected sweep (cp_union), the hold-out sweep (holdout) and the K-fold sweep
    (k_fold), mean and std over the runs of a setting; DKW does not apply. Rows audited before a column existed
    (NaN, or the column missing) are left out of that column's mean. As in summarize, <name>_diff_std is the std over
    runs of the sweep minus their best sweep, and n_above the number of runs where their best sweep (the uncorrected
    max) exceeds eps, out of n_max."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=["paper", "setting", "n_reps", "eps", "claimed", "gamma", "theirs", "theirs_std"])
    rows = []
    for (paper, setting), g in pd.concat([pd.read_csv(f) for f in files], ignore_index=True).groupby(["paper", "setting"]):
        row = {"paper": paper, "setting": setting, "n_reps": len(g), "eps": g.eps.iloc[0], "claimed": g.eps.iloc[0],
               "gamma": ONE_RUN_GAMMA}
        best_sweep = g["max"] if "max" in g else pd.Series(np.nan, index=g.index)
        for column, name in [("max", "theirs"), ("union", "cp_union"), ("holdout", "holdout"), ("k_fold", "k_fold")]:
            values = g[column].dropna() if column in g else pd.Series(dtype=float)
            row[name], row[name + "_std"] = values.mean(), values.std() if len(values) > 1 else 0.0
            diff = (g[column] - best_sweep).dropna() if column in g else pd.Series(dtype=float)
            row[name + "_diff_std"] = diff.std() if len(diff) > 1 else 0.0
        has_max = best_sweep.notna()
        row["n_above"] = int((best_sweep[has_max] > g.eps[has_max]).sum())
        row["n_max"] = int(has_max.sum())
        rows.append(row)
    return pd.DataFrame(rows)

def main_rows(rows, paper, family):
    """The rows of a paper in the main table: its settings of MAIN_TABLE, one per theoretical eps, completed with
    the eps of the protocol that have no data (eps family only, where the claimed value is that eps)."""
    found = rows[(rows.paper == paper) & rows.setting.str.fullmatch(MAIN_TABLE[paper]["settings"])]
    planned = MAIN_TABLE[paper]["eps"]
    if family == "eps_delta":
        missing = [eps for eps in planned if not np.isclose(found.eps, eps, atol=0.01).any()]
        found = pd.concat([found, pd.DataFrame({"paper": paper, "eps": missing, "claimed": missing})], ignore_index=True)
    return found.sort_values("eps")


def bound_cells(r, theirs_valid, methods=MAIN_METHODS, delta_std=True):
    """The paper's bound, the methods and Delta for one row. The largest valid bound of the row (among the columns
    shown) is in bold (ties on the displayed value all in bold, nothing when it is 0); the paper's bound counts as valid
    only when theirs_valid, otherwise it is marked with INVALID_MARK. Delta is the change of that largest valid bound
    against the paper's bound, on the means: raw (with, when delta_std, the std over repetitions of their
    per-repetition difference) and relative."""
    columns = ["theirs"] + list(methods)
    means = {c: float(r.get(c, np.nan)) for c in columns}
    valid = [c for c in columns if c != "theirs" or theirs_valid]
    best_column = max([c for c in valid if np.isfinite(means[c])], key=means.get, default=None)
    best = means[best_column] if best_column else np.nan
    cells = [value(means[c], r.get(c + "_std", 0.0), bold=c in valid and best > 0 and round(means[c], 2) == round(best, 2),
                   mark=INVALID_MARK if c == "theirs" and not theirs_valid else "") for c in columns]
    diff_std = float(r.get(best_column + "_diff_std", np.nan)) if best_column and delta_std else np.nan
    return cells + [difference(best, means["theirs"], diff_std), change(best, means["theirs"])]


def main_table(summary, one_run, family):
    symbol = r"\varepsilon" if family == "eps_delta" else r"\mu"
    n_methods = len(MAIN_METHODS)
    n_columns = 6 + n_methods      # paper, confidence, theoretical, theirs, the methods, Diff, Invalid audits
    lines = [r"\begin{table*}[t]", r"\centering",
             rf"\caption{{Prior audits re-run and re-estimated on the same scores. ${symbol}_\text{{th}}$: the guarantee "
             rf"of the audited mechanism. $\underline{symbol}$: lower bound at the paper's confidence level $1-\gamma$, "
             rf"with the paper's own estimator (their method) and with the corrected estimators of "
             rf"Section~\ref{{sec:correction}}; mean over the repetitions of the audit, one std as a subscript. "
             rf"Bold: the largest valid bound of the row. $^{{*}}$: the paper's bound is not a valid lower bound "
             rf"(selection on the same scores). {delta_caption(symbol, std=True)} "
             rf"Invalid audits: number of the lower bounds of the paper's method that exceed ${symbol}_\text{{th}}$, "
             rf"out of the repetitions of the audit. "
             rf"``--'': not applicable or not run. For an estimator that goes through $\mu$-GDP (Annamalai \& "
             rf"De Cristofaro, Cebere et al.), the corrected bounds are $\mu$ bounds converted to $\varepsilon$ with the paper's formula. "
             rf"Protocols in Appendix~\ref{{app:exp_details}}.}}",
             r"\label{tab:prior_audits_results}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\renewcommand{\arraystretch}{1.1}",
             rf"\begin{{tabularx}}{{\textwidth}}{{@{{}} >{{\raggedright\arraybackslash}}X {'c ' * (n_columns - 1)}@{{}}}}",
             r"\toprule",
             r" & Confidence & Theoretical & Paper's method & Union & DKW & Holdout & $K$-fold & "
             r"Diff & " + colored("Invalid audits") + r" \\",
             rf"\cmidrule(lr){{2-2}} \cmidrule(lr){{3-3}} \cmidrule(lr){{4-4}} \cmidrule(lr){{5-{4 + n_methods}}} "
             rf"\cmidrule(lr){{{5 + n_methods}-{5 + n_methods}}} \cmidrule(lr){{{n_columns}-{n_columns}}}",
             rf"Paper & $1-\gamma$ & ${symbol}_\text{{th}}$ & $\underline{symbol}$ & $\underline{symbol}$ & "
             rf"$\underline{symbol}$ & $\underline{symbol}$ & $\underline{symbol}$ & {colored(delta_symbol(symbol))} & "
             + colored(rf"Paper's $>{symbol}_\text{{th}}$") + r" \\",
             r"\midrule"]
    rows = pd.concat([summary, one_run], ignore_index=True)
    for paper in [p for p in ORDER if p in MAIN_TABLE]:
        block = main_rows(rows, paper, family)
        if block.empty:
            continue
        info = MAIN_TABLE[paper]
        if not np.allclose(1 - block.gamma.dropna(), info["confidence"]):
            print(f"warning: {paper} audited at 1 - gamma = {set(1 - block.gamma.dropna().round(4))}, "
                  f"MAIN_TABLE says {info['confidence']}")
        few = block[block.n_reps < MIN_REPETITIONS]
        if len(few):
            print(f"warning: {paper} has fewer than {MIN_REPETITIONS} repetitions at eps = "
                  f"{dict(zip(few.eps.round(2), few.n_reps.astype(int)))}")
        for i, (_, r) in enumerate(block.iterrows()):
            first = [rf"\multirow{{{len(block)}}}{{=}}{{{paper_name(paper)}}}",
                     rf"\multirow{{{len(block)}}}{{*}}{{{number(info['confidence'])}}}"]
            *bounds, delta, delta_pct = bound_cells(r, info["valid"])
            cells = ((first if i == 0 else ["", ""]) + [number(r.claimed)] + bounds + [delta_cell(delta, delta_pct, color=True)]
                     + [colored(count(r.get("n_above", np.nan), r.get("n_max", np.nan)))])
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace[4pt]")
    lines += [r"\bottomrule", r"\addlinespace[2pt]", rf"\multicolumn{{{n_columns}}}{{@{{}}l@{{}}}}{{\scriptsize {FOOTNOTE}}} \\",
              r"\end{tabularx}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def small_table(rows, family, papers, methods, note, kind, label):
    """One of SMALL_TABLES, a table float with a threeparttable (the note on the shaded cells in its tablenotes). Per
    paper, one row per theoretical eps: the paper's bound, the methods, then one Diff cell with Delta of the bold bound
    against the paper's (in DELTA_COLOR, no std; the main table has it) and Delta% in parentheses: '$-1.28$ ($-41\\%$)'.
    None when no paper has a row."""
    symbol = r"\varepsilon" if family == "eps_delta" else r"\mu"
    blocks = [(paper, block) for paper in papers if not (block := main_rows(rows, paper, family)).empty]
    if not blocks:
        return None
    n_reps = pd.concat([block.n_reps for _, block in blocks]).dropna()
    seeds = (f"{int(n_reps.min()) if len(n_reps) else MIN_REPETITIONS} seeds" if n_reps.nunique() <= 1
             else f"at least {int(n_reps.min())} seeds")
    n_bounds = 1 + len(methods)    # the paper's bound and the methods
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Computation of lower bounds $\underline{symbol}$ for prior {kind} audits using different "
             rf"methods. Each result is averaged over {seeds}, and the $\pm$ represents 1 standard deviation. Best valid "
             r"results are in bold. Diff: "
             + colored(rf"$\Delta \,\underline{{{symbol}}}$, difference between the best valid bound and the bound of "
                       r"the paper's method;")
             + r" in parentheses, the relative difference, in \%.}",
             rf"\label{{{label}}}",
             r"\begin{threeparttable}",
             rf"\begin{{tabularx}}{{\columnwidth}}{{@{{}} >{{\raggedright\arraybackslash}}X {'c ' * (n_bounds + 2)}@{{}}}}",
             r"\toprule",
             rf" & & \multicolumn{{{n_bounds}}}{{c}}{{Lower bound $\underline{symbol}$}} & Diff \\",
             rf"\cmidrule(lr){{3-{2 + n_bounds}}} \cmidrule(l){{{3 + n_bounds}-{3 + n_bounds}}}",
             " & ".join(["Paper", rf"${symbol}_\text{{th}}$", "Paper's"] + [COLUMN_LABELS[m] for m in methods]
                        + [colored(rf"$\Delta \,\underline{{{symbol}}}$")]) + r" \\",
             r"\midrule"]
    for k, (paper, block) in enumerate(blocks):
        if k > 0:
            lines.append(r"\addlinespace[4pt]")
        for i, (_, r) in enumerate(block.iterrows()):
            *bounds, delta, delta_pct = bound_cells(r, MAIN_TABLE[paper]["valid"], methods, delta_std=False)
            name = rf"\multirow{{{len(block)}}}{{=}}{{{paper_name(paper)}}}" if i == 0 else ""
            diff = colored(delta) + (f" ({delta_pct})" if delta_pct != "--" else "")
            lines.append(" & ".join([name, number(r.claimed)] + bounds + [diff]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    if not all(MAIN_TABLE[paper]["valid"] for paper, _ in blocks):
        lines += [r"\begin{tablenotes}[flushleft]",
                  rf"\item \textcolor{{lightgray}}{{\rule[0ex]{{3ex}}{{1.5ex}}}} {note}: not a valid lower bound at "
                  r"confidence \(1-\gamma\).",
                  r"\end{tablenotes}"]
    lines += [r"\end{threeparttable}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", default="eps_delta", choices=["eps_delta", "mu_gdp"])
    parser.add_argument("--csv", type=Path, default=BOUNDS_PATH)
    args = parser.parse_args()
    summary = summarize(pd.read_csv(args.csv), args.family)
    one_run = one_run_summary(ONE_RUN_DIR if args.family == "eps_delta" else Path("/nonexistent"))   # eps only
    suffix = "" if args.family == "eps_delta" else "_mu"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"prior_audits_results{suffix}.tex"
    path.write_text(header(args.csv) + main_table(summary, one_run, args.family))
    print(f"wrote {path}")
    rows = pd.concat([summary, one_run], ignore_index=True)
    notes = [r"Also \usepackage{threeparttable}" + (f"; the colour {DELTA_COLOR} must be defined." if DELTA_COLOR else ".")]
    for name, spec in SMALL_TABLES.items():
        table = small_table(rows, args.family, **spec)
        if table is None:
            print(f"skipped {name}: no row in the {args.family} family")
            continue
        path = TABLES_DIR / f"prior_audits_{name}{suffix}.tex"
        path.write_text(header(args.csv, notes) + table)
        print(f"wrote {path}")
