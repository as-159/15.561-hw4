"""Build the project website (docs/*.html) from results/metrics.json.

Every number on the page is filled in from metrics.json, so the page always
matches the latest pipeline run. Usage:  python scripts/build_site.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(x, d=1):
    """Format a fraction as a percentage string.

    :param x: fraction, e.g. 0.178
    :param d: decimal places
    :return: string like '17.8%'
    """
    return f"{100 * x:.{d}f}%"


def f3(x):
    """Format a number with three decimals.

    :param x: number
    :return: string
    """
    return f"{x:.3f}"


def ntd(x):
    """Format an NTD amount with thousands separators.

    :param x: amount
    :return: string like 'NT$584,221'
    """
    return f"NT${x:,.0f}"


def build(M):
    """Render the HTML page.

    :param M: metrics dict loaded from results/metrics.json
    :return: HTML string
    """
    T, D, S, B, CT = M["test"], M["data_profile"], M["split"], M["bootstrap"], M["campaign_test"]
    camp, L, E = M["campaign_assumptions"], M["leakage_demo"]["test"], M["errors"]
    seg = {s["segment"]: s for s in M["segments"]}
    imp = list(M["permutation_importance_val_logloss"].items())[:5]

    def ci(metric, k):
        return f"[{f3(B[metric][k]['lo'])}, {f3(B[metric][k]['hi'])}]"

    rows = ""
    for k, name in [("rule", "Rule baseline (non-AI)"), ("logreg", "Logistic regression"), ("gbm", "Gradient boosting (chosen)")]:
        t = T[k]
        rows += (f"<tr><td>{name}</td><td>{f3(t['log_loss'])}</td><td>{f3(t['roc_auc'])} <span class=ci>{ci('roc_auc', k)}</span></td>"
                 f"<td>{f3(t['pr_auc'])} <span class=ci>{ci('pr_auc', k)}</span></td><td>{f3(t['brier'])}</td>"
                 f"<td>{pct(t['precision'])}</td><td>{pct(t['recall'])}</td><td>{pct(t['precision_top10pct'])}</td></tr>")
    rows += (f"<tr class=muted><td>Predict the average churn rate for everyone</td><td>{f3(T['prior_only']['log_loss'])}</td>"
             f"<td>0.500</td><td>{f3(T['prior_only']['pr_auc'])}</td><td>-</td><td>-</td><td>0%</td><td>-</td></tr>")

    seg_rows = "".join(
        f"<tr><td>{s['segment']}</td><td>{s['n']:,}</td><td>{pct(s['churn_rate'])}</td><td>{f3(s['rule_auc'])}</td>"
        f"<td>{f3(s['logreg_auc'])}</td><td>{f3(s['gbm_auc'])}</td></tr>" for s in M["segments"])
    imp_list = "".join(f"<li><code>{k}</code></li>" for k, _ in imp)
    exp_m = D["expiry_month_as_of_cutoff"]
    gp = M["gbm_best_params"]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Predicting Subscriber Churn</title>
<style>
:root{{--bg:#fcfcfb;--fg:#0b0b0b;--muted:#52514e;--line:#e6e5e0;--accent:#2a78d6;--card:#f4f3f0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--fg:#f0efec;--muted:#c3c2b7;--line:#3a3a38;--accent:#3987e5;--card:#242423}}
 img{{background:#fcfcfb;border-radius:6px}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:32px 16px 80px}}
h1{{font-size:2rem;line-height:1.2;margin:0 0 8px}} h2{{margin-top:48px;border-top:1px solid var(--line);padding-top:24px}}
.sub{{color:var(--muted);margin-top:0}} img{{max-width:100%;height:auto;display:block;margin:16px 0}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}
.kpi{{background:var(--card);border-radius:8px;padding:14px 16px}} .kpi b{{display:block;font-size:1.6rem}} .kpi span{{color:var(--muted);font-size:.85rem}}
.tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.9rem}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}}
th{{color:var(--muted);font-weight:600}} .ci{{color:var(--muted);font-size:.78rem;white-space:nowrap}} .muted td{{color:var(--muted)}}
.callout{{background:var(--card);border-left:4px solid var(--accent);padding:12px 16px;border-radius:4px}}
code{{font-size:.88em}} a{{color:var(--accent)}}
</style></head><body><main>
<h1>Predicting Subscriber Churn</h1>
<p class=sub>15.561 HW4 &middot; KKBox music streaming data (WSDM Cup 2018) &middot; all numbers come from <code>results/metrics.json</code> (seed {M['seed']})</p>

<div class=kpis>
<div class=kpi><b>{f3(T['gbm']['roc_auc'])}</b><span>Test ROC AUC, gradient boosting</span></div>
<div class=kpi><b>{f3(T['rule']['roc_auc'])}</b><span>Test ROC AUC, non-AI rule</span></div>
<div class=kpi><b>{pct(T['gbm']['precision_top10pct'])}</b><span>Share of the top 10% of scores who really churn (base rate {pct(S['test_churn'])})</span></div>
<div class=kpi><b>{ntd(CT['gbm_threshold'])}</b><span>Illustrative campaign value vs {ntd(CT['rule_flags'])} for the rule</span></div>
</div>

<h2>1. The problem</h2>
<p>KKBox is a subscription music service in Taiwan. A subscriber <b>churns</b> if they do not start a new paid subscription within 30 days after their current one expires
(the official WSDM definition, implemented in <code>WSDMChurnLabeller.scala</code>). The business decision is simple:
<b>who should get a retention offer before their subscription runs out?</b> Offers cost money, so sending one to everyone loses money, and sending none means losing subscribers we could have kept.</p>
<p>In the terms used in class, this is an <b>"umbrella" prediction problem</b>, not a "rain dance". The retention team needs to know <i>who is likely to leave</i> (Y) in order to target offers.
The prediction itself does not change who leaves. (Whether an offer actually <i>causes</i> someone to stay is a separate, causal question. See <a href="limitations.html">Limitations</a>.)</p>

<h2>2. Why AI/ML, and what the non-AI alternative is</h2>
<p>A retention team <i>can</i> do this without ML. A typical CRM rule flags anyone who turned auto-renew off, cancelled, or has not paid in more than one billing cycle (31 days).
That rule is transparent and cheap. But churn depends on combinations of payment history, plan, timing, price and tenure that nobody can write down by hand.
This is the "we can't always write down the relationship" kind of hard problem. We have about 93k labelled examples, so a model can <b>learn</b> the rule from data.
ML adds value only if it beats the hand-written rule on data it has never seen. <a href="results.html">Results</a> tests exactly that.</p>

<h2>3. Data</h2>
<ul>
<li><b>Transactions:</b> <code>transactions_v2.csv</code> from the
<a href="https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data">Kaggle WSDM KKBox Churn Prediction Challenge</a>, also mirrored on
<a href="https://data.mendeley.com/datasets/mv3f8bdrvy/1">Mendeley Data (doi:10.17632/mv3f8bdrvy.1, CC BY 4.0)</a>.
{M['data_quality']['rows_in']:,} payment and cancellation events for {M['data_quality']['users']:,} users (plan length, price, amount paid, auto-renew, cancel flag, dates).
Validation found {M['data_quality']['rows_invalid']} invalid and {M['data_quality']['rows_duplicate']} duplicate rows.</li>
<li><b>Labels:</b> <code>train_v2.csv</code> from the same competition: is_churn for {D['labelled_users']:,} users whose subscriptions expired in <b>March 2017</b> ({pct(D['label_churn_rate_all'])} churn).</li>
</ul>
<div class=callout><b>The key data decision: a time cutoff.</b> {pct(D['share_tx_in_label_month'])} of the transactions in this file happen <i>in March 2017</i>.
That is the same month whose renewals define the label. If we build features from them, the model is shown the answer.
So every feature is computed <b>only from transactions on or before 2017-02-28</b>, which is what the retention team would actually know when it has to decide.
This leaves <b>{D['model_population']:,} labelled users</b> with some payment history before the cutoff (churn rate {pct(D['model_population_churn_rate'])}). That group is our population.</div>
<p>Each user becomes one row of {len(M['permutation_importance_val_logloss'])} features: details of the latest transaction (plan length, price, amount paid, discount, auto-renew, cancel, payment method),
days until the membership expires, days since the last payment, tenure, number of transactions and cancellations, total and average spend, and so on (<code>churn/features.py</code>).</p>

<h2>4. Inputs, outputs and models</h2>
<p><b>Input:</b> a user's transaction history up to the decision date. <b>Output:</b> a churn probability between 0 and 1, plus a yes/no "send offer" decision.
The decision uses a cut-off derived from the campaign economics: send the offer when P(churn) &times; success rate &times; value saved &gt; offer cost, which gives
P &gt; {f3(M['decision_threshold'])}.</p>
<div class=tbl><table><tr><th>Approach</th><th>Why consider it</th><th>Trade-offs</th></tr>
<tr><td>Rule baseline (non-AI)</td><td>What a CRM team would write: auto-renew off, or cancelled, or no payment in more than 31 days</td><td>Transparent and needs no training, but cannot rank users and misses churners who look normal</td></tr>
<tr><td>Logistic regression</td><td>Simple, interpretable ML baseline; well-calibrated probabilities</td><td>Assumes effects add up in a straight line (after a log transform), so it cannot capture interactions like "auto-renew ON <i>but</i> last paid 3 weeks ago"</td></tr>
<tr><td><b>Gradient-boosted trees</b> (sklearn <code>HistGradientBoostingClassifier</code>)</td><td>Usually the strongest method for tabular data; learns interactions and thresholds; handles the categorical payment method</td><td>Less transparent (we use permutation importance to explain it); more settings to tune</td></tr>
</table></div>
<p>We chose gradient boosting over a neural network because, on mid-sized tabular data, tree ensembles usually match or beat neural networks at a fraction of the tuning effort.
Settings were tuned over a 12-point grid using <i>validation</i> log loss. The best was learning rate {gp['learning_rate']}, {gp['max_leaf_nodes']} leaves, L2 penalty {gp['l2_regularization']}, and {gp['n_trees']} trees chosen by early stopping.</p>

<h2>5. How we evaluated</h2>
<ul>
<li>Stratified split <b>60/20/20</b>: train {S['train']:,} / validation {S['validation']:,} / test {S['test']:,}. All model choices (settings, threshold logic) used train and validation only. The <b>test set was scored once</b>, at the end.</li>
<li><b>Accuracy is misleading here.</b> Only {pct(S['test_churn'])} of users churn, so "predict nobody churns" is already {pct(T['prior_only']['accuracy_always_stay'])} accurate. We report:
 <b>log loss</b> (the official competition metric; rewards honest probabilities), <b>ROC AUC</b> (ranking), <b>PR AUC</b> (ranking that focuses on the rare churners),
 <b>Brier score</b> and a <b>calibration</b> plot, <b>precision/recall</b> at the decision threshold, <b>precision among the top 10%</b> of scores (who would get a limited offer budget), and expected campaign value.</li>
<li>95% confidence intervals come from a paired bootstrap on the test set (500 resamples).</li>
</ul>

<h2>6. Results</h2>
<div class=tbl><table><tr><th>Model (test set)</th><th>Log loss &darr;</th><th>ROC AUC &uarr; <span class=ci>95% CI</span></th><th>PR AUC &uarr; <span class=ci>95% CI</span></th><th>Brier &darr;</th><th>Precision</th><th>Recall</th><th>Precision, top 10%</th></tr>
{rows}</table></div>
<p>Gradient boosting beats the rule by <b>{f3(B['roc_auc']['diff_gbm_minus_rule']['mean'])}</b> ROC AUC (95% CI {f3(B['roc_auc']['diff_gbm_minus_rule']['lo'])} to {f3(B['roc_auc']['diff_gbm_minus_rule']['hi'])}).
At the cost-based threshold it catches {pct(T['gbm']['recall'])} of churners at {pct(T['gbm']['precision'])} precision. The rule catches {pct(T['rule']['recall_flag'])} at {pct(T['rule']['precision_flag'])}.
Logistic regression comes close on ROC AUC but is clearly worse on PR AUC and log loss. Interactions matter, which is why we chose the tree model.</p>
<img src="figures/roc_pr.png" alt="ROC and precision-recall curves on the test set for the three approaches">
<img src="figures/calibration.png" alt="Calibration curves: predicted vs observed churn by decile" style="max-width:480px">
<p>The probabilities are well calibrated, so "0.3" really means roughly 30% of such users churn. That matters because the offer decision multiplies the probability by money.</p>

<h3>Business value (illustrative)</h3>
<p>Assumptions (not from data): a saved subscriber is worth {ntd(camp['value_of_saved_user_ntd'])} (6 months at 149/month), an offer costs {ntd(camp['offer_cost_ntd'])},
and {pct(camp['offer_success_rate'], 0)} of would-be churners who get the offer stay. On the {CT['n_test']:,} test users:
the model at its threshold targets {CT['gbm_n_targeted']:,} users and is worth about <b>{ntd(CT['gbm_threshold'])}</b>. The rule targets {CT['rule_n_targeted']:,} users and is worth {ntd(CT['rule_flags'])}.
Sending the offer to everyone <i>loses</i> {ntd(-CT['everyone'])}.</p>
<img src="figures/profit_curve.png" alt="Expected campaign value against the share of users targeted">

<h3>What the model relies on</h3>
<p>Permutation importance on the validation set shows the model's strongest signals: <ol>{imp_list}</ol>
In plain terms, <b>timing</b> dominates: when the membership expires, how long ago the user last paid, and how long they have been a customer. Most loyal auto-renewers were billed in the last week of February. Users whose last payment was several weeks earlier are much more likely to leave.</p>
<img src="figures/importance.png" alt="Permutation importance of the top features">

<h2>7. Where it still fails</h2>
<img src="figures/segments.png" alt="ROC AUC by segment for each approach">
<div class=tbl><table><tr><th>Segment (test)</th><th>n</th><th>Churn rate</th><th>Rule AUC</th><th>LogReg AUC</th><th>GBM AUC</th></tr>{seg_rows}</table></div>
<ul>
<li><b>Missed churners look loyal.</b> {E['false_negatives']} churners were missed at the threshold, and {pct(E['fn_share_auto_renew_on'], 0)} of them had auto-renew ON.
Nothing in the payment log tells them apart from people who stay. This is likely <i>irreducible error</i> without data on listening behaviour or customer-service contacts.</li>
<li><b>Ranking is weaker for older or irregular histories</b> (last payment before Feb 2017: AUC {f3(seg['Last payment before Feb 2017']['gbm_auc'])} vs {f3(seg['Last payment in Feb 2017']['gbm_auc'])}). These users are few, so the model has fewer examples like them.</li>
<li><b>False alarms:</b> {E['false_positives']} users were flagged but stayed. At these costs a false alarm costs far less than a missed churner, which is why the threshold is low.</li>
</ul>

<h2>8. A cautionary result: data leakage</h2>
<img src="figures/leakage.png" alt="Test AUC of the rule, honest model, and leaky model">
<p>If we compute the same features through 2017-03-31, the same model on the same users scores ROC AUC <b>{f3(L['roc_auc'])}</b> and log loss {f3(L['log_loss'])}. It looks almost perfect.
That is not skill. A March renewal row <i>is</i> the outcome, so features like "days since last payment" simply read off whether the user renewed.
Many public notebooks for this competition build features from <code>transactions_v2</code> for <code>train_v2</code> users and report scores like these.
The honest number is {f3(T['gbm']['roc_auc'])}.</p>

<h2>9. Error handling</h2>
<ul>
<li><code>churn/data.py</code> checks that the required columns exist, the file is not empty, dates parse as YYYYMMDD, amounts are not negative, flags are 0/1, IDs are present and labels are unique and binary.
By default bad rows are dropped and counted (in this data: {M['data_quality']['rows_invalid']}); strict mode raises an error instead.</li>
<li><code>build_features</code> drops every transaction after the cutoff, and a unit test checks that changing a future row changes nothing. It raises a clear error if no history exists before the cutoff.</li>
<li><code>scripts/predict.py</code> scores a new file and exits with a readable message (not a stack trace) on a missing model, missing columns or an empty file. Unknown payment methods are handled by the model's categorical encoding.</li>
<li>11 unit tests (<code>tests/test_pipeline.py</code>) cover all of the above.</li>
</ul>

<h2>10. Limitations</h2>
<ul>
<li><b>Prediction, not persuasion.</b> The model finds who is <i>likely to leave</i>, not who an offer would <i>change</i>. Some high-risk users will leave anyway, and some offers go to people who would have stayed.
Measuring that needs a randomized experiment (an uplift model). The campaign numbers above are illustrative, under assumed costs and success rates.</li>
<li><b>Partial history.</b> Only {D['model_population']:,} of {D['labelled_users']:,} labelled users have any transactions before the cutoff in <code>transactions_v2</code>.
The full history (<code>transactions.csv</code>, members, daily listening logs) is in the original competition but was not used here. Results apply to this population, not to all KKBox users.</li>
<li><b>Label alignment.</b> Under the official labeller, March-cohort users should have memberships expiring in March. In this file, as of Feb 28, {pct(exp_m.get('2017-04', 0))} show an April expiry.
So the shared labels and this transaction file do not line up perfectly, and some patterns the model learns may reflect how the dataset was put together.</li>
<li><b>One month, one time period.</b> We only have labels for March 2017, so we could not test on a <i>later</i> month. Performance may drop as plans, prices and behaviour change over time (will it keep working?).</li>
<li><b>Fairness.</b> There are no demographic fields in these files, so we could not check whether errors fall unevenly on particular groups.</li>
</ul>

<h2>Reproduce</h2>
<p>Code, data and step-by-step instructions are in the <a href="https://github.com/as-159/15.561-hw4">GitHub repository</a> (see README). One command, <code>python scripts/run_pipeline.py</code>, reproduces every number and figure on this page in about 90 seconds.</p>
</main></body></html>
"""


SECTIONS = [  # (anchor id, short label) for the 10 numbered sections, in order
    ("problem", "The problem"), ("why-ml", "Why AI/ML"), ("data", "Data"),
    ("models", "Inputs, outputs &amp; models"), ("evaluation", "How we evaluated"),
    ("results", "Results"), ("failures", "Where it fails"), ("leakage", "Data leakage"),
    ("error-handling", "Error handling"), ("limitations", "Limitations"),
]
GROUPS = [  # (file name, page title, teaser for the home page, section indices)
    ("problem.html", "Problem &amp; why AI/ML",
     "The retention decision, and why a learned model could beat a hand-written rule.", [0, 1]),
    ("approach.html", "Data, models &amp; evaluation",
     "Where the data comes from, the leakage-safe cutoff, the models compared, and how they were tested.", [2, 3, 4]),
    ("results.html", "Results &amp; limitations",
     "Performance on unseen users, where it fails, the leakage trap, error handling, and limitations.", [5, 6, 7, 8, 9]),
]
# Which page each section lives on, for cross-links such as "results.html#leakage".
SECTION_PAGE = {SECTIONS[i][0]: f for f, _, _, idx in GROUPS for i in idx}
# Old one-page-per-section file names, rewritten to their new location.
OLD_LINKS = {f'href="{a}.html"': f'href="{SECTION_PAGE[a]}#{a}"' for a, _ in SECTIONS}

EXTRA_CSS = """
.wrap{display:grid;grid-template-columns:220px minmax(0,1fr);gap:40px;max-width:1180px;margin:0 auto;padding:0 16px}
.wrap.has-toc{max-width:1340px}
header.top{border-bottom:1px solid var(--line);background:var(--bg);position:sticky;top:0;z-index:5}
header.top .in{max-width:1340px;margin:0 auto;padding:12px 16px;display:flex;align-items:center;gap:16px}
header.top a.brand{font-weight:700;color:var(--fg);text-decoration:none}
header.top a.repo{margin-left:auto;font-size:.9rem}
nav.side{position:sticky;top:64px;align-self:start;padding:32px 0;font-size:.92rem;min-width:0;max-height:calc(100vh - 64px);overflow-y:auto}
nav.side ol{list-style:none;margin:0;padding:0}
nav.side a{display:flex;gap:10px;padding:6px 10px;border-radius:6px;color:var(--muted);text-decoration:none}
nav.side a:hover{background:var(--card);color:var(--fg)}
nav.side a.on{background:var(--card);color:var(--fg);font-weight:600}
nav.side .n{color:var(--muted);min-width:1.4em;font-variant-numeric:tabular-nums}
main{max-width:820px;margin:0;padding:32px 0 64px}
main h2,main h3{scroll-margin-top:72px}
.eyebrow{color:var(--muted);font-size:.85rem;text-transform:uppercase;letter-spacing:.06em;margin:0 0 4px}
aside.toc{display:none;position:sticky;top:64px;align-self:start;padding:32px 0;font-size:.86rem;max-height:calc(100vh - 64px);overflow-y:auto}
aside.toc b{display:block;color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.06em;margin:0 0 8px 12px}
aside.toc ol{list-style:none;margin:0;padding:0;border-left:1px solid var(--line)}
aside.toc a{display:block;padding:4px 12px;margin-left:-1px;border-left:2px solid transparent;color:var(--muted);text-decoration:none;line-height:1.35}
aside.toc a:hover{color:var(--fg)} aside.toc a.on{color:var(--accent);border-left-color:var(--accent);font-weight:600}
aside.toc li.h3 a{padding-left:26px;font-size:.82rem}
details.toc-inline{background:var(--card);border-radius:8px;padding:10px 16px;margin:20px 0 8px;font-size:.92rem}
details.toc-inline summary{cursor:pointer;font-weight:600} details.toc-inline ol{margin:8px 0 0;padding-left:18px}
details.toc-inline li.h3{list-style:circle;margin-left:16px}
@media (min-width:1000px){.wrap.has-toc{grid-template-columns:200px minmax(0,1fr) 190px;gap:32px} aside.toc{display:block} details.toc-inline{display:none}}
.pager{display:flex;justify-content:space-between;gap:12px;margin-top:56px;border-top:1px solid var(--line);padding-top:20px}
.pager a{display:block;padding:10px 14px;border:1px solid var(--line);border-radius:8px;text-decoration:none;max-width:48%}
.pager a small{display:block;color:var(--muted)} .pager .next{margin-left:auto;text-align:right}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:16px 0 32px}
.cards a{display:block;background:var(--card);border-radius:8px;padding:16px;text-decoration:none;color:var(--fg);border:1px solid transparent}
.cards a:hover{border-color:var(--accent)} .cards b{display:block;margin-bottom:6px;font-size:1.05rem}
.cards p{color:var(--muted);font-size:.88rem;margin:0 0 8px} .cards ul{margin:0;padding-left:18px;font-size:.88rem}
.cards .n{color:var(--accent);font-weight:700;margin-right:6px}
ul.glance li{margin:6px 0}
@media (max-width:860px){.wrap{grid-template-columns:minmax(0,1fr);gap:0}
 nav.side{position:static;padding:12px 0 0;border-bottom:1px solid var(--line);max-height:none}
 nav.side > ol{display:flex;overflow-x:auto;gap:4px;padding-bottom:10px}
 nav.side a{white-space:nowrap}}
"""


# Highlights the "On this page" entry for the section currently on screen.
SCROLL_SPY = """<script>
(function(){
  var links=[].slice.call(document.querySelectorAll('aside.toc a'));
  var heads=links.map(function(a){return document.getElementById(a.getAttribute('href').slice(1));});
  function update(){
    var cur=0;
    for(var i=0;i<heads.length;i++){ if(heads[i] && heads[i].getBoundingClientRect().top<120) cur=i; }
    links.forEach(function(a,i){a.classList.toggle('on',i===cur);});
  }
  addEventListener('scroll',update,{passive:true}); addEventListener('resize',update); update();
})();
</script>"""


def add_h3_ids(section, prefix):
    """Give each <h3> in a section an id so it can be linked from the contents list.

    :param section: HTML of one numbered section
    :param prefix: the section's anchor id, used to keep h3 ids unique
    :return: tuple (updated HTML, list of (h3 id, h3 text))
    """
    subs = []

    def tag(m):
        text = m.group(1)
        anchor = f"{prefix}-" + re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")
        subs.append((anchor, re.sub(r"<[^>]+>", "", text)))
        return f'<h3 id="{anchor}">{text}</h3>'

    return re.sub(r"<h3>(.*?)</h3>", tag, section), subs


def split_sections(html):
    """Cut the single-page HTML into its CSS, header block and numbered sections.

    :param html: output of build()
    :return: tuple (css, intro_html, list of section HTML strings, reproduce_html)
    """
    css = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    body = re.search(r"<main>(.*?)</main>", html, re.S).group(1)
    for old, new in OLD_LINKS.items():
        body = body.replace(old, new)
    parts = re.split(r"(?=<h2>)", body)
    intro, sections = parts[0], parts[1:]
    reproduce = sections.pop() if sections[-1].startswith("<h2>Reproduce") else ""
    if len(sections) != len(SECTIONS):
        raise ValueError(f"expected {len(SECTIONS)} numbered sections, found {len(sections)}")
    sections = [s.replace("<h2>", f'<h2 id="{SECTIONS[i][0]}">', 1) for i, s in enumerate(sections)]
    return css, intro, sections, reproduce


def page(css, title, active, content, M, toc=""):
    """Wrap content in the shared site layout (top bar, side navigation).

    :param css: base stylesheet text
    :param title: browser-tab title
    :param active: file name of the current page ("index.html" for home)
    :param content: inner HTML of <main>
    :param M: metrics dict (for the seed in the footer)
    :param toc: HTML of the floating "On this page" list, or "" for none
    :return: complete HTML document
    """
    items = ""
    for g, (f, label, _, idx) in enumerate(GROUPS, 1):
        on = " class=on" if f == active else ""
        items += f'<li><a href="{f}"{on}><span class=n>{g}</span>{label}</a></li>'
    home_on = " class=on" if active == "index.html" else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}{EXTRA_CSS}</style></head><body>
<header class=top><div class=in><a class=brand href="index.html">Predicting Subscriber Churn</a>
<a class=repo href="https://github.com/as-159/15.561-hw4">Code &amp; data on GitHub</a></div></header>
<div class="wrap{' has-toc' if toc else ''}"><nav class=side aria-label="Site"><ol><li><a href="index.html"{home_on}><span class=n>&#8962;</span>Overview</a></li>{items}</ol></nav>
<main>{content}
<p class=sub style="margin-top:40px;font-size:.85rem">All numbers come from <code>results/metrics.json</code> (seed {M['seed']}), generated by <code>scripts/run_pipeline.py</code>.</p>
</main>{f'<aside class=toc aria-label="On this page"><b>On this page</b><ol>{toc}</ol></aside>' if toc else ''}</div>
{SCROLL_SPY if toc else ''}</body></html>
"""


def build_site(M):
    """Render the home page and one page per group of sections.

    :param M: metrics dict loaded from results/metrics.json
    :return: dict file name -> HTML
    """
    css, intro, sections, reproduce = split_sections(build(M))
    T, D, B, L = M["test"], M["data_profile"], M["bootstrap"], M["leakage_demo"]["test"]
    out = {}
    for g, (fname, label, teaser, idx) in enumerate(GROUPS):
        toc = ""
        for i in idx:
            sections[i], subs = add_h3_ids(sections[i], SECTIONS[i][0])
            toc += f'<li><a href="#{SECTIONS[i][0]}">{i + 1}. {SECTIONS[i][1]}</a></li>'
            toc += "".join(f'<li class=h3><a href="#{a}">{t}</a></li>' for a, t in subs)
        prev_ = ("index.html", "Overview") if g == 0 else GROUPS[g - 1][:2]
        nxt = GROUPS[g + 1] if g + 1 < len(GROUPS) else None
        pager = (f'<div class=pager><a href="{prev_[0]}"><small>&larr; Previous</small>{prev_[1]}</a>'
                 + (f'<a class=next href="{nxt[0]}"><small>Next &rarr;</small>{nxt[1]}</a>' if nxt else "")
                 + "</div>")
        content = (f"<p class=eyebrow>Part {g + 1} of {len(GROUPS)} &middot; sections {idx[0] + 1}&ndash;{idx[-1] + 1}</p>"
                   f"<h1>{label}</h1><p class=sub>{teaser}</p>"
                   f"<details class=toc-inline><summary>On this page</summary><ol>{toc}</ol></details>"
                   + "".join(sections[i] for i in idx) + pager)
        out[fname] = page(css, f"{label.replace('&amp;', '&')} · Churn", fname, content, M, toc=toc)

    cards = ""
    for g, (f, label, teaser, idx) in enumerate(GROUPS, 1):
        lis = "".join(f'<li>{i + 1}. {SECTIONS[i][1]}</li>' for i in idx)
        cards += f'<a href="{f}"><b><span class=n>{g}</span>{label}</b><p>{teaser}</p><ul>{lis}</ul></a>'

    def link(anchor, text):
        return f'<a href="{SECTION_PAGE[anchor]}#{anchor}">{text}</a>'

    glance = f"""<h2>At a glance</h2><ul class=glance>
<li><b>Question:</b> which KKBox subscribers whose plan expires in March 2017 will not renew within 30 days, so the retention team knows whom to target?</li>
<li><b>Data:</b> {D['model_population']:,} labelled subscribers, with features built only from payments up to <b>Feb 28, 2017</b>. That's the day before the month the labels are based on ({link('data', 'why')}).</li>
<li><b>Approach:</b> gradient-boosted trees, compared with logistic regression and a hand-written CRM rule ({link('models', 'details')}).</li>
<li><b>Result:</b> on held-out users, ROC AUC <b>{f3(T['gbm']['roc_auc'])}</b> vs <b>{f3(T['rule']['roc_auc'])}</b> for the rule
(gain {f3(B['roc_auc']['diff_gbm_minus_rule']['mean'])}, 95% CI {f3(B['roc_auc']['diff_gbm_minus_rule']['lo'])} to {f3(B['roc_auc']['diff_gbm_minus_rule']['hi'])}) ({link('results', 'results')}).</li>
<li><b>Main caveat:</b> using March data would inflate AUC to {f3(L['roc_auc'])}. That result is leakage, not skill ({link('leakage', 'see how')}). The model predicts <i>who</i> is likely to leave, not whether an offer would <i>change</i> their mind ({link('limitations', 'limitations')}).</li>
</ul>"""
    reproduce = reproduce.replace("on this page", "on this site")
    home = f"{intro}{glance}<h2>Read the full write-up</h2><div class=cards>{cards}</div>{reproduce}"
    out["index.html"] = page(css, "Predicting Subscriber Churn", "index.html", home, M)
    return out


if __name__ == "__main__":
    M = json.loads((ROOT / "results" / "metrics.json").read_text())
    docs = ROOT / "docs"
    pages = build_site(M)
    for fname, html in pages.items():
        (docs / fname).write_text(html)
    # Remove pages from older layouts that are no longer generated.
    for stale in docs.glob("*.html"):
        if stale.name not in pages:
            stale.unlink()
    (docs / ".nojekyll").write_text("")
    print(f"wrote {len(pages)} pages to {docs}")
