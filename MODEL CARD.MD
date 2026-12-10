Model card: incident-sla-model
Purpose

Predicts, at the moment an IT incident is opened, whether it will be resolved within its SLA (made_sla). Intended use: triage support, flagging incidents likely to breach SLA so they can be prioritised early. Not intended for: staff performance evaluation or any decision about individual people.

Data
Source: UCI Incident Management Process Enriched Event Log (event log, one row per update).
Cleaned to one row per incident (23,362 incidents), registered in Azure ML as data asset incidents-clean:1.
Features use only information known when the incident is opened (no leakage): caller, opener, location, category, subcategory, symptom, assignment group, assignee, impact, urgency, priority, hour, weekday, flags.
Target: made_sla, taken from the last event of each incident. About 76% of incidents meet SLA.
Split: time-based, oldest 80% train, newest 20% test.
Model versions
Version	Model	ROC-AUC	F1	Notes
Iteration 1	Logistic regression	0.785	0.845	Baseline
Iteration 2 (registered, v1)	Random forest (200 trees, min leaf 5, balanced)	0.809	0.801	Chosen on ROC-AUC

Selection metric: ROC-AUC, because it does not depend on a threshold or on the 76/24 class balance. The random forest ranks incidents better but has lower F1 at the default 0.5 threshold. Threshold tuning is future work.

Quality gate (CI)

quality_gate.json: ROC-AUC and F1 must be at least 0.75 and no more than 0.02 below the registered model. GitHub Actions runs the unit tests and this gate on every push; a worse model turns the build red.

Monitoring and retraining
Drift: Population Stability Index per feature (< 0.1 stable, 0.1 to 0.25 watch, >= 0.25 drift).
Latest check: drift in opened_by (PSI 0.86) and assigned_to (0.31); other features stable or on watch.
Retraining: champion vs challenger on the same hold-out; the challenger is promoted only if it passes the gate. Latest run: champion ROC-AUC 0.8106, challenger 0.8206, so the challenger was promoted.
Limitations and risks
Person-related features (caller, opener, assignee) can encode individual behaviour and drift as staff change.
A single dataset from one organisation and period; performance elsewhere is unknown.
Moderate performance (ROC-AUC about 0.81): predictions support triage, they do not replace judgement.
Lineage and ownership

Data asset incidents-clean:1 -> Azure ML jobs baseline-v1, improved-v2 (experiment incident-sla) -> registered model incident-sla-model v1 (tags: iteration, selection_metric, roc_auc, f1, data_asset). Code: GitHub repository with CI. Owner: Sean Sweeney. 