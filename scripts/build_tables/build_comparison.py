"""Build comprehensive comparison table across all methods and tasks."""
import csv
from pathlib import Path

rows = []

# 1. LLM baselines
llm_data = {
    ("zero_shot", "humaid_standard"): {"MF1": 0.4844, "Acc": 0.694, "CritR": 0.5213},
    ("event_context", "humaid_standard"): {"MF1": 0.4646, "Acc": 0.696, "CritR": 0.4982},
    ("few_shot", "humaid_standard"): {"MF1": 0.4727, "Acc": 0.672, "CritR": 0.4990},
    ("event_context_few_shot", "humaid_standard"): {"MF1": 0.4758, "Acc": 0.680, "CritR": 0.5042},
    ("zero_shot", "cb_humanitarian"): {"MF1": 0.4705, "Acc": 0.674, "CritR": 0.6177},
    ("event_context", "cb_humanitarian"): {"MF1": 0.4743, "Acc": 0.658, "CritR": 0.6296},
    ("few_shot", "cb_humanitarian"): {"MF1": 0.4582, "Acc": 0.652, "CritR": 0.5791},
    ("event_context_few_shot", "cb_humanitarian"): {"MF1": 0.4491, "Acc": 0.644, "CritR": 0.5714},
    ("zero_shot", "cb_informativeness"): {"F1": 0.7148, "Acc": 0.708, "Prec": 0.8673, "Rec": 0.6080},
    ("event_context", "cb_informativeness"): {"F1": 0.7227, "Acc": 0.716, "Prec": 0.8768, "Rec": 0.6146},
    ("few_shot", "cb_informativeness"): {"F1": 0.7400, "Acc": 0.726, "Prec": 0.8628, "Rec": 0.6478},
    ("event_context_few_shot", "cb_informativeness"): {"F1": 0.7486, "Acc": 0.734, "Prec": 0.8684, "Rec": 0.6578},
}
for (strategy, task), metrics in llm_data.items():
    row = {"Method": strategy, "Task": task, "Model": "qwen3.5:27b"}
    row.update({k: f"{v:.4f}" for k, v in metrics.items()})
    rows.append(row)

# 2. ProTeGi
for task, metrics in [
    ("humaid_standard", {"MF1": 0.4844, "Acc": 0.694, "CritR": 0.5213}),
    ("cb_humanitarian", {"MF1": 0.4705, "Acc": 0.674, "CritR": 0.6177}),
    ("cb_informativeness", {"F1": 0.8581, "Acc": 0.826, "Prec": 0.8429, "Rec": 0.8738}),
]:
    row = {"Method": "ProTeGi", "Task": task, "Model": "qwen3.5:27b"}
    row.update({k: f"{v:.4f}" for k, v in metrics.items()})
    rows.append(row)

# 3. IDAP-APE
for task, metrics in [
    ("humaid_standard", {"MF1": 0.4949, "Acc": 0.708, "CritR": 0.5224}),
    ("cb_humanitarian", {"MF1": 0.4436, "Acc": 0.666, "CritR": 0.5511}),
    ("cb_informativeness", {"F1": 0.7135, "Acc": 0.706, "Prec": 0.8632, "Rec": 0.6080}),
]:
    row = {"Method": "IDAP-APE", "Task": task, "Model": "qwen3.5:27b"}
    row.update({k: f"{v:.4f}" for k, v in metrics.items()})
    rows.append(row)

# 4. ECO-CrisisPrompt
for task, metrics in [
    ("humaid_standard", {"MF1": 0.4833, "Acc": 0.662, "CritR": 0.5641, "WF1": 0.6868}),
    ("cb_humanitarian", {"MF1": 0.4803, "Acc": 0.710, "CritR": 0.6290, "WF1": 0.7178}),
    ("cb_informativeness", {"F1": 0.8187, "Acc": 0.790, "Prec": 0.8525, "Rec": 0.7874}),
]:
    row = {"Method": "ECO-CrisisPrompt", "Task": task, "Model": "qwen3.5:27b"}
    row.update({k: f"{v:.4f}" for k, v in metrics.items()})
    rows.append(row)

# Write TSV
out = Path("outputs/tables/table_full_comparison.csv")
fieldnames = ["Method", "Task", "Model", "MF1", "F1", "WF1", "Acc", "CritR", "Prec", "Rec"]
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        row_filled = {k: r.get(k, "") for k in fieldnames}
        writer.writerow(row_filled)
print(f"Written to {out}")
print()

# Print markdown tables per task
print("## Full Method Comparison (qwen3.5:27b, 500 test samples)")
print()

print("### HumAID (humanitarian classification, 11 classes)")
print()
print("| Method | MF1 | CritR | Acc |")
print("|--------|------|-------|-----|")
for r in rows:
    if r["Task"] == "humaid_standard":
        mf1 = r.get("MF1", "")
        critr = r.get("CritR", "")
        acc = r.get("Acc", "")
        print(f"| {r['Method']} | {mf1} | {critr} | {acc} |")

print()
print("### CrisisBench Humanitarian (binary + humanitarian categories)")
print()
print("| Method | MF1 | CritR | Acc |")
print("|--------|------|-------|-----|")
for r in rows:
    if r["Task"] == "cb_humanitarian":
        mf1 = r.get("MF1", "")
        critr = r.get("CritR", "")
        acc = r.get("Acc", "")
        print(f"| {r['Method']} | {mf1} | {critr} | {acc} |")

print()
print("### CrisisBench Informativeness (binary)")
print()
print("| Method | F1 | Prec | Rec | Acc |")
print("|--------|------|------|------|-----|")
for r in rows:
    if r["Task"] == "cb_informativeness":
        f1 = r.get("F1", "")
        prec = r.get("Prec", "")
        rec = r.get("Rec", "")
        acc = r.get("Acc", "")
        print(f"| {r['Method']} | {f1} | {prec} | {rec} | {acc} |")

# Compute key improvements
print()
print("## Key Findings")
print()

# HumAID CritR improvements
print("### HumAID Critical Recall Improvements over baselines:")
eco_humaid_critr = 0.5641
print(f"  ECO-CrisisPrompt: {eco_humaid_critr:.4f}")
print(f"  vs zero_shot: {eco_humaid_critr - 0.5213:.4f} (+{(eco_humaid_critr - 0.5213)/0.5213*100:.1f}%)")
print(f"  vs event_context: {eco_humaid_critr - 0.4982:.4f} (+{(eco_humaid_critr - 0.4982)/0.4982*100:.1f}%)")
print(f"  vs ProTeGi: {eco_humaid_critr - 0.5213:.4f} (+{(eco_humaid_critr - 0.5213)/0.5213*100:.1f}%)")
print(f"  vs IDAP-APE: {eco_humaid_critr - 0.5224:.4f} (+{(eco_humaid_critr - 0.5224)/0.5224*100:.1f}%)")

# CB Humanitarian CritR
eco_cbh_critr = 0.6290
best_baseline_cbh = 0.6296  # event_context
print()
print("### CB Humanitarian Critical Recall:")
print(f"  ECO-CrisisPrompt: {eco_cbh_critr:.4f}")
print(f"  vs event_context (best baseline): {eco_cbh_critr - best_baseline_cbh:.4f} ({(eco_cbh_critr - best_baseline_cbh)/best_baseline_cbh*100:.1f}%)")
print(f"  vs ProTeGi: {eco_cbh_critr - 0.6177:.4f} (+{(eco_cbh_critr - 0.6177)/0.6177*100:.1f}%)")
print(f"  vs IDAP-APE: {eco_cbh_critr - 0.5511:.4f} (+{(eco_cbh_critr - 0.5511)/0.5511*100:.1f}%)")

# CB Informativeness F1
eco_cbi_f1 = 0.8187
print()
print("### CB Informativeness F1:")
print(f"  ECO-CrisisPrompt: {eco_cbi_f1:.4f}")
print(f"  vs zero_shot: {eco_cbi_f1 - 0.7148:.4f} (+{(eco_cbi_f1 - 0.7148)/0.7148*100:.1f}%)")
print(f"  vs ProTeGi: {eco_cbi_f1 - 0.8581:.4f} ({(eco_cbi_f1 - 0.8581)/0.8581*100:.1f}%)")
print(f"  vs IDAP-APE: {eco_cbi_f1 - 0.7135:.4f} (+{(eco_cbi_f1 - 0.7135)/0.7135*100:.1f}%)")