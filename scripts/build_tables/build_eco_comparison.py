import json
import glob
from pathlib import Path

def gather_summaries():
    project_root = Path(__file__).resolve().parent.parent.parent
    runs_dir = project_root / "outputs" / "runs"
    
    summary_files = glob.glob(str(runs_dir / "**/*_summary.json"), recursive=True)
    
    data = []
    for f_path in summary_files:
        try:
            with open(f_path, "r", encoding="utf-8") as f:
                d = json.load(f)
                d["file_path"] = f_path
                data.append(d)
        except Exception as e:
            print(f"Error reading {f_path}: {e}")
            
    return data

def main():
    data = gather_summaries()
    
    print("# ECO-CrisisPrompt (Architecture C) Experimental Results\n")
    
    # Group by task
    tasks = ["humaid_standard", "cb_humanitarian", "cb_informativeness"]
    
    for task in tasks:
        task_data = [d for d in data if d.get("task") == task]
        if not task_data:
            continue
            
        print(f"## Task: {task}")
        print("-" * 40)
        
        # Determine metrics based on task
        is_binary = (task == "cb_informativeness")
        
        if is_binary:
            headers = ["Method", "Opt Model", "Eval Model", "F1", "Precision", "Recall", "Parse Rate", "Opt Calls", "Eval Calls", "Wall Time (s)"]
            keys = ["f1", "precision", "recall"]
        else:
            headers = ["Method", "Opt Model", "Eval Model", "Macro-F1", "Critical Recall", "Accuracy", "Parse Rate", "Opt Calls", "Eval Calls", "Wall Time (s)"]
            keys = ["macro_f1", "critical_recall_macro", "accuracy"]
            
        # Format table
        header_str = " | ".join(headers)
        divider_str = " | ".join(["---"] * len(headers))
        print(f"| {header_str} |")
        print(f"| {divider_str} |")
        
        # Sort task_data by method and eval model size
        def sort_key(d):
            method = d.get("method", "")
            eval_model = d.get("evaluator_model", "")
            # extract size
            size = 0.0
            if "0.8b" in eval_model: size = 0.8
            elif "2b" in eval_model: size = 2.0
            elif "4b" in eval_model: size = 4.0
            elif "9b" in eval_model: size = 9.0
            elif "27b" in eval_model: size = 27.0
            return (method, size)
            
        task_data.sort(key=sort_key)
        
        for d in task_data:
            method_name = d.get("method", "").split("_c_")[0].upper()
            opt_model = d.get("optimizer_model", "")
            eval_model = d.get("evaluator_model", "")
            
            m1 = d.get(keys[0], 0.0)
            m2 = d.get(keys[1], 0.0)
            m3 = d.get(keys[2], 0.0)
            
            parse_rate = d.get("parse_success_rate", 0.0)
            opt_calls = d.get("optimizer_calls", 0)
            eval_calls = d.get("evaluator_calls", 0)
            elapsed = d.get("elapsed_s", 0.0)
            
            row = [
                method_name,
                opt_model,
                eval_model,
                f"{m1:.4f}" if m1 is not None else "N/A",
                f"{m2:.4f}" if m2 is not None else "N/A",
                f"{m3:.4f}" if m3 is not None else "N/A",
                f"{parse_rate:.1%}" if parse_rate is not None else "N/A",
                str(opt_calls),
                str(eval_calls),
                f"{elapsed:.1f}" if elapsed is not None else "N/A"
            ]
            print(f"| {' | '.join(row)} |")
        print()

if __name__ == "__main__":
    main()
