# evaluate_local.py

import os
import json
import subprocess
import time
from datetime import timedelta
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import f1_score
import numpy as np

def calculate_bootstrap_ci(data, metric_func, n_bootstraps=1000, alpha=0.95):
    y_true_all, y_pred_all = zip(*data)
    bootstrapped_scores = []
    n_samples = len(data)
    for _ in range(n_bootstraps):
        indices = np.random.choice(n_samples, n_samples, replace=True)
        y_true_sample = [y_true_all[i] for i in indices]
        y_pred_sample = [y_pred_all[i] for i in indices]
        score = metric_func(y_true_sample, y_pred_sample)
        bootstrapped_scores.append(score)
    p_lower = ((1.0 - alpha) / 2.0) * 100
    p_upper = (alpha + (1.0 - alpha) / 2.0) * 100
    return np.percentile(bootstrapped_scores, p_lower), np.percentile(bootstrapped_scores, p_upper)

def calculate_and_save_metrics(lmms_output_path: str, metrics_output_path: str, task_name: str, all_categories: list):
    print(f"Расчет метрик из файла: {lmms_output_path}")
    try:
        with open(lmms_output_path, 'r', encoding='utf-8') as f:
            results_data = json.load(f)
    except FileNotFoundError:
        print(f"Ошибка: Файл с результатами {lmms_output_path} не найден.")
        return None

    samples = results_data["samples"].get(task_name)
    if not samples:
        print(f"Ключ '{task_name}' не найден в 'samples'. Пропуск.")
        return None

    results = results_data["results"].get(task_name, {})

    custom_metrics = {}
    if "classification" in task_name:
        y_true = [s.get('true_label') for s in samples]
        y_pred = [s.get('primary_prediction') for s in samples]
        
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        bootstrap_data = list(zip(y_true, y_pred))
        f1_macro_ci = calculate_bootstrap_ci(bootstrap_data, lambda yt, yp: f1_score(yt, yp, average='macro', zero_division=0))
        custom_metrics = {"f1_macro": f1_macro, "f1_macro_95_ci": list(f1_macro_ci)}

    final_metrics = {"lmms_eval_results": results, "custom_metrics": custom_metrics}
    
    with open(metrics_output_path, 'w', encoding='utf-8') as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=4)
        
    print(f"Все метрики сохранены в: {metrics_output_path}\n")
    return final_metrics

def run_local_evaluation(task_name: str, models_to_run: dict, is_debug: bool, debug_limit: int):
    print("\n" + "#"*80)
    print(f"# ЗАПУСК ОЦЕНКИ ЗАДАЧИ: {task_name.upper()}")
    print("#"*80)

    INCLUDE_PATH = "custom_modules"
    PREDICTIONS_DIR = f"predictions_{task_name}" + ("_debug" if is_debug else "")
    METRICS_DIR = f"metrics_{task_name}" + ("_debug" if is_debug else "")
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    ALL_CATEGORIES = []
    if "classification" in task_name:
        temp_dataset = load_dataset("lyubachuba/AmazonProducts1k_category_detection", split="train")
        ALL_CATEGORIES = sorted(list(temp_dataset.unique("main_category")))

    all_models_summary = {}

    for model_id, model_type in models_to_run.items():
        model_name_safe = model_id.replace("/", "_")
        print("\n" + "="*80)
        print(f"ОЦЕНКА МОДЕЛИ: {model_id}")
        print("="*80)
        
        lmms_output_path = os.path.join(PREDICTIONS_DIR, f"preds_{model_name_safe}.json")
        metrics_output_path = os.path.join(METRICS_DIR, f"metrics_{model_name_safe}.json")
        
        model_args_string = f"pretrained={model_id},trust_remote_code=True"

        command = [
            "lmms_eval", 
            "--model", model_type,
            "--model_args", model_args_string,
            "--tasks", task_name,
            "--include_path", INCLUDE_PATH,
            "--device", "cpu",
            "--batch_size", "1", 
            "--log_samples",
            "--output_path", lmms_output_path
        ]
        
        if is_debug:
            command.extend(["--limit", str(debug_limit)])

        print(f"Запускаю команду lmms-eval:\n{' '.join(command)}")
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)

            print("--- lmms-eval STDOUT ---")
            print(result.stdout)
            print("--- lmms-eval STDERR ---")
            print(result.stderr)
            print("--- END lmms-eval LOG ---")

            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)

            final_metrics = calculate_and_save_metrics(lmms_output_path, metrics_output_path, task_name, ALL_CATEGORIES)
            
            if final_metrics and "classification" in task_name:
                all_models_summary[model_id] = {
                    "acc@1": final_metrics["lmms_eval_results"].get("acc@1", 0.0),
                    "acc@3": final_metrics["lmms_eval_results"].get("acc@3", 0.0),
                    "MRR": final_metrics["lmms_eval_results"].get("mrr", 0.0),
                    "F1 Macro": final_metrics["custom_metrics"].get("f1_macro", 0.0)
                }

        except subprocess.CalledProcessError as e:
            print(f"!!! ОШИБКА при выполнении lmms-eval для {model_id} !!!")
            continue

    if all_models_summary:
        print("\n" + "="*80)
        print(f"СВОДНАЯ ТАБЛИЦА ДЛЯ ЗАДАЧИ: {task_name.upper()}")
        print("="*80)
        summary_df = pd.DataFrame.from_dict(all_models_summary, orient='index')
        summary_df['acc@1'] = summary_df['acc@1'].apply(lambda x: f"{x:.2%}")
        summary_df['acc@3'] = summary_df['acc@3'].apply(lambda x: f"{x:.2%}")
        summary_df['MRR'] = summary_df['MRR'].apply(lambda x: f"{x:.3f}")
        summary_df['F1 Macro'] = summary_df['F1 Macro'].apply(lambda x: f"{x:.3f}")
        print(summary_df)

if __name__ == "__main__":
    
    IS_DEBUG = True
    DEBUG_LIMIT = 3
    
    LOCAL_MODELS_TO_RUN = {
        "Qwen/Qwen-VL-Chat": "qwen_vl",
    }
    
    run_local_evaluation(
        task_name="amazon_top3_classification",
        models_to_run=LOCAL_MODELS_TO_RUN,
        is_debug=IS_DEBUG,
        debug_limit=DEBUG_LIMIT
    )

    print("\n\nВсе оценки завершены.")



