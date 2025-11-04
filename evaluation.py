from metrics_utlis import (classification_calculate_and_save_metrics, classification_clean_prediction,
                            generation_calculate_and_save_metrics)
from model_api_utils import get_gpt4o_prediction, get_claude_prediction, get_gigachat_prediction
from PIL import Image
import os
import requests
import time
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import argparse

MODELS_TO_RUN = {
    "gpt-4o": {"api_function": get_gpt4o_prediction, "images_mode": "image"},
    "claude-3-opus": {"api_function": get_claude_prediction, "images_mode": "image_url"},
    "GigaChat": {"api_function": get_gigachat_prediction, "images_mode": "image_url"}, 
}

def parse_args():
    parser = argparse.ArgumentParser()
 
    parser.add_argument("--task-name", type=str, default="classification", 
                       help="Название задачи: classification, title_generation, description_generation") 
    parser.add_argument("--debug", action="store_true", help="Режим отладки")
    parser.add_argument("--debug-limit", type=int, default=5, help="Количество примеров для отладки")
    parser.add_argument("--models", type=str, default="gpt-4o,claude-3-opus,GigaChat", help="Модели для оценки")
    parser.add_argument("--use-llm-judge", action="store_true", help="Использовать LLM-as-a-Judge для генеративных задач")

    return parser.parse_args()

def evaluate_classification_one_model(benchmark_df: pd.DataFrame, model_name: str, api_function: callable, all_categories: list, images_mode: str):
        print("\n" + "#"*80 + f"\n# ОЦЕНКА МОДЕЛИ: {model_name} на задаче классификации\n" + "#"*80)
        
        predictions_log = []
        metrics_output_path = os.path.join(METRICS_DIR, f"metrics_{model_name.replace('/', '-')}_classification.json")

        for index, row in tqdm(benchmark_df.iterrows(), total=len(benchmark_df), desc=f"Модель {model_name} на задаче классификации"):
            try:
                if images_mode == "image":
                    image = Image.open(requests.get(row['image'], stream=True, timeout=10).raw).convert("RGB")
                elif images_mode == "image_url":
                    image = row['image']
                
                prompt = (
                    f"You are an expert e-commerce product classifier.\n"
                    f"Based on the image and title '{row['title']}', identify the three most likely product categories.\n\n"
                    f"List of available categories:\n{', '.join(all_categories)}\n\n"
                    "Your response MUST be in the following format and contain nothing else:\n"
                    "<answer1>Category One</answer1>\n<answer2>Category Two</answer2>\n<answer3>Category Three</answer3>"
                )
                
                start_time = time.time()
                raw_response = api_function(prompt, image)
                inference_time = time.time() - start_time
                
                predicted_labels = classification_clean_prediction(raw_response, all_categories)
                
                predictions_log.append({
                    "item_hash": row.get('item_hash', index),
                    "true_label": row['main_category'],
                    "predicted_labels": predicted_labels,
                    "raw_response": raw_response,
                    "inference_time_sec": inference_time,
                })
                
                time.sleep(1)

            except Exception as e:
                print(f"Критическая ошибка на элементе {index}: {e}")
                raise e

        final_metrics = classification_calculate_and_save_metrics(predictions_log, metrics_output_path)
        if final_metrics:
            all_models_summary[model_name] = final_metrics["overall_metrics"]

        return final_metrics

def evaluate_title_generation_one_model(benchmark_df: pd.DataFrame, model_name: str, api_function: callable, 
                                       images_mode: str, use_llm_judge: bool = False):
    """
    Оценка модели на задаче генерации названия товара по изображению и описанию.
    """
    print("\n" + "#"*80 + f"\n# ОЦЕНКА МОДЕЛИ: {model_name} на задаче генерации названия\n" + "#"*80)
    
    predictions_log = []
    metrics_output_path = os.path.join(METRICS_DIR, f"metrics_{model_name.replace('/', '-')}_title_generation.json")
    
    for index, row in tqdm(benchmark_df.iterrows(), total=len(benchmark_df), desc=f"Модель {model_name} - генерация названия"):
        try:
            if images_mode == "image":
                image = Image.open(requests.get(row['image'], stream=True, timeout=10).raw).convert("RGB")
            elif images_mode == "image_url":
                image = row['image']
            
            prompt = (
                f"You are an expert product naming specialist.\n"
                f"Based on the product image and description below, generate a concise and descriptive product title.\n\n"
                f"Product Description: {row['description']}\n\n"
                "Generate ONLY the product title, without any additional text or explanations."
            )
            
            start_time = time.time()
            raw_response = api_function(prompt, image)
            inference_time = time.time() - start_time
            
            # Очищаем ответ от лишнего текста
            generated_title = raw_response.strip()
            
            predictions_log.append({
                "item_hash": row.get('item_hash', index),
                "reference": row['title'],
                "generated": generated_title,
                "raw_response": raw_response,
                "inference_time_sec": inference_time,
            })
            
            time.sleep(1)
            
        except Exception as e:
            print(f"Ошибка на элементе {index}: {e}")
            predictions_log.append({
                "item_hash": row.get('item_hash', index),
                "reference": row['title'],
                "generated": "",
                "raw_response": f"Error: {str(e)}",
                "inference_time_sec": 0,
            })
    
    # Вычисляем метрики
    judge_func = get_gigachat_prediction if use_llm_judge else None
    task_desc = "Генерация названия товара по изображению и описанию"
    final_metrics = generation_calculate_and_save_metrics(predictions_log, metrics_output_path, 
                                                         task_desc, judge_func)
    
    return final_metrics

def evaluate_description_generation_one_model(benchmark_df: pd.DataFrame, model_name: str, api_function: callable,
                                             images_mode: str, use_llm_judge: bool = False):
    """
    Оценка модели на задаче генерации описания товара по изображению и категории.
    """
    print("\n" + "#"*80 + f"\n# ОЦЕНКА МОДЕЛИ: {model_name} на задаче генерации описания\n" + "#"*80)
    
    predictions_log = []
    metrics_output_path = os.path.join(METRICS_DIR, f"metrics_{model_name.replace('/', '-')}_description_generation.json")
    
    for index, row in tqdm(benchmark_df.iterrows(), total=len(benchmark_df), desc=f"Модель {model_name} - генерация описания"):
        try:
            if images_mode == "image":
                image = Image.open(requests.get(row['image'], stream=True, timeout=10).raw).convert("RGB")
            elif images_mode == "image_url":
                image = row['image']
            
            prompt = (
                f"You are an expert product description writer.\n"
                f"Based on the product image and category, write a detailed product description.\n\n"
                f"Product Category: {row['main_category']}\n\n"
                "Generate a clear and informative product description. Focus on key features, materials, and uses."
            )
            
            start_time = time.time()
            raw_response = api_function(prompt, image)
            inference_time = time.time() - start_time
            
            # Очищаем ответ
            generated_description = raw_response.strip()
            
            predictions_log.append({
                "item_hash": row.get('item_hash', index),
                "reference": row['description'],
                "generated": generated_description,
                "raw_response": raw_response,
                "inference_time_sec": inference_time,
            })
            
            time.sleep(1)
            
        except Exception as e:
            print(f"Ошибка на элементе {index}: {e}")
            predictions_log.append({
                "item_hash": row.get('item_hash', index),
                "reference": row['description'],
                "generated": "",
                "raw_response": f"Error: {str(e)}",
                "inference_time_sec": 0,
            })
    
    # Вычисляем метрики
    judge_func = get_gigachat_prediction if use_llm_judge else None
    task_desc = "Генерация описания товара по изображению и категории"
    final_metrics = generation_calculate_and_save_metrics(predictions_log, metrics_output_path,
                                                         task_desc, judge_func)
    
    return final_metrics

if __name__ == "__main__":

    args = parse_args()

    IS_DEBUG = args.debug
    DEBUG_LIMIT = args.debug_limit
    MODELS_TO_RUN = {model: MODELS_TO_RUN[model] for model in args.models.split(",")}

    if args.task_name == "classification":
        DATASET_PATH = "lyubachuba/AmazonProducts1k_category_detection"
    elif args.task_name in ["title_generation", "description_generation"]:
        DATASET_PATH = "lyubachuba/AmazonProducts1k_generative_tasks"
    else:
        raise ValueError(f"Неизвестное название задачи: {args.task_name}. "
                        f"Доступные: classification, title_generation, description_generation")

    print("Загрузка бенчмарка...")
    benchmark_df = load_dataset(DATASET_PATH, split="train").to_pandas()


    ALL_CATEGORIES = sorted(list(benchmark_df['main_category'].unique()))
    
    if IS_DEBUG:
        benchmark_df = benchmark_df.head(DEBUG_LIMIT)
        print(f"*** РЕЖИМ ОТЛАДКИ: будет обработано {len(benchmark_df)} примеров. ***")

    METRICS_DIR = "metrics_api_debug" if IS_DEBUG else "metrics_api"
    os.makedirs(METRICS_DIR, exist_ok=True)

    all_models_summary = {}

    for model_name, model_info in MODELS_TO_RUN.items():

        if args.task_name == "classification":
            final_metrics = evaluate_classification_one_model(benchmark_df, model_name, model_info["api_function"], 
                                                             ALL_CATEGORIES, model_info["images_mode"])
            if final_metrics:
                all_models_summary[model_name] = final_metrics["overall_metrics"]
        elif args.task_name == "title_generation":
            final_metrics = evaluate_title_generation_one_model(benchmark_df, model_name, model_info["api_function"], 
                                                               model_info["images_mode"], args.use_llm_judge)
            if final_metrics:
                all_models_summary[model_name] = final_metrics["overall_metrics"]
        elif args.task_name == "description_generation":
            final_metrics = evaluate_description_generation_one_model(benchmark_df, model_name, model_info["api_function"],
                                                                     model_info["images_mode"], args.use_llm_judge)
            if final_metrics:
                all_models_summary[model_name] = final_metrics["overall_metrics"]
        else:
            raise ValueError(f"Неизвестное название задачи: {args.task_name}")

    # Вывод сравнения результатов
    if all_models_summary:
        print("\n\n" + "="*80 + "\n                     ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ\n" + "="*80)
        summary_df = pd.DataFrame.from_dict(all_models_summary, orient='index')
        
        if args.task_name == "classification":
            summary_df['acc@1'] = summary_df['acc@1'].apply(lambda x: f"{x:.2%}")
            summary_df['acc@1_ci'] = summary_df['acc@1_ci'].apply(lambda x: f"{x:.2%}")
            summary_df['acc@3'] = summary_df['acc@3'].apply(lambda x: f"{x:.2%}")
            summary_df['mrr'] = summary_df['mrr'].apply(lambda x: f"{x:.3f}")
            summary_df['f1_macro'] = summary_df['f1_macro'].apply(lambda x: f"{x:.3f}")
            summary_df['f1_macro_ci'] = summary_df['f1_macro_ci'].apply(lambda x: f"{x:.3f}")
            print(summary_df[['acc@1', 'acc@3', 'mrr', 'f1_macro']])
        
        elif args.task_name in ["title_generation", "description_generation"]:
            for col in ['bleu_mean', 'rouge1_mean', 'rouge2_mean', 'rougeL_mean', 'clip_text_sim_mean']:
                if col in summary_df.columns:
                    summary_df[f'{col}_formatted'] = summary_df[col].apply(lambda x: f"{x:.4f}")
            
            display_cols = ['bleu_mean', 'rouge1_mean', 'rouge2_mean', 'rougeL_mean', 'clip_text_sim_mean']
            if 'llm_judge_mean' in summary_df.columns:
                summary_df['llm_judge_mean_formatted'] = summary_df['llm_judge_mean'].apply(lambda x: f"{x:.2f}/5")
                display_cols.append('llm_judge_mean')
            
            available_cols = [col for col in display_cols if col in summary_df.columns]
            print(summary_df[available_cols])

    print("\n\nВсе оценки завершены.")