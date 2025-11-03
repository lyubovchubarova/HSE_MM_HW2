import re
import numpy as np
import json
from sklearn.metrics import f1_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import requests
from io import BytesIO

### Classification metrics

def classifiaction_parse_answer(tag_num, raw_text: str) -> str:
    """Извлекает категорию из сырого ответа модели."""
    match = re.search(fr"<answer{tag_num}>(.*?)</answer{tag_num}>", raw_text, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""

def classification_clean_prediction(raw_text: str, valid_categories: list) -> list:

    preds_clean = ["unknown", "unknown", "unknown"]
    parsed_answers = [classifiaction_parse_answer(1, raw_text), 
                      classifiaction_parse_answer(2, raw_text), 
                      classifiaction_parse_answer(3, raw_text)]
    
    found_cats = set()

    for i, answer in enumerate(parsed_answers):
        if not answer: 
            continue
        for cat in valid_categories:
            if cat.lower() in answer.lower() and cat not in found_cats:
                preds_clean[i] = cat
                found_cats.add(cat)
                break
    return preds_clean


def classification_calculate_bootstrap_ci(data, metric_func, n_bootstraps=1000, alpha=0.95):

    y_true_all, y_pred_all = zip(*data)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = np.random.choice(len(data), len(data), replace=True)
        y_true_sample = [y_true_all[i] for i in indices]
        y_pred_sample = [y_pred_all[i] for i in indices]
        score = metric_func(y_true_sample, y_pred_sample)
        bootstrapped_scores.append(score)

    p_lower = ((1.0 - alpha) / 2.0) * 100
    p_upper = (alpha + (1.0 - alpha) / 2.0) * 100

    lower_bound = float(np.percentile(bootstrapped_scores, p_lower))
    upper_bound = float(np.percentile(bootstrapped_scores, p_upper))
    
    return lower_bound, upper_bound

def classification_calculate_and_save_metrics(predictions: list, metrics_output_path: str):

    print(f"Расчет метрик и сохранение в: {metrics_output_path}")

    if not predictions:
        print("Список предсказаний пуст. Пропуск расчета метрик.")
        return None

    y_true = [p['true_label'] for p in predictions]
    y_pred_top1 = [p['predicted_labels'][0] for p in predictions] 
    
    # accuracy at 1
    acc1 = sum(1 for p in predictions if p['true_label'] == p['predicted_labels'][0]) / len(predictions)

    # accuracy at 3
    acc3 = sum(1 for p in predictions if p['true_label'] in p['predicted_labels']) / len(predictions)
    
    # mean reciprocal rank score
    mrr_score = 0
    for p in predictions:
        if p['true_label'] in p['predicted_labels']:
            try:
                rank = p['predicted_labels'].index(p['true_label']) + 1
                mrr_score += 1.0 / rank
            except ValueError: pass
    mrr = mrr_score / len(predictions)

    f1_macro = f1_score(y_true, y_pred_top1, average='macro', zero_division=0)
    
    bootstrap_data = list(zip(y_true, y_pred_top1))
    f1_macro_ci = classification_calculate_bootstrap_ci(bootstrap_data, lambda yt, yp: f1_score(yt, yp, average='macro', zero_division=0))
    acc1_ci = classification_calculate_bootstrap_ci(bootstrap_data, lambda yt, yp: sum(1 for t, p in zip(yt, yp) if t == p) / len(yt))

    final_metrics = {
        "overall_metrics": { 
                                "acc@1": acc1, 
                                "acc@1_95_ci": list(acc1_ci), 
                                "acc@3": acc3, 
                                "mrr": mrr, 
                                "f1_macro": f1_macro,
                                "f1_macro_95_ci": list(f1_macro_ci) 
                            },
        "predictions": predictions
    }
    with open(metrics_output_path, 'w', encoding='utf-8') as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=4)
    return final_metrics


### Generation metrics

_clip_model = None
_clip_processor = None

def get_clip_model():
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor

def calculate_bleu(reference: str, candidate: str) -> float:

    reference_tokens = reference.lower().split()
    candidate_tokens = candidate.lower().split()
    
    smoothing = SmoothingFunction().method1
    
    try:
        score = sentence_bleu([reference_tokens], candidate_tokens, 
                             smoothing_function=smoothing)
    except:
        score = 0.0
    
    return score

def calculate_rouge(reference: str, candidate: str) -> dict:
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }

def calculate_clip_text_similarity(text1: str, text2: str) -> float:
    model, processor = get_clip_model()
    
    inputs1 = processor(text=[text1], return_tensors="pt", padding=True, truncation=True)
    inputs2 = processor(text=[text2], return_tensors="pt", padding=True, truncation=True)
    
    with torch.no_grad():
        text_features1 = model.get_text_features(**inputs1)
        text_features2 = model.get_text_features(**inputs2)
        
        # Нормализуем
        text_features1 = text_features1 / text_features1.norm(dim=-1, keepdim=True)
        text_features2 = text_features2 / text_features2.norm(dim=-1, keepdim=True)
        
        # Косинусная схожесть
        similarity = (text_features1 @ text_features2.T).item()
    
    return similarity

def llm_as_judge_evaluate(reference: str, candidate: str, task_description: str, 
                          judge_api_function) -> dict:
    """
    Использует LLM (GigaChat) как судью для оценки качества генерации.
    
    Args:
        reference: эталонный текст
        candidate: сгенерированный текст
        task_description: описание задачи для контекста
        judge_api_function: функция API для вызова судьи (например, get_gigachat_prediction)
    
    Returns:
        dict с оценкой (score) от 1 до 5 и обоснованием (reasoning)
    """
    
    prompt = f"""Ты эксперт по оценке качества текстов. Твоя задача - оценить качество сгенерированного текста по сравнению с эталоном.

Задача: {task_description}

Эталонный текст: {reference}

Сгенерированный текст: {candidate}

Оцени сгенерированный текст по шкале от 1 до 5, где:
1 - совершенно не похож, полностью неверный
2 - плохо, много несоответствий
3 - удовлетворительно, есть схожие идеи
4 - хорошо, близок к эталону
5 - отлично, практически эквивалентен эталону

Твой ответ ОБЯЗАТЕЛЬНО должен быть в формате:
<score>NUMBER</score>
<reasoning>ТВОЕ ОБОСНОВАНИЕ</reasoning>

где NUMBER - число от 1 до 5."""

    try:
        # Для LLM-as-a-Judge не нужно изображение
        raw_response = judge_api_function(prompt, image_url=None)
        
        # Парсим оценку
        score_match = re.search(r"<score>(.*?)</score>", raw_response, re.IGNORECASE | re.DOTALL)
        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", raw_response, re.IGNORECASE | re.DOTALL)
            
        score_text = score_match.group(1).strip()
        # Извлекаем число из текста
        score_num = re.search(r'\d+', score_text)
        score = int(score_num.group()) if score_num else 3
        score = max(1, min(5, score))  # Ограничиваем 1-5
        
        
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided"
        
        return {
            'score': score,
            'reasoning': reasoning,
            'raw_response': raw_response
        }
    except Exception as e:
        print(f"Ошибка при использовании LLM-as-a-Judge: {e}")
        return {
            'score': 3,
            'reasoning': f"Error: {str(e)}",
            'raw_response': ""
        }

def generation_calculate_and_save_metrics(predictions: list, metrics_output_path: str, 
                                         task_name: str, judge_api_function=None) -> dict:

    print(f"Расчет метрик генерации и сохранение в: {metrics_output_path}")
    
    if not predictions:
        print("Список предсказаний пуст. Пропуск расчета метрик.")
        return None
    
    bleu_scores = []
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    clip_sim_scores = []
    llm_judge_scores = []
    
    for pred in predictions:
        reference = pred['reference']
        generated = pred['generated']
        
        bleu = calculate_bleu(reference, generated)
        bleu_scores.append(bleu)
        pred['bleu'] = bleu
        
        rouge = calculate_rouge(reference, generated)
        rouge1_scores.append(rouge['rouge1'])
        rouge2_scores.append(rouge['rouge2'])
        rougeL_scores.append(rouge['rougeL'])
        pred['rouge'] = rouge
        
        clip_sim = calculate_clip_text_similarity(reference, generated)
        clip_sim_scores.append(clip_sim)
        pred['clip_text_sim'] = clip_sim
        
        if judge_api_function:
            llm_eval = llm_as_judge_evaluate(reference, generated, task_name, judge_api_function)
            llm_judge_scores.append(llm_eval['score'])
            pred['llm_judge'] = llm_eval
    
    overall_metrics = {
        'bleu_mean': float(np.mean(bleu_scores)),
        'bleu_std': float(np.std(bleu_scores)),
        'rouge1_mean': float(np.mean(rouge1_scores)),
        'rouge1_std': float(np.std(rouge1_scores)),
        'rouge2_mean': float(np.mean(rouge2_scores)),
        'rouge2_std': float(np.std(rouge2_scores)),
        'rougeL_mean': float(np.mean(rougeL_scores)),
        'rougeL_std': float(np.std(rougeL_scores)),
        'clip_text_sim_mean': float(np.mean(clip_sim_scores)),
        'clip_text_sim_std': float(np.std(clip_sim_scores)),
    }
    
    if llm_judge_scores:
        overall_metrics['llm_judge_mean'] = float(np.mean(llm_judge_scores))
        overall_metrics['llm_judge_std'] = float(np.std(llm_judge_scores))
    
    final_metrics = {
        'overall_metrics': overall_metrics,
        'predictions': predictions
    }
    
    with open(metrics_output_path, 'w', encoding='utf-8') as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=4)
    
    print(f"Метрики сохранены в {metrics_output_path}")
    return final_metrics