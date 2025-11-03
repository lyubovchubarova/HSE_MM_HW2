# custom_tasks/amazon_utils.py

import re
import requests
from io import BytesIO
from PIL import Image
from datasets import load_dataset
from typing import Dict, List

try:
    _DATASET = load_dataset("lyubachuba/AmazonProducts1k_category_detection", split="train")
    ALL_CATEGORIES = sorted(list(_DATASET.unique("main_category")))
except Exception as e:
    print(f"Could not preload dataset for categories: {e}")
    ALL_CATEGORIES = []

def _clean_prediction(raw_text: str, valid_categories: list) -> str:
    """Извлекает наиболее вероятную валидную категорию из сырого текста."""
    raw_text = raw_text.strip().lower()
    for cat in valid_categories:
        if cat.lower() in raw_text:
            return cat
    return "unknown"

def amazon_doc_to_visual(doc: Dict) -> List[Image.Image]:
    """Загружает изображение по URL и возвращает его в виде списка."""
    try:
        img_url = doc["image"]
        image = Image.open(requests.get(img_url, stream=True).raw).convert("RGB")
        return [image]
    except Exception as e:
        print(f"Warning: Could not load image. Skipping. Error: {e}")
        return []

def amazon_doc_to_text(doc: Dict, lmms_eval_specific_kwargs: Dict = {}) -> str:
    title = doc['title']
    
    text_part = (
        f"You are an expert e-commerce product classifier.\n"
        f"Based on the image and title '{title}', identify the three most likely product categories.\n\n"
        f"List of available categories:\n"
        f"{', '.join(ALL_CATEGORIES)}\n\n"
        "Your response MUST be in the following format and contain nothing else:\n"
        "<answer1>Category One</answer1>\n"
        "<answer2>Category Two</answer2>\n"
        "<answer3>Category Three</answer3>"
    )
    
    # Собираем финальный промпт в формате Qwen
    # Токен <img> будет заменен фреймворком на реальное изображение.
    final_prompt = f"Picture 1: <img>{text_part}</img>"
    
    return final_prompt

def amazon_process_results(doc: Dict, results: List[str]) -> Dict:
    raw_prediction = results[0]
    true_label = doc["main_category"]

    def parse_answer(tag_num):
        match = re.search(fr"<answer{tag_num}>(.*?)</answer{tag_num}>", raw_prediction, re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else ""

    preds_raw = [parse_answer(1), parse_answer(2), parse_answer(3)]
    preds_clean = [_clean_prediction(p, ALL_CATEGORIES) for p in preds_raw]
    
    acc1 = float(preds_clean[0] == true_label)
    acc3 = float(true_label in preds_clean[:3])
    
    reciprocal_rank = 0.0
    if true_label in preds_clean:
        try:
            reciprocal_rank = 1.0 / (preds_clean.index(true_label) + 1)
        except ValueError:
            pass

    return {
        "acc@1": acc1,
        "acc@3": acc3,
        "mrr": reciprocal_rank,
        "primary_prediction": preds_clean[0],
        "true_label": true_label,
    }
