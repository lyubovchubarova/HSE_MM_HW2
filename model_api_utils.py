from io import BytesIO
import base64
import os
import requests
from PIL import Image
import json
from gigachat import GigaChat
from dotenv import load_dotenv

load_dotenv()

def image_to_base64_jpeg(image: Image.Image) -> str:
    buffered = BytesIO()
    image.convert("RGB").save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def get_gpt4o_prediction(prompt_text: str, image: Image.Image, model_name = "gpt-4o") -> str:
    SOY_TOKEN = os.environ.get("SOY_TOKEN")
    if not SOY_TOKEN: raise ValueError("Не найдена переменная окружения SOY_TOKEN")

    api_url = "https://api.eliza.yandex.net/openai/v1/chat/completions"
    base64_image = image_to_base64_jpeg(image)

    payload = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
            ]
        }],
        "max_tokens": 100, "temperature": 0.0,
    }
    headers = {"authorization": f"OAuth {SOY_TOKEN}", "content-type": "application/json"}

    try:
        response = requests.post(url=api_url, json=payload, headers=headers, timeout=60, verify=False)
        response.raise_for_status()
        response_json = response.json()
        return response_json['response']['choices'][0]['message']['content']
    except Exception as e:
        print(f"Ошибка API запроса для GPT-4o: {e}")
        return ""

def get_claude_prediction(prompt_text: str, image_url: str, model_name = "claude-3-opus-20240229"):

    SOY_TOKEN = os.environ.get("SOY_TOKEN")
    if not SOY_TOKEN: raise ValueError("Не найдена переменная окружения SOY_TOKEN")

    proxy_url = "http://api.eliza.yandex.net/anthropic/v1/messages"
    image_media_type = "image/jpeg"
    image_data = base64.b64encode(requests.get(image_url).content).decode("utf-8")

    data = {
        "model": model_name,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image_media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt_text,
                    },
                ],
            }
        ],
    }
    headers = {"authorization": f"OAuth {SOY_TOKEN}"}

    try:
        r = requests.post(
            url=proxy_url,
            data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            timeout=310,
        )
        print (r)
        model_response = r.json()["response"]
        return model_response['content'][0]['text']
    except Exception as e:
        print(f"Ошибка API запроса для Claude: {e}")
        return ""

def get_gigachat_prediction(prompt_text: str, image_url: str = None, model_id = "GigaChat-2-Pro") -> str:
    """
    Получает предсказание от GigaChat. Поддерживает режим с изображением и без него.
    
    Args:
        prompt_text: текст промпта
        image_url: URL изображения (опционально, если None - текстовый режим)
        model_id: ID модели GigaChat
    """
    credentials = os.environ.get("GIGACHAT_CREDENTIALS")
    if not credentials: raise ValueError("Не найдена переменная окружения GIGACHAT_CREDENTIALS")

    giga = GigaChat(credentials=credentials, 
                    verify_ssl_certs=False, 
                    timeout=120,
                    model=model_id
                )
    
    file_id = None
    
    # Если передан URL изображения, загружаем его
    if image_url is not None:
        try:
            response = requests.get(image_url)
            response.raise_for_status()

            image_bytes = response.content

            with open("image.jpg", "wb") as f:
                f.write(image_bytes)

            uploaded_file = giga.upload_file(open("image.jpg", "rb"))
            file_id = uploaded_file.id_
        except Exception as e:
            raise ValueError(f"Ошибка при загрузке изображения в GigaChat: {e}")

    try:
        # Формируем сообщение
        message = {
            "role": "user",
            "content": prompt_text,
        }
        
        if file_id:
            message["attachments"] = [file_id]
        
        response = giga.chat(
            {
                "messages": [message],
                "temperature": 0.0
            }
        )
        
        if file_id:
            delete_response = giga.delete_file(file_id)
        
        return response.choices[0].message.content
    except Exception as e:
        if file_id:
            try:
                giga.delete_file(file_id)
            except:
                pass
        raise ValueError(f"Ошибка при получении предсказания от GigaChat: {e}")
