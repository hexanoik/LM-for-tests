from flask import Flask, render_template, request, redirect, url_for
import re
import random
import pickle
import os
import importlib
from pathlib import Path

# Определяем базовую директорию проекта
BASE_DIR = Path(__file__).resolve().parent

# === TOKENIZER ===
class SimpleTokenizer:
    def __init__(self, lowercase=True, unk_token="<UNK>"):
        self.token_to_id = {}
        self.id_to_token = {}
        self.lowercase = lowercase
        self.unk_token = unk_token
        self.next_id = 0

        # Добавляем UNK-токен сразу
        self.add_token(self.unk_token)

    def add_token(self, token):
        """Добавляет токен, если его ещё нет."""
        if token not in self.token_to_id:
            self.token_to_id[token] = self.next_id
            self.id_to_token[self.next_id] = token
            self.next_id += 1

    def preprocess(self, text):
        text = text.strip()
        if self.lowercase:
            text = text.lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def tokenize(self, text):
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        return tokens

    def encode(self, text, add_new=True):
        text = self.preprocess(text)
        tokens = self.tokenize(text)
        ids = []
        for token in tokens:
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            elif add_new:
                self.add_token(token)
                ids.append(self.token_to_id[token])
            else:
                # Если нельзя добавлять — используем UNK
                ids.append(self.token_to_id[self.unk_token])
        return ids

    def decode(self, ids):
        """Обратное преобразование ID → текст"""
        words = []
        for i in ids:
            token = self.id_to_token.get(i, self.unk_token)
            if words and token in [".", ",", "!", "?", ":", ";"]:
                words[-1] += token
            else:
                words.append(token)
        return " ".join(words)


# === MODEL ===
class SimpleModel:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.transition_counts = {}

    def load_weights(self, filepath):
        if not os.path.exists(filepath):
            print("⚠️ Файл весов не найден. Будет создана новая модель.")
            return

        try:
            with open(filepath, "rb") as f:
                data = pickle.load(f)

            # Загрузка токенов
            self.tokenizer.token_to_id = data.get("token_to_id", {})
            self.tokenizer.id_to_token = data.get("id_to_token", {})
            self.tokenizer.next_id = len(self.tokenizer.token_to_id)

            # Загрузка счётчиков переходов
            if "ngram_counts" in data and isinstance(data["ngram_counts"], list):
                # Берём только биграммы
                self.transition_counts = data["ngram_counts"][0]
            elif "transition_counts" in data:
                self.transition_counts = data["transition_counts"]
            else:
                self.transition_counts = {}

            print("✅ Веса успешно загружены!")

        except Exception as e:
            print(f"⚠️ Ошибка загрузки весов: {e}")
            self.transition_counts = {}

    def predict_next(self, prev_id):
        """Предсказание следующего токена по одному предыдущему"""
        if prev_id not in self.transition_counts:
            return random.choice(list(self.tokenizer.id_to_token.keys()))
        next_ids = self.transition_counts[prev_id]
        return max(next_ids, key=next_ids.get)

    def generate(self, prompt, max_length=20):
        ids = self.tokenizer.encode(prompt, add_new=False)
        if not ids:
            return prompt  # если пустой ввод

        result_ids = ids[:]
        for _ in range(max_length):
            prev_id = result_ids[-1]
            next_id = self.predict_next(prev_id)
            result_ids.append(next_id)
        return self.tokenizer.decode(result_ids)


# === FLASK APP ===
app = Flask(__name__)

tokenizer = SimpleTokenizer()
model = SimpleModel(tokenizer)
model_weights_path = BASE_DIR / "src" / "model" / "model_weights.pkl"
model.load_weights(str(model_weights_path))


@app.route("/")
def index():
    return render_template("index.html", result=None)


@app.route("/generate", methods=["POST"])
def generate_route():
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return render_template("index.html", result="Введите текст для генерации.")

    continuation = model.generate(prompt, max_length=20)
    return render_template("index.html", result=continuation, prompt=prompt)


@app.route("/add_data")
def add_data_page():
    return render_template("add_data.html")


@app.route("/save_data", methods=["POST"])
def save_data():
    text = request.form.get("new_text", "").strip()
    if not text:
        return redirect(url_for("add_data_page"))

    import src.Data_base as Data_base
    Data_base.train_texts.append(text)

    db_path = BASE_DIR / "src" / "Data_base.py"
    with open(db_path, "w", encoding="utf-8") as f:
        f.write("# База данных текстов для обучения\ntrain_texts = [\n")
        for t in Data_base.train_texts:
            f.write(f"    {repr(t)},\n")
        f.write("]\n")

    return render_template("add_data.html", message="✅ Текст успешно добавлен!")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
