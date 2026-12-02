# 🎓 Розбір заявок на курси за допомогою QLoRA

Донавчання мовної моделі **Qwen2.5-3B-Instruct** методом **QLoRA**, щоб вона перетворювала вільний текст заявки від майбутнього студента на структурований **JSON**.

Модель вчиться розуміти українську розмовну мову, сленг, помилки в написанні та неповні дані, а на виході видає чітку картку заявки.

---

## ✨ Що це робить

**Вхід** (довільний текст):

```text
Привіт! Мене звати Оксана. Цікавить пітон. З нуля. У суботу та неділю. Тел. +380631112233.
```

**Вихід** (JSON):

```json
{
  "contact": "+380631112233",
  "course": "Python",
  "level": "beginner",
  "preferred_schedule": "weekends",
  "student_name": "Оксана"
}
```

Модель сама розуміє, що «пітон» це курс **Python**, а «з нуля» означає рівень **beginner**, хоча таких слів у тексті немає.

---

## 🧩 Які поля витягуються

| Поле | Опис | Можливі значення |
|---|---|---|
| `student_name` | Ім'я студента | текст або `null` |
| `course` | Курс | `Python`, `Web Development`, `UI/UX Design`, `Data Science`, `English for IT` |
| `level` | Рівень підготовки | `beginner`, `intermediate`, `advanced` або `null` |
| `preferred_schedule` | Зручний час занять | `weekends`, `weekdays_day`, `weekdays_evening`, `flexible` або `null` |
| `contact` | Контакт для зв'язку | телефон, Telegram, e-mail або `null` |

Якщо інформації в заявці немає (наприклад, студент не залишив контактів), у полі стоїть `null`, а не вигадане значення.

### Приклади нормалізації

| Що написав студент | Що в JSON |
|---|---|
| «пітон», «пайтон», «курс по Python» | `Python` |
| «дизайн інтерфейсів», «дизайн» | `UI/UX Design` |
| «аналітику даних», «DS», «дата саєнс» | `Data Science` |
| «айті-англійську», «англійську для IT» | `English for IT` |
| «з нуля», «зовсім новачок», «досвіду немає» | `beginner` |
| «є базові знання», «трохи вже пробував» | `intermediate` |
| «просунутий», «впевнений», «вже маю досвід» | `advanced` |
| «ще не визначився з рівнем» | `null` |
| «вечорами після роботи», «ввечері у будні» | `weekdays_evening` |
| «в обідній час у будні», «вдень у будні» | `weekdays_day` |
| «у суботу та неділю», «на вихідних» | `weekends` |
| «підійде будь-який час», «можу підлаштуватись» | `flexible` |
| «контакти поки не залишаю» | `null` |

---

## ⚙️ Як це працює

```
  Текст заявки
       │
       ▼
┌──────────────────────┐
│  Qwen2.5-3B-Instruct │   базова модель, ваги в 4-бітному форматі (NF4)
│  + LoRA-адаптер      │   навчається лише невелика частина параметрів
└──────────────────────┘
       │
       ▼
   JSON із полями
```

**QLoRA** поєднує два підходи:

- **Квантування (4-bit NF4)**: ваги базової моделі стискаються приблизно в 4 рази, тому 3-мільярдна модель поміщається в безкоштовну відеокарту.
- **LoRA**: замість навчання всіх ваг додаються невеликі адаптери до шарів уваги (`q_proj`, `v_proj`). Навчаються лише вони.

Так донавчання працює на одній відеокарті **NVIDIA T4 (15 ГБ)** у Google Colab.

---

## 🗂 Дані

Файл `data_school.json` містить **240 прикладів** у форматі JSON Lines (один приклад на рядок):

```json
{"input": "Хай, Цікавить пітон. З нуля. Графік поки невідомий. Тел. +380671234567.",
 "output": {"student_name": null, "course": "Python", "level": "beginner",
            "preferred_schedule": null, "contact": "+380671234567"}}
```

Особливості набору:

- різні стилі: з великої літери, з малої, з привітанням і без;
- різні способи назвати один і той самий курс;
- пропущені дані (немає імені, рівня, графіка чи контакту);
- шум у тексті: «Чи є пробний урок?», «Підкажіть ціну та старт», «Коли найближчий набір?», який не повинен потрапляти в поля.

Під час навчання кожен приклад перетворюється на один текст:

```text
Заявка: <текст заявки>
JSON: <правильна відповідь><кінець тексту>
```

---

## 🔧 Параметри навчання

| Параметр | Значення |
|---|---|
| Базова модель | `Qwen/Qwen2.5-3B-Instruct` |
| Квантування | 4-bit, NF4, double quant, compute dtype `float16` |
| LoRA `r` | 8 |
| LoRA `alpha` | 32 |
| LoRA dropout | 0.05 |
| Цільові модулі | `q_proj`, `v_proj` |
| Розмір батча | 1 |
| Накопичення градієнтів | 4 (ефективний батч 4) |
| Кількість епох | 2 |
| Learning rate | 2e-4 |
| Точність | `fp16` |
| Макс. довжина послідовності | 256 токенів |
| Відеокарта | NVIDIA T4 (Google Colab) |
| Час навчання | близько 4 хвилин |

Під час навчання значення loss поступово зменшується (наприклад, з 1.55 на 25-му кроці до 1.16 на 35-му).

---

## 🚀 Запуск

### 1. Встановлення

```bash
pip install -U "bitsandbytes>=0.46.1" accelerate peft transformers datasets pandas
```

### 2. Навчання

Відкрийте ноутбук у **Google Colab**, увімкніть GPU (`Runtime → Change runtime type → T4 GPU`), завантажте `data_school.json` і запустіть клітинки по порядку.

Ключові частини коду:

```python
import json, torch, pandas as pd, transformers
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

model_id = "Qwen/Qwen2.5-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto"
)

model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
))

# Дані
df = pd.read_json("data_school.json", lines=True)
data = Dataset.from_pandas(df)

def build_text(ex):
    answer = json.dumps(ex["output"], ensure_ascii=False)
    text = f"Заявка: {ex['input']}\nJSON: {answer}{tokenizer.eos_token}"
    return tokenizer(text, truncation=True, max_length=256)

data = data.map(build_text, remove_columns=data.column_names)

# Навчання
model.config.use_cache = False
trainer = transformers.Trainer(
    model=model,
    train_dataset=data,
    args=transformers.TrainingArguments(
        output_dir="outputs",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=2,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=5,
        report_to="none",
    ),
    data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()

model.save_pretrained("outputs")
tokenizer.save_pretrained("outputs")
```

### 3. Використання моделі

```python
text = "Привіт! Мене звати Оксана. Цікавить пітон. З нуля. У суботу та неділю. Тел. +380631112233."

model.config.use_cache = True
model.eval()

inputs = tokenizer(f"Заявка: {text}\nJSON:", return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=120, do_sample=False)

result = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(result)
```

Відповідь можна одразу розібрати як словник:

```python
import json
card = json.loads(result)
print(card["course"], card["level"])
```

### 4. Завантаження збереженого адаптера

```python
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, "outputs")
tokenizer = AutoTokenizer.from_pretrained("outputs")
model.eval()
```

---

## 📊 Результат

Перевірка на заявці, якої немає в навчальних даних:

| Що в заявці | Відповідь моделі | Вірно |
|---|---|---|
| Оксана | `"student_name": "Оксана"` | ✅ |
| пітон | `"course": "Python"` | ✅ |
| З нуля | `"level": "beginner"` | ✅ |
| У суботу та неділю | `"preferred_schedule": "weekends"` | ✅ |
| +380631112233 | `"contact": "+380631112233"` | ✅ |

Усі п'ять полів визначені правильно, відповідь є валідним JSON і завершується одразу після закриття дужки.

---

## 💡 Де це можна застосувати

- Автоматична обробка заявок із Telegram, пошти та форм на сайті.
- Заповнення CRM або таблиці без ручного перепису повідомлень.
- Маршрутизація заявок: менеджер одразу бачить курс, рівень і зручний час.
- Основа для чат-бота школи, який збирає дані студента в діалозі.

---

## ⚠️ Обмеження та плани розвитку

- Навчальний набір невеликий (240 прикладів), тому на дуже незвичних формулюваннях модель може помилятися.
- Курсів лише п'ять; нові курси потребують нових прикладів у даних.
- Перевірка якості поки виконана вручну на окремих заявках. Наступний крок: окрема тестова вибірка та підрахунок точності по кожному полю.
- Можливі покращення: більше даних, більше епох, перевірка валідності JSON після генерації, додаткові поля (бюджет, формат занять).

---

## 🛠 Стек

`Python` · `PyTorch` · `Hugging Face Transformers` · `PEFT (LoRA)` · `bitsandbytes` · `Datasets` · `Pandas` · `Google Colab`

---

## 📁 Структура проєкту

```
.
├── data_school.json        # навчальні дані (240 прикладів, JSON Lines)
├── QLoRA_Fine_Tuning.ipynb # ноутбук з навчанням і перевіркою
├── outputs/                # збережений LoRA-адаптер і токенізатор
└── README.md
```
