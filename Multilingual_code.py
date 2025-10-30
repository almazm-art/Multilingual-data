#The program run on colab
!pip install -q transformers datasets evaluate matplotlib seaborn scikit-learn joblib openpyxl


import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import (
    XLMRobertaTokenizer,
    XLMRobertaForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import evaluate
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import joblib


os.environ["WANDB_DISABLED"] = "true"

from google.colab import drive
drive.mount('/content/drive')

file_path = '/content/drive/MyDrive/TextProcess/Multilingual_Utterance_speech_dataset.xlsx'

df = pd.read_excel(file_path)
df.columns = ['English_Utterance', 'Affan_oromo_Utterance', 'Amharic_Utterance', 'Intent']

df['text'] = (
    df['English_Utterance'].astype(str) + " " +
    df['Affan_oromo_Utterance'].astype(str) + " " +
    df['Amharic_Utterance'].astype(str)
)
df['label'] = df['Intent']
df = df[['text', 'label']]

df['text'] = df['text'].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df['text'] != ""]

print("Cleaned Dataset Sample:")
print(df.sample(3))

label_encoder = LabelEncoder()
df["label_id"] = label_encoder.fit_transform(df["label"])
num_labels = len(label_encoder.classes_)
print("Labels:", label_encoder.classes_)

hf_ds = Dataset.from_pandas(df[["text", "label_id"]])
split1 = hf_ds.train_test_split(test_size=0.3, seed=42)
test_valid = split1["test"].train_test_split(test_size=0.5, seed=42)

train_dataset = split1["train"]
valid_dataset = test_valid["train"]
test_dataset = test_valid["test"]

print(f" Dataset Sizes → Train: {len(train_dataset)}, Valid: {len(valid_dataset)}, Test: {len(test_dataset)}")

model_name = "xlm-roberta-base"
tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=256)

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_valid = valid_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_test  = test_dataset.map(tokenize_function,  batched=True, remove_columns=["text"])

tokenized_train = tokenized_train.rename_column("label_id", "labels")
tokenized_valid = tokenized_valid.rename_column("label_id", "labels")
tokenized_test  = tokenized_test.rename_column("label_id", "labels")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

model = XLMRobertaForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"],
    }

# ----------------------------
# Training arguments
# ----------------------------
training_args = TrainingArguments(
    output_dir="/content/drive/MyDrive/TextProcess/results_xlmr",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
    logging_dir="/content/drive/MyDrive/TextProcess/logs_xlmr",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_valid,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


train_result = trainer.train()
trainer.save_state()


save_dir = "/content/drive/MyDrive/TextProcess/xlmr_intent_model"
os.makedirs(save_dir, exist_ok=True)
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
joblib.dump(label_encoder, os.path.join(save_dir, "label_encoder.pkl"))

print("\n Model training completed and saved to:", save_dir)


pred_out = trainer.predict(tokenized_test)
y_true = pred_out.label_ids
y_pred = np.argmax(pred_out.predictions, axis=-1)

y_true_labels = label_encoder.inverse_transform(y_true)
y_pred_labels = label_encoder.inverse_transform(y_pred)

print("\n Classification Report (Test set) ---\n")
print(classification_report(y_true_labels, y_pred_labels, digits=4))

cm = confusion_matrix(y_true_labels, y_pred_labels, labels=label_encoder.classes_)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (Test Set)")
plt.show()

def load_model_from_saved(saved_dir=save_dir):
    tok = XLMRobertaTokenizer.from_pretrained(saved_dir)
    le = joblib.load(os.path.join(saved_dir, "label_encoder.pkl"))
    m = XLMRobertaForSequenceClassification.from_pretrained(saved_dir)
    m.eval()
    return m, tok, le

def predict_text(text, model, tokenizer, label_encoder, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    inputs = tokenizer(str(text), return_tensors="pt", truncation=True, padding=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits
        pred = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    return label_encoder.inverse_transform([pred])[0]


loaded_model, loaded_tokenizer, loaded_encoder = load_model_from_saved(save_dir)

print("\n Interactive Intent Classification (type 'exit' to quit)\n")
while True:
    user_input = input("Enter your sentence (Amharic, Oromo, or English): ").strip()
    if user_input.lower() in ['exit', 'quit']:
        print("Exiting interactive mode.")
        break
    predicted_intent = predict_text(user_input, loaded_model, loaded_tokenizer, loaded_encoder)
    print(f"Predicted Intent: {predicted_intent}\n")
