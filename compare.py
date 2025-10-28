import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch
import os

# Note: Download ISOT dataset from https://www.uvic.ca/ecs/ece/isot/assets/docs/ISOT_Fake_News_Dataset.zip
# Extract and place True.csv and Fake.csv in the working directory.
# Alternatively, use Kaggle: https://www.kaggle.com/datasets/csmalarkodi/isot-fake-news-dataset

# Load and prepare data
true = pd.read_csv('True.csv')
true['label'] = 0  # Real news
fake = pd.read_csv('Fake.csv')
fake['label'] = 1  # Fake news
df = pd.concat([true, fake], ignore_index=True)
df['text'] = df['title'] + ' ' + df['text']  # Combine title and text
df = df[['text', 'label']].dropna()

X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Function to print metrics
def print_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"{model_name} - Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
    return acc, prec, rec, f1

# Traditional ML Models with TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# SVM
svm = SVC(kernel='linear', probability=True)
svm.fit(X_train_tfidf, y_train)
y_pred_svm = svm.predict(X_test_tfidf)
svm_metrics = print_metrics(y_test, y_pred_svm, "SVM")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_tfidf, y_train)
y_pred_rf = rf.predict(X_test_tfidf)
rf_metrics = print_metrics(y_test, y_pred_rf, "Random Forest")

# LSTM
max_words = 5000
max_len = 200
tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)
X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len)

model_lstm = Sequential()
model_lstm.add(Embedding(max_words, 128, input_length=max_len))
model_lstm.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model_lstm.add(Dense(1, activation='sigmoid'))
model_lstm.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

model_lstm.fit(X_train_seq, y_train, epochs=5, batch_size=64, validation_split=0.2, verbose=1)
y_pred_lstm_prob = model_lstm.predict(X_test_seq)
y_pred_lstm = (y_pred_lstm_prob > 0.5).astype(int).flatten()
lstm_metrics = print_metrics(y_test, y_pred_lstm, "LSTM")

# BERT
tokenizer_bert = BertTokenizer.from_pretrained('bert-base-uncased')

def tokenize_function(examples):
    return tokenizer_bert(examples['text'], padding='max_length', truncation=True, max_length=512)

train_df = pd.DataFrame({'text': X_train, 'label': y_train})
test_df = pd.DataFrame({'text': X_test, 'label': y_test})
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

model_bert = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='accuracy',
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {'accuracy': acc}

trainer = Trainer(
    model=model_bert,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics
)

trainer.train()
predictions = trainer.predict(tokenized_test)
y_pred_bert = predictions.predictions.argmax(-1)
bert_metrics = print_metrics(y_test, y_pred_bert, "BERT")

# Create comparison table
metrics_df = pd.DataFrame({
    'Model': ['SVM', 'Random Forest', 'LSTM', 'BERT'],
    'Accuracy': [svm_metrics[0], rf_metrics[0], lstm_metrics[0], bert_metrics[0]],
    'Precision': [svm_metrics[1], rf_metrics[1], lstm_metrics[1], bert_metrics[1]],
    'Recall': [svm_metrics[2], rf_metrics[2], lstm_metrics[2], bert_metrics[2]],
    'F1-Score': [svm_metrics[3], rf_metrics[3], lstm_metrics[3], bert_metrics[3]]
})
print("\nPerformance Comparison:")
print(metrics_df)

# Confusion Matrix for BERT
cm = confusion_matrix(y_test, y_pred_bert)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix for BERT')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# ROC Curve
models = {'SVM': svm, 'Random Forest': rf, 'LSTM': model_lstm, 'BERT': trainer.model}
plt.figure(figsize=(10,8))
for name, model in models.items():
    if name in ['SVM', 'Random Forest']:
        y_prob = model.predict_proba(X_test_tfidf)[:,1]
    elif name == 'LSTM':
        y_prob = y_pred_lstm_prob.flatten()
    elif name == 'BERT':
        predictions = trainer.predict(tokenized_test)
        y_prob = torch.softmax(torch.tensor(predictions.predictions), dim=-1)[:,1].numpy()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0,1], [0,1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.show()