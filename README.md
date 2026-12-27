# 🤖 AI-система для e-commerce: Прогноз оттока и категоризация товаров

Веб-приложение на Streamlit, объединяющее две ML-модели для решения 
управленческих задач мобильного приложения интернет-магазина.

## 🎯 Задача

**Управленческая задача:** снижение оттока клиентов и автоматизация 
каталожных операций в e-commerce.

**Решение:**
1. **XGBoost** — бинарная классификация риска оттока (Recall = 0.82)
2. **Bidirectional LSTM** — многоклассовая категоризация товаров (Accuracy = 1.00)

## 🚀 Быстрый старт

### Локальный запуск
```bash
git clone https://github.com/alinaladys/churn-prediction-app.git
cd churn-prediction-app
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
pip install -r app/requirements.txt
streamlit run app/app.py
