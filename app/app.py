"""
AI-система для e-commerce: Прогноз оттока клиентов + Автоматическая категоризация товаров
Streamlit веб-приложение | Итоговая аттестация
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

# --- Настройка страницы (первая строка!) ---
st.set_page_config(
    page_title="AI Churn & Product Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Пути к артефактам ---
ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

# --- Кэшированная загрузка моделей ---
@st.cache_resource(show_spinner="Загрузка моделей...")
def load_all():
    churn_model = joblib.load(MODELS_DIR / "churn_model.pkl")
    feature_list = joblib.load(MODELS_DIR / "churn_features_list.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    return churn_model, feature_list, scaler

@st.cache_resource(show_spinner="Загрузка NLP-модели...")
def load_nlp():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODELS_DIR / "product_classifier.keras")
    tokenizer = joblib.load(MODELS_DIR / "product_tokenizer.pkl")
    cat_map = joblib.load(MODELS_DIR / "category_mapping.pkl")
    return model, tokenizer, cat_map

@st.cache_data(show_spinner="Загрузка данных...")
def load_data():
    df = pd.read_csv(DATA_DIR / "churn_features_clean.csv")
    return df

# --- Сайдбар ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=80)
    st.title("🤖 AI-платформа")
    st.caption("Прогноз оттока + Категоризация товаров")
    st.divider()
    page = st.radio("Навигация", [
        "🏠 Главная",
        "📉 Прогноз оттока",
        "🏷️ Категоризация товаров",
        "📊 Аналитика моделей",
        "ℹ️ О проекте"
    ])
    st.divider()
    st.caption("© 2026 | Итоговая аттестация")

# ============================================================
# СТРАНИЦА 1: ГЛАВНАЯ
# ============================================================
if page == "🏠 Главная":
    st.title("Интеллектуальная система для e-commerce")
    st.markdown("""
    Веб-приложение объединяет две ML-модели для решения управленческих задач 
    мобильного приложения интернет-магазина:
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📉 Прогноз оттока клиентов")
        st.markdown("""
        **Модель:** XGBoost (бинарная классификация)
        
        **Recall:** 0.82 — выявляет 82% уходящих клиентов
        
        **Цель:** раннее выявление пользователей группы риска
        """)
        st.metric("ROC-AUC", "0.661")
        st.metric("Recall", "0.823")
    with col2:
        st.subheader("🏷️ Категоризация товаров")
        st.markdown("""
        **Модель:** Bidirectional LSTM (30 классов)
        
        **Accuracy:** 1.00 — корректно определяет категорию
        
        **Цель:** автоматизация загрузки каталога
        """)
        st.metric("Accuracy", "1.000")
        st.metric("F1-weighted", "1.000")
    
    st.divider()
    st.subheader("📌 Как пользоваться")
    st.markdown("""
    1. Перейдите во вкладку **Прогноз оттока** и заполните метрики пользователя
    2. Нажмите кнопку предсказания — получите вероятность оттока и рекомендации
    3. Перейдите во вкладку **Категоризация товаров** и введите название
    4. Вкладка **Аналитика** содержит метрики и графики качества моделей
    """)
    
    # Быстрая статистика по данным
    try:
        df = load_data()
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Пользователей в базе", f"{len(df):,}")
        col_b.metric("Доля оттока", f"{df['is_churned'].mean():.1%}")
        col_c.metric("Средний чек", f"{df['avg_order_value'].mean():,.0f} ₽")
    except Exception:
        pass

# ============================================================
# СТРАНИЦА 2: ПРОГНОЗ ОТТОКА
# ============================================================
elif page == "📉 Прогноз оттока":
    st.title("Прогноз оттока клиента")
    st.markdown("Заполните поведенческие метрики пользователя для оценки риска ухода.")
    
    churn_model, feature_list, scaler = load_all()
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Активность")
        days_reg = st.number_input("Дней с регистрации", 0, 3650, 200)
        sessions = st.number_input("Всего сессий", 0, 500, 5)
        avg_dur = st.number_input("Средняя длительность сессии (мин)", 0.0, 300.0, 8.5)
        days_last = st.number_input("Дней с последней сессии", 0, 3650, 15)
    with col2:
        st.subheader("Транзакции и обратная связь")
        purchases = st.number_input("Количество покупок", 0, 500, 2)
        revenue = st.number_input("Общая выручка (₽)", 0.0, 1_000_000.0, 3500.0)
        cart_abandon = st.slider("Доля брошенных корзин", 0.0, 1.0, 0.30, 0.05)
        tickets = st.number_input("Обращения в поддержку", 0, 50, 1)
        neg_reviews = st.number_input("Негативные отзывы", 0, 50, 0)
    
    if st.button("🔮 Предсказать риск оттока", type="primary", use_container_width=True):
        input_data = {
            'days_since_registration': days_reg,
            'total_sessions_count': sessions,
            'avg_session_duration_minutes': avg_dur,
            'days_since_last_session': days_last,
            'total_purchases_count': purchases,
            'total_revenue': revenue,
            'avg_order_value': revenue / max(purchases, 1),
            'cart_abandonment_rate': cart_abandon,
            'product_views_count': sessions * 4,
            'favorite_items_count': max(1, purchases),
            'support_tickets_count': tickets,
            'negative_reviews_count': neg_reviews,
        }
        df_in = pd.DataFrame([input_data])
        # Добавляем отсутствующие one-hot колонки
        for col in feature_list:
            if col not in df_in.columns:
                df_in[col] = 0
        df_in = df_in[feature_list]
        
        prob = float(churn_model.predict_proba(df_in)[0][1])
        
        # Визуализация
        col_r, col_g = st.columns([1, 2])
        with col_r:
            st.metric("Вероятность оттока", f"{prob:.1%}")
        with col_g:
            if prob > 0.7:
                st.error("⚠️ **ВЫСОКИЙ РИСК**")
                st.markdown("""
                **Рекомендации:**
                - Немедленный push + email в течение 24 часов
                - Персональный промокод (скидка 20-30%)
                - Звонок менеджера для VIP-клиентов
                - Ручной анализ последних действий
                """)
            elif prob > 0.3:
                st.warning("🟡 **СРЕДНИЙ РИСК**")
                st.markdown("""
                **Рекомендации:**
                - Реактивационная email-кампания
                - Персонализированные рекомендации товаров
                - Напоминание о корзине и избранном
                - Бесплатная доставка от суммы
                """)
            else:
                st.success("🟢 **НИЗКИЙ РИСК**")
                st.markdown("""
                **Рекомендации:**
                - Стандартная коммуникация
                - Программа лояльности
                - Cross-sell / up-sell
                - Запрос отзыва
                """)
        
        # Gauge-визуализация
        st.progress(prob, text=f"Шкала риска: {prob:.0%}")

# ============================================================
# СТРАНИЦА 3: КАТЕГОРИЗАЦИЯ ТОВАРОВ
# ============================================================
elif page == "🏷️ Категоризация товаров":
    st.title("Автоматическая категоризация товаров")
    st.markdown("Введите название товара — нейросеть определит его категорию.")
    
    nlp_model, tokenizer, cat_map = load_nlp()
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    idx_to_cat = {v: k for k, v in cat_map.items()}
    
    product_name = st.text_input(
        "Название товара",
        "Brand_064 Clothing Model 00386",
        help="Примеры: 'Brand_033 Toys Model 00109', 'Brand_086 Smartphones Model 01234'"
    )
    
    if st.button("🏷️ Определить категорию", type="primary", use_container_width=True):
        seq = tokenizer.texts_to_sequences([product_name])
        padded = pad_sequences(seq, maxlen=30, padding='post', truncating='post')
        probs = nlp_model.predict(padded, verbose=0)[0]
        top_idx = int(np.argmax(probs))
        top_cat = idx_to_cat.get(top_idx, "Неизвестно")
        confidence = probs[top_idx]
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.success(f"**Категория:** {top_cat}")
            st.metric("Уверенность модели", f"{confidence:.1%}")
        with col2:
            # Топ-5 категорий
            top5_idx = np.argsort(probs)[::-1][:5]
            chart_data = pd.DataFrame({
                'Категория': [f"Cat {idx_to_cat.get(i, i)}" for i in top5_idx],
                'Вероятность': [probs[i] for i in top5_idx]
            })
            st.bar_chart(chart_data.set_index('Категория'))
    
    # Примеры
    st.divider()
    st.subheader("💡 Примеры для тестирования")
    examples = [
        "Brand_099 Clothing Model 12345",
        "Brand_077 Toys Model 54321",
        "Brand_012 Smartphones Model 99999",
        "Brand_045 Books Model 11111",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}"):
            st.session_state['prod_name'] = ex

# ============================================================
# СТРАНИЦА 4: АНАЛИТИКА МОДЕЛЕЙ
# ============================================================
elif page == "📊 Аналитика моделей":
    st.title("Метрики качества моделей")
    
    tab1, tab2 = st.tabs(["📉 Churn Prediction", "🏷️ NLP Классификация"])
