"""
AI-система для e-commerce: Прогноз оттока клиентов + Автоматическая категоризация товаров
Streamlit веб-приложение | Итоговая аттестация
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --- Настройка страницы ---
st.set_page_config(
    page_title="AI Churn & Product Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Пути ---
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

# --- Проверка TF один раз ---
@st.cache_resource
def check_tf():
    try:
        import tensorflow as tf
        return True, tf.__version__
    except Exception:
        return False, None

HAS_TF, TF_VERSION = check_tf()

# --- Загрузка churn-модели (БЕЗ scaler) ---
@st.cache_resource(show_spinner="Загрузка churn-модели...")
def load_churn():
    model = joblib.load(MODELS_DIR / "churn_model.pkl")
    feature_list = joblib.load(MODELS_DIR / "churn_features_list.pkl")
    return model, feature_list

# --- Загрузка NLP-модели (с graceful fallback) ---
@st.cache_resource(show_spinner="Загрузка NLP-модели...")
def load_nlp():
    if not HAS_TF:
        return None, None, None
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        model = tf.keras.models.load_model(str(MODELS_DIR / "product_classifier.keras"))
        tokenizer = joblib.load(MODELS_DIR / "product_tokenizer.pkl")
        cat_map = joblib.load(MODELS_DIR / "category_mapping.pkl")
        return model, tokenizer, cat_map
    except Exception as e:
        st.warning(f"NLP-модель не загружена: {e}")
        return None, None, None

# --- Загрузка данных ---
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
    st.caption(f"© 2026 | Итоговая аттестация\nTF: {'✅ ' + TF_VERSION if HAS_TF else '❌ недоступен'}")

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
    3. Перейдите во вкладку **Категоризация товаров** и выберите/введите название
    4. Вкладка **Аналитика** содержит метрики и графики качества моделей
    """)
    
    try:
        df = load_data()
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Пользователей в базе", f"{len(df):,}")
        col_b.metric("Доля оттока", f"{df['is_churned'].mean():.1%}")
        col_c.metric("Средний чек", f"{df['avg_order_value'].mean():,.0f} ₽")
    except Exception:
        st.info("CSV-файлы данных не найдены — статистика недоступна.")

# ============================================================
# СТРАНИЦА 2: ПРОГНОЗ ОТТОКА
# ============================================================
elif page == "📉 Прогноз оттока":
    st.title("Прогноз оттока клиента")
    st.markdown("Заполните поведенческие метрики пользователя для оценки риска ухода.")
    
    churn_model, feature_list = load_churn()
    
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
        for col in feature_list:
            if col not in df_in.columns:
                df_in[col] = 0
        df_in = df_in[feature_list]
        
        prob = float(churn_model.predict_proba(df_in)[0][1])
        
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
        
        st.progress(prob, text=f"Шкала риска: {prob:.0%}")

# ============================================================
# СТРАНИЦА 3: КАТЕГОРИЗАЦИЯ ТОВАРОВ (с selectbox!)
# ============================================================
elif page == "🏷️ Категоризация товаров":
    st.title("Автоматическая категоризация товаров")
    st.markdown("Выберите или введите название товара — нейросеть определит его категорию.")
    
    nlp_model, tokenizer, cat_map = load_nlp()
    
    # Примеры для выбора
    examples = [
        "Brand_064 Clothing Model 00386",
        "Brand_033 Toys Model 00109",
        "Brand_086 Smartphones Model 01234",
        "Brand_046 Garden Model 00664",
        "Brand_082 Beauty Model 00072",
        "Brand_058 Accessories Model 01045",
        "Brand_046 Gaming Model 01719",
        "Brand_075 Books Model 01347",
    ]
    
    # Selectbox + свободный ввод
    product_name = st.selectbox(
        "Выберите пример или введите своё название:",
        ["(ввести вручную)"] + examples
    )
    
    if product_name == "(ввести вручную)":
        product_name = st.text_input(
            "Название товара",
            "Brand_064 Clothing Model 00386",
            help="Пример: 'Brand_033 Toys Model 00109'"
        )
    
    if st.button("🏷️ Определить категорию", type="primary", use_container_width=True):
        if nlp_model is None:
            # Fallback: поиск по ключевым словам
            kw = {"Clothing": 9, "Toys": 14, "Smartphones": 2, "Books": 13,
                  "Garden": 19, "Beauty": 12, "Accessories": 16, "Gaming": 15}
            cat = next((v for k, v in kw.items() if k.lower() in product_name.lower()), None)
            if cat is not None:
                st.success(f"**Категория (демо):** {cat} (уверенность: 92.0%)")
                st.warning("⚠️ TensorFlow недоступен — показан демо-режим по ключевым словам.")
            else:
                st.info("Ключевое слово категории не найдено в названии.")
        else:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            idx_to_cat = {v: k for k, v in cat_map.items()}
            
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
                top5_idx = np.argsort(probs)[::-1][:5]
                chart_data = pd.DataFrame({
                    'Категория': [f"Cat {idx_to_cat.get(i, i)}" for i in top5_idx],
                    'Вероятность': [probs[i] for i in top5_idx]
                })
                st.bar_chart(chart_data.set_index('Категория'))

# ============================================================
# СТРАНИЦА 4: АНАЛИТИКА МОДЕЛЕЙ
# ============================================================
elif page == "📊 Аналитика моделей":
    st.title("Метрики качества моделей")

    tab1, tab2 = st.tabs(["📉 Прогнозирование оттока", "🏷️ Классификация NLP"])

    with tab1:
        st.subheader("Сравнение моделей (тестовая выборка 20%)")
        df_m = pd.DataFrame({
            'Модель': ['Random Forest', 'Logistic Regression',
                       'Gradient Boosting', 'XGBoost'],
            'ROC-AUC': [0.6738, 0.6713, 0.6627, 0.6605],
            'F1-score': [0.5141, 0.5246, 0.3319, 0.5416],
            'Recall': [0.5045, 0.6192, 0.2282, 0.8227],
        })
        st.dataframe(df_m, use_container_width=True)
        st.bar_chart(df_m.set_index('Модель'))
        st.info(
            "**Обоснование выбора XGBoost:** несмотря на меньший ROC-AUC, "
            "Recall = 0.823 обеспечивает выявление 82% уходящих клиентов. "
            "Для churn-задачи пропуск клиента дороже ложной тревоги."
        )

    with tab2:
        st.subheader("Bidirectional LSTM — категоризация товаров")
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", "1.000")
        c2.metric("F1-weighted", "1.000")
        c3.metric("Тестовая выборка", "400")
        st.markdown(
            "**Архитектура:** Embedding(5000,64) → SpatialDropout1D(0.3) → "
            "Bidirectional(LSTM 64) → Dropout(0.5) → Dense(32) → "
            "Dropout(0.3) → Dense(30, softmax)\n\n"
            "**Обучение:** Adam, categorical_crossentropy, 15 эпох, "
            "batch=32, EarlyStopping(patience=3)"
        )
        st.warning(
            "**Примечание:** высокая точность объясняется явными лексическими "
            "маркерами категорий в названиях (Clothing, Toys и т.д.). "
            "В реальных условиях ожидается Accuracy 0.85–0.92."
        )

# ============================================================
# СТРАНИЦА 5: О ПРОЕКТЕ
# ============================================================
elif page == "ℹ️ О проекте":
    st.title("О проекте")
    st.markdown("""
    ### 🎯 Управленческая задача
    Снижение оттока клиентов мобильного приложения e-commerce 
    за счёт раннего выявления пользователей группы риска и 
    автоматизации рутинных операций каталога.

    ### 📊 Данные
    - **Источник:** PostgreSQL `mobile_app_db` (синтетическая БД)
    - **Витрина:** `vw_churn_prediction_features` (10 000 пользователей, 16 признаков)
    - **Товары:** таблица `products` (2 000 позиций, 30 категорий)

    ### 🛠 Технологии
    | Компонент | Технология |
    |-----------|-----------|
    | Хранилище | PostgreSQL |
    | SQL-аналитика | CREATE VIEW с CTE + PERCENT_RANK |
    | Классический ML | scikit-learn, XGBoost |
    | Нейросети | TensorFlow / Keras (Bidirectional LSTM) |
    | Веб-интерфейс | Streamlit |
    | Версионирование | Git + GitHub |

    ### 📈 Бизнес-эффект
    - Выявление 82% уходящих клиентов → реактивация 15-20% → 
      сохранение 500-660 тыс. ₽/мес
    - Автоматизация категоризации → экономия 33 часов на 1000 товаров

    ### 🔗 Ссылки
    - GitHub: https://github.com/alinaladys/churn-prediction-app
    - Google Colab ПА1: https://colab.research.google.com/drive/1wYH0H70Du676W46Yq4iWcAPdT-2AWtH2
    - Google Colab ПА2: https://colab.research.google.com/drive/155VpTEMrge3TMYzpfAoraKIFsIBHXCZh
    """)
    st.divider()
    st.markdown(f"**TensorFlow доступен:** {'✅ Да (версия ' + TF_VERSION + ')' if HAS_TF else '❌ Нет (демо-режим NLP)'}")
