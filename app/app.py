
import sys
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_dataframe


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CyberGuard AI | Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Cairo', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(120deg, #14243b, #102d3b);
    border: 1px solid #24516a;
    border-radius: 18px;
    padding: 27px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #f8fafc;
    font-size: 30px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #a5b4c8;
    font-size: 14px;
    margin-top: 8px;
}

.metric-card {
    background: #141f32;
    border: 1px solid #273950;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.metric-title {
    color: #9caec4;
    font-size: 13px;
}

.metric-value {
    color: #f8fafc;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-sub {
    color: #8296ad;
    font-size: 11px;
    margin-top: 3px;
}

.section-title {
    color: #f1f5f9;
    font-size: 21px;
    font-weight: 700;
    margin-top: 22px;
    margin-bottom: 12px;
}

.status-good {
    background: #12352f;
    color: #5ee0b5;
    border: 1px solid #236451;
    padding: 10px 15px;
    border-radius: 10px;
}

.small-note {
    color: #91a3b9;
    font-size: 12px;
}

div[data-testid="stMetric"] {
    background: #141f32;
    border: 1px solid #273950;
    border-radius: 14px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #a5b4c8;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc;
}

.stButton button {
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

div[data-testid="stFileUploader"] {
    background: #141f32;
    border: 1px dashed #3b6680;
    border-radius: 14px;
    padding: 12px;
}

h1, h2, h3 {
    color: #f1f5f9;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_models():

    preprocessing = joblib.load(
        PROJECT_ROOT / "models" / "preprocessing_objects.joblib"
    )

    binary_package = joblib.load(
        PROJECT_ROOT / "models" / "random_forest_binary_improved.pkl"
    )

    multiclass_package = joblib.load(
        PROJECT_ROOT / "models" / "hist_gradient_boosting_multiclass.joblib"
    )

    return preprocessing, binary_package, multiclass_package


try:
    preprocessing, binary_package, multiclass_package = load_models()

    binary_model = binary_package["model"]
    threshold = binary_package["threshold"]

    multiclass_model = multiclass_package["model"]
    label_encoder = multiclass_package["label_encoder"]

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🛡️ CyberGuard AI")
    st.caption("NETWORK INTRUSION DETECTION")

    st.divider()

    page = st.radio(
        "القائمة الرئيسية",
        [
            "🏠 لوحة المراقبة",
            "🔍 تحليل حركة الشبكة",
            "📊 نتائج التحليل",
            "🧠 تقييم النماذج",
            "ℹ️ حول المشروع"
        ]
    )

    st.divider()

    st.markdown("### حالة النظام")

    st.success("النماذج محمّلة")

    st.markdown("### النماذج المستخدمة")

    st.caption("Binary Classification")
    st.write("Random Forest")

    st.caption("Multiclass Classification")
    st.write("HistGradientBoosting")

    st.caption("Preprocessing")
    st.write("StandardScaler + OneHotEncoder")

    st.divider()

    st.caption("AI Network Intrusion Detection")
    st.caption("UNSW-NB15 Dataset")


# ==========================================
# HELPERS
# ==========================================

def create_metric(title, value, subtitle=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def run_analysis(input_df):

    X_processed = preprocess_dataframe(
        input_df,
        preprocessing
    )

    binary_probabilities = binary_model.predict_proba(
        X_processed
    )[:, 1]

    binary_predictions = (
        binary_probabilities >= threshold
    ).astype(int)

    multiclass_probabilities = multiclass_model.predict_proba(
        X_processed
    )

    multiclass_predictions = np.argmax(
        multiclass_probabilities,
        axis=1
    )

    multiclass_labels = label_encoder.inverse_transform(
        multiclass_predictions
    )

    multiclass_confidence = (
        np.max(multiclass_probabilities, axis=1) * 100
    )

    results = input_df.copy()

    results["Binary_Prediction"] = np.where(
        binary_predictions == 1,
        "Attack",
        "Normal"
    )

    results["Attack_Probability"] = (
        binary_probabilities * 100
    ).round(2)

    results["Multiclass_Prediction"] = multiclass_labels

    results["Multiclass_Confidence"] = (
        multiclass_confidence
    ).round(2)

    results["Final_Prediction"] = np.where(
        binary_predictions == 0,
        "Normal",
        np.where(
            multiclass_labels == "Normal",
            "Attack - Type Uncertain",
            multiclass_labels
        )
    )

    return results


def get_analysis_metrics(results):

    total = len(results)

    attacks = int(
        (results["Binary_Prediction"] == "Attack").sum()
    )

    normal = total - attacks

    attack_rate = (
        attacks / total * 100 if total else 0
    )

    return total, attacks, normal, attack_rate


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🛡️ CyberGuard AI</h1>
    <p>
        منصة ذكية لاكتشاف التهديدات والهجمات السيبرانية
        وتحليل حركة مرور الشبكات باستخدام Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# PAGE: DASHBOARD
# ==========================================

if page == "🏠 لوحة المراقبة":

    st.markdown("## لوحة المراقبة الأمنية")

    if "analysis_results" not in st.session_state:

        st.info(
            "لا توجد نتائج تحليل حالياً. "
            "انتقل إلى صفحة تحليل حركة الشبكة وارفع ملف CSV للبدء."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            create_metric("النموذج الثنائي", "Random Forest", "Binary Detection")

        with c2:
            create_metric("نموذج تصنيف الهجمات", "HistGradientBoosting", "10 Classes")

        with c3:
            create_metric("عتبة كشف الهجوم", "0.40", "Decision Threshold")

    else:

        results = st.session_state["analysis_results"]

        total, attacks, normal, attack_rate = get_analysis_metrics(
            results
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            create_metric("إجمالي السجلات", f"{total:,}", "Network Records")

        with c2:
            create_metric("الهجمات المكتشفة", f"{attacks:,}", "Detected Attacks")

        with c3:
            create_metric("الحركة الطبيعية", f"{normal:,}", "Normal Traffic")

        with c4:
            create_metric("نسبة الهجمات", f"{attack_rate:.2f}%", "Attack Rate")

        st.markdown('<div class="section-title">توزيع حركة الشبكة</div>', unsafe_allow_html=True)

        left, right = st.columns(2)

        with left:

            distribution = pd.DataFrame({
                "الحالة": ["هجمات", "طبيعي"],
                "العدد": [attacks, normal]
            })

            fig = px.pie(
                distribution,
                names="الحالة",
                values="العدد",
                hole=0.62,
                color="الحالة",
                color_discrete_map={
                    "هجمات": "#ef4444",
                    "طبيعي": "#14b8a6"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
                legend_title_text=""
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:

            attack_rows = results[
                results["Binary_Prediction"] == "Attack"
            ]

            attack_types = attack_rows[
                "Multiclass_Prediction"
            ].replace({
                "Normal": "غير محدد"
            }).value_counts().reset_index()

            attack_types.columns = ["نوع الهجوم", "العدد"]

            fig = px.bar(
                attack_types,
                x="العدد",
                y="نوع الهجوم",
                orientation="h",
                text="العدد",
                color="العدد",
                color_continuous_scale="Teal"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis_title="",
                coloraxis_showscale=False
            )

            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-title">أحدث نتائج التحليل</div>', unsafe_allow_html=True)

        st.dataframe(
            results.tail(15),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# PAGE: UPLOAD AND ANALYZE
# ==========================================

elif page == "🔍 تحليل حركة الشبكة":

    st.markdown("## تحليل حركة مرور الشبكة")
    st.caption("ارفع ملف CSV يحتوي على خصائص حركة الشبكة المطلوبة.")

    uploaded_file = st.file_uploader(
        "اختر ملف CSV",
        type=["csv"],
        key="network_csv"
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(
                BytesIO(uploaded_file.getvalue())
            )

            st.success(
                f"تم تحميل الملف بنجاح: {len(input_df):,} سجل"
            )

            a, b, c = st.columns(3)

            a.metric("عدد السجلات", f"{len(input_df):,}")
            b.metric("عدد الأعمدة", len(input_df.columns))
            c.metric("حجم الملف", f"{len(uploaded_file.getvalue()) / 1024:.1f} KB")

            with st.expander("معاينة البيانات"):

                st.dataframe(
                    input_df.head(10),
                    use_container_width=True
                )

            if st.button(
                "🚀 بدء التحليل الأمني",
                type="primary",
                use_container_width=True
            ):

                progress = st.progress(0)
                status = st.empty()

                status.info("جارٍ تجهيز البيانات...")
                progress.progress(20)

                try:

                    results = run_analysis(input_df)

                    progress.progress(100)
                    status.success("اكتمل التحليل بنجاح.")

                    st.session_state["analysis_results"] = results
                    st.session_state["uploaded_filename"] = uploaded_file.name

                    st.balloons()

                    st.success(
                        "تم حفظ نتائج التحليل. "
                        "انتقل إلى لوحة المراقبة لمشاهدة الإحصائيات."
                    )

                except Exception as error:

                    status.empty()
                    progress.empty()
                    st.error(f"حدث خطأ أثناء التحليل: {error}")

        except Exception as error:

            st.error(f"تعذر قراءة ملف CSV: {error}")


# ==========================================
# PAGE: RESULTS
# ==========================================

elif page == "📊 نتائج التحليل":

    st.markdown("## نتائج تحليل حركة الشبكة")

    if "analysis_results" not in st.session_state:

        st.warning("لا توجد نتائج. قم بتحليل ملف CSV أولاً.")

    else:

        results = st.session_state["analysis_results"]

        total, attacks, normal, attack_rate = get_analysis_metrics(
            results
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("إجمالي السجلات", f"{total:,}")
        c2.metric("الهجمات", f"{attacks:,}")
        c3.metric("الطبيعي", f"{normal:,}")

        st.markdown("### توزيع أنواع الهجمات")

        attack_rows = results[
            results["Binary_Prediction"] == "Attack"
        ].copy()

        attack_rows["Attack_Type"] = attack_rows[
            "Multiclass_Prediction"
        ].replace({"Normal": "غير محدد"})

        type_counts = (
            attack_rows["Attack_Type"]
            .value_counts()
            .rename_axis("نوع الهجوم")
            .reset_index(name="عدد السجلات")
        )

        if not type_counts.empty:

            fig = px.bar(
                type_counts,
                x="نوع الهجوم",
                y="عدد السجلات",
                color="عدد السجلات",
                text_auto=True,
                color_continuous_scale="Teal"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                type_counts,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("### تفاصيل السجلات")

        search = st.text_input(
            "ابحث عن نوع الهجوم أو حالة السجل"
        )

        filtered = results.copy()

        if search:
            mask = filtered.astype(str).apply(
                lambda col: col.str.contains(
                    search,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            filtered = filtered[mask]

        st.caption(f"السجلات المعروضة: {len(filtered):,}")

        st.dataframe(
            filtered,
            use_container_width=True,
            height=450,
            hide_index=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ تنزيل جميع النتائج CSV",
            data=csv_data,
            file_name="CyberGuard_AI_Analysis.csv",
            mime="text/csv",
            use_container_width=True
        )


# ==========================================
# PAGE: MODEL EVALUATION
# ==========================================

elif page == "🧠 تقييم النماذج":

    st.markdown("## تقييم أداء النماذج")

    st.info(
        "يمكن حساب مقاييس الأداء الفعلية عند وجود الأعمدة "
        "label و attack_cat في ملف CSV."
    )

    if "analysis_results" not in st.session_state:

        st.warning("حلّل ملف بيانات أولاً.")

    else:

        results = st.session_state["analysis_results"]

        if "label" in results.columns:

            y_true = pd.to_numeric(
                results["label"],
                errors="coerce"
            )

            valid = y_true.notna()

            if valid.any():

                y_true_binary = y_true[valid].astype(int)

                y_pred_binary = (
                    results.loc[valid, "Binary_Prediction"] == "Attack"
                ).astype(int)

                accuracy = accuracy_score(
                    y_true_binary,
                    y_pred_binary
                )

                precision = precision_score(
                    y_true_binary,
                    y_pred_binary,
                    zero_division=0
                )

                recall = recall_score(
                    y_true_binary,
                    y_pred_binary,
                    zero_division=0
                )

                f1 = f1_score(
                    y_true_binary,
                    y_pred_binary,
                    zero_division=0
                )

                st.markdown("### Binary Classification")

                m1, m2, m3, m4 = st.columns(4)

                m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
                m2.metric("Precision", f"{precision * 100:.2f}%")
                m3.metric("Recall", f"{recall * 100:.2f}%")
                m4.metric("F1 Score", f"{f1 * 100:.2f}%")

                cm = confusion_matrix(
                    y_true_binary,
                    y_pred_binary,
                    labels=[0, 1]
                )

                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual Normal", "Actual Attack"],
                    columns=["Predicted Normal", "Predicted Attack"]
                )

                fig = px.imshow(
                    cm_df,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="Teal",
                    title="Binary Confusion Matrix"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig, use_container_width=True)

            else:

                st.warning("عمود label لا يحتوي على قيم صالحة للتقييم.")

        else:

            st.warning(
                "لا يوجد عمود label. لا يمكن حساب Accuracy "
                "أو Precision أو Recall دون التصنيفات الحقيقية."
            )

        if "attack_cat" in results.columns:

            actual = results["attack_cat"].astype(str).str.strip()

            valid_multi = actual.isin(label_encoder.classes_)

            if valid_multi.any():

                y_true_multi = actual[valid_multi]
                y_pred_multi = results.loc[
                    valid_multi,
                    "Multiclass_Prediction"
                ]

                st.markdown("### Multiclass Classification")

                st.metric(
                    "Multiclass Accuracy",
                    f"{accuracy_score(y_true_multi, y_pred_multi) * 100:.2f}%"
                )

                report = classification_report(
                    y_true_multi,
                    y_pred_multi,
                    labels=list(label_encoder.classes_),
                    output_dict=True,
                    zero_division=0
                )

                report_df = pd.DataFrame(report).transpose()

                st.dataframe(
                    report_df.round(3),
                    use_container_width=True
                )

        st.caption(
            "هذه المقاييس تُحسب على الملف المرفوع فقط، "
            "ولا تمثل بالضرورة أداء النموذج على بيانات جديدة."
        )


# ==========================================
# PAGE: ABOUT
# ==========================================

elif page == "ℹ️ حول المشروع":

    st.markdown("## حول المشروع")

    st.markdown("""
    **CyberGuard AI** هو نظام لاكتشاف التسلل والهجمات في
    شبكات الحاسوب باستخدام تقنيات Machine Learning.

    ### التقنيات المستخدمة

    - Python
    - Pandas و NumPy
    - Scikit-learn
    - Random Forest
    - HistGradientBoosting
    - Streamlit
    - Plotly
    - StandardScaler
    - OneHotEncoder

    ### مجموعة البيانات

    UNSW-NB15 Network Intrusion Detection Dataset.

    ### آلية العمل

    1. رفع بيانات حركة الشبكة بصيغة CSV.
    2. تجهيز الخصائص ومعالجتها.
    3. اكتشاف الحركة الطبيعية والهجمات.
    4. تصنيف نوع الهجوم.
    5. عرض النتائج والإحصائيات.
    6. تصدير نتائج التحليل.

    ### ملاحظة علمية

    النظام أداة مساعدة لتحليل حركة الشبكة، ولا ينبغي
    الاعتماد عليه وحده لاتخاذ قرارات أمنية حرجة.
    """)

    st.divider()

    st.markdown("### Model Configuration")

    st.write("Binary threshold:", threshold)
    st.write("Binary model:", binary_package["model_name"])
    st.write("Multiclass model:", multiclass_package["model_name"])
    st.write("Number of features:", len(preprocessing["processed_feature_names"]))
    st.write("Number of classes:", len(label_encoder.classes_))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#718096; padding:15px;">
        🛡️ CyberGuard AI | Network Intrusion Detection
        <br>
        Machine Learning Based Cybersecurity Analytics
    </div>
    """,
    unsafe_allow_html=True
)
