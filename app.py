# ============================================================
#  ระบบแนะนำหอพัก (Dormitory Recommendation System)
#  - ใช้ Random Forest ทำนายหอพักที่เหมาะกับนักศึกษา
#  - โหลดข้อมูลจาก URL โดยตรง + เทรนโมเดลครั้งเดียว (cache)
#  รันด้วย:  streamlit run app.py
# ============================================================

# ---------- 1) นำเข้า library (ใช้เท่าที่จำเป็น) ----------
import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # ใช้ backend แบบไม่มีหน้าจอ (เหมาะกับเว็บ)
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------- ค่าคงที่ของระบบ ----------
# URL ข้อมูลจาก Google Drive (อ่านตรงไม่ต้องดาวน์โหลดไฟล์)
DATA_URL = "https://drive.google.com/uc?id=1WLfQAUXiKYCWjXMYSR8Esgknc0BNmoPW"

# คอลัมน์ที่เป็นข้อความและต้องแปลงเป็นตัวเลขด้วย LabelEncoder
TEXT_COLUMNS = ["gender", "faculty", "birth_place", "transaction", "resident_name"]

# คุณลักษณะ (features) ที่ใช้ทำนาย และเป้าหมาย (target)
FEATURES = ["gender", "age", "faculty", "year", "birth_place",
            "monthly_price", "contract_months", "transaction_mins"]
TARGET = "resident_name"

# ธีมสีของกราฟ
BAR_COLOR = "#4C6EF5"
ACCENT_COLOR = "#2F9E44"

# ให้ matplotlib รองรับฟอนต์ไทยถ้าเครื่องมีติดตั้ง (กันชื่อหอพักภาษาไทยกลายเป็นกล่อง)
matplotlib.rcParams["font.family"] = [
    "TH Sarabun New", "Tahoma", "Loma", "Waree", "Garuda",
    "Norasi", "Kinnari", "DejaVu Sans"
]
matplotlib.rcParams["axes.unicode_minus"] = False


# ============================================================
#  ส่วนโหลดข้อมูล + เทรนโมเดล (ทำครั้งเดียวแล้ว cache ไว้)
#  @st.cache_resource -> ไม่เทรนใหม่ทุกครั้งที่เลื่อน slider
# ============================================================
@st.cache_resource(show_spinner="กำลังโหลดข้อมูลและเทรนโมเดล... / Loading & training...")
def load_and_train():
    # ---------- ขั้นตอนที่ 1: โหลดข้อมูล ----------
    df = pd.read_csv(DATA_URL)

    # ---------- ขั้นตอนที่ 2: แปลงคอลัมน์ข้อความเป็นตัวเลข ----------
    df_model = df.copy()
    encoders = {}                         # เก็บ encoder ของแต่ละคอลัมน์ไว้ใช้ตอนทำนาย
    for col in TEXT_COLUMNS:
        if col in df_model.columns:       # เข้ารหัสเฉพาะคอลัมน์ที่มีจริงในข้อมูล
            lb = LabelEncoder()
            df_model[col] = lb.fit_transform(df_model[col].astype(str))
            encoders[col] = lb

    # ---------- ขั้นตอนที่ 3: กำหนด features / target ----------
    x = df_model[FEATURES]
    y = df_model[TARGET]

    # ---------- ขั้นตอนที่ 4: แบ่งข้อมูล train / test (สอบ 20%) ----------
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    # ---------- ขั้นตอนที่ 5: เทรน Random Forest ----------
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    # ประเมินผลด้วยชุดทดสอบ
    accuracy = accuracy_score(y_test, model.predict(x_test))

    # คืนค่าทุกอย่างที่หน้าเว็บต้องใช้
    return df, model, encoders, accuracy


def safe_encode(encoder, value):
    """แปลงค่าที่ผู้ใช้เลือกให้เป็นตัวเลขอย่างปลอดภัย
    - ถ้าตรงกับที่โมเดลเคยเห็น ใช้ค่านั้น
    - ถ้าตัวพิมพ์เล็ก/ใหญ่ต่างกัน จับคู่แบบไม่สนตัวพิมพ์
    - ถ้าไม่พบเลย ใช้ค่าแรกเป็นค่าเริ่มต้น (กันโปรแกรม error)
    """
    classes = list(encoder.classes_)
    if value in classes:
        return int(encoder.transform([value])[0])
    lower_map = {str(c).lower(): c for c in classes}
    if str(value).lower() in lower_map:
        return int(encoder.transform([lower_map[str(value).lower()]])[0])
    return 0


# ============================================================
#  ตั้งค่าหน้าเว็บ + ตกแต่งเล็กน้อยให้ดูสวยงาม
# ============================================================
st.set_page_config(
    page_title="ระบบแนะนำหอพัก | Dorm Recommender",
    page_icon="🏠",
    layout="wide",
)

# CSS เล็กน้อยเพื่อความสวยงาม (หัวเรื่อง / การ์ด / ระยะห่าง)
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1, h2, h3 {letter-spacing: .2px;}
    .subtle {color: #6b7280; font-size: 0.95rem;}
    div[data-testid="stMetric"] {
        background: #F1F5FF; border: 1px solid #DBE4FF;
        padding: 14px 18px; border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# โหลดข้อมูล + โมเดล (เรียกครั้งเดียว ถูก cache ไว้)
df, model, encoders, accuracy = load_and_train()


# ============================================================
#  ส่วนที่ 1 — หัวข้อ + คำอธิบายสั้น ๆ
# ============================================================
st.title("🏠 ระบบแนะนำหอพัก")
st.subheader("Dormitory Recommendation System")
st.markdown(
    "<p class='subtle'>"
    "กรอกข้อมูลนักศึกษา แล้วระบบจะแนะนำหอพักที่เหมาะสมที่สุดด้วยโมเดล Random Forest<br>"
    "Fill in the student profile and the Random Forest model will recommend the best-fit dormitories."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()


# ============================================================
#  ส่วนที่ 2 — แสดงข้อมูลให้เห็นภาพ (ตาราง + กราฟจำนวนต่อหอพัก)
# ============================================================
st.header("📊 ภาพรวมข้อมูล / Data Overview")

col_a, col_b = st.columns([1.2, 1])

with col_a:
    st.markdown("**ตัวอย่างข้อมูล 5 แถวแรก / First 5 rows**")
    st.dataframe(df.head(), use_container_width=True)

with col_b:
    st.markdown("**จำนวนนักศึกษาแต่ละหอพัก / Students per dormitory**")
    # นับจำนวนนักศึกษาในแต่ละหอพักแล้ววาดกราฟแท่ง
    counts = df[TARGET].value_counts()
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.bar(counts.index.astype(str), counts.values, color=BAR_COLOR)
    ax1.set_title("Students per Dormitory")     # ป้ายกราฟเป็นภาษาอังกฤษ
    ax1.set_xlabel("Dormitory")
    ax1.set_ylabel("Number of Students")
    plt.xticks(rotation=45, ha="right")
    fig1.tight_layout()
    st.pyplot(fig1)

st.divider()


# ============================================================
#  ส่วนที่ 3 — แสดงค่า Accuracy
# ============================================================
st.header("🎯 ความแม่นยำของโมเดล / Model Accuracy")
st.metric(label="Accuracy (ชุดทดสอบ / test set)", value=f"{accuracy * 100:.2f}%")
st.caption("วัดจากข้อมูลทดสอบ 20% ที่โมเดลไม่เคยเห็น / Measured on a held-out 20% test set.")
st.divider()


# ============================================================
#  ส่วนที่ 4 — ช่องกรอกข้อมูลนักศึกษา
# ============================================================
st.header("📝 กรอกข้อมูลนักศึกษา / Student Information")

# ดึงรายชื่อจังหวัดจริงจากข้อมูล (สำหรับ selectbox birth_place)
province_options = sorted(df["birth_place"].astype(str).unique().tolist())

c1, c2 = st.columns(2)

with c1:
    gender = st.selectbox(
        "เพศ / Gender",
        options=["female", "male"],
    )
    age = st.slider("อายุ / Age", min_value=18, max_value=23, value=20)
    faculty = st.selectbox(
        "คณะ / Faculty",
        options=[
            "Information Technology",
            "Business Administration and Digital Technology",
            "Engineering",
        ],
    )
    year = st.slider("ชั้นปี / Year", min_value=1, max_value=4, value=1)

with c2:
    birth_place = st.selectbox("จังหวัดที่เกิด / Birth Place", options=province_options)
    monthly_price = st.slider(
        "ค่าเช่าต่อเดือน (บาท) / Monthly Price (THB)",
        min_value=2500, max_value=35000, value=8000, step=500,
    )
    contract_months = st.selectbox(
        "ระยะสัญญา (เดือน) / Contract (months)",
        options=[3, 6, 12], index=2,
    )
    transaction_mins = st.slider(
        "เวลาเดินทาง (นาที) / Commute Time (mins)",
        min_value=5, max_value=70, value=20,
    )

st.divider()


# ============================================================
#  ส่วนที่ 5 — ผลลัพธ์การแนะนำหอพัก
# ============================================================
st.header("✨ ผลการแนะนำ / Recommendation")

if st.button("🔍 แนะนำหอพัก / Recommend", type="primary", use_container_width=True):
    # สร้างแถวข้อมูลจากที่ผู้ใช้กรอก โดยเข้ารหัสให้ตรงกับตอนเทรน
    input_row = {
        "gender": safe_encode(encoders["gender"], gender),
        "age": age,
        "faculty": safe_encode(encoders["faculty"], faculty),
        "year": year,
        "birth_place": safe_encode(encoders["birth_place"], birth_place),
        "monthly_price": monthly_price,
        "contract_months": contract_months,
        "transaction_mins": transaction_mins,
    }
    # จัดคอลัมน์ให้เรียงตาม FEATURES เป๊ะ ๆ ก่อนส่งเข้าโมเดล
    input_df = pd.DataFrame([input_row])[FEATURES]

    # ทำนายความน่าจะเป็นของแต่ละหอพัก
    proba = model.predict_proba(input_df)[0]
    # แปลงรหัสหอพักกลับเป็นชื่อจริง
    dorm_names = encoders[TARGET].inverse_transform(model.classes_)

    # เก็บผลลัพธ์ -> เลือกเฉพาะที่ความน่าจะเป็น > 0 -> เรียงมากไปน้อย
    result = pd.DataFrame({"dorm": dorm_names, "prob": proba})
    result = result[result["prob"] > 0].sort_values("prob", ascending=False)

    # หอพักอันดับ 1 (แนะนำมากที่สุด)
    top = result.iloc[0]
    st.success(
        f"🏆 หอพักที่แนะนำมากที่สุด / Top pick: **{top['dorm']}** "
        f"({top['prob'] * 100:.1f}%)"
    )

    # ---------- วาดกราฟแท่งแนวนอน พร้อมเปอร์เซ็นต์ที่ปลายแท่ง ----------
    fig2, ax2 = plt.subplots(figsize=(7, max(2.2, 0.55 * len(result) + 1)))
    y_pos = range(len(result))
    ax2.barh(list(y_pos), result["prob"].values * 100, color=BAR_COLOR)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(result["dorm"].astype(str).tolist())
    ax2.invert_yaxis()                       # ให้ค่ามากสุดอยู่บนสุด
    ax2.set_xlabel("Probability (%)")        # ป้ายกราฟภาษาอังกฤษ
    ax2.set_title("Recommended Dormitories")
    ax2.set_xlim(0, max(result["prob"].values * 100) * 1.18)  # เผื่อที่ใส่ตัวเลข

    # เขียนเปอร์เซ็นต์ไว้ปลายแท่งแต่ละอัน
    for i, v in enumerate(result["prob"].values * 100):
        ax2.text(v + max(result["prob"].values * 100) * 0.01, i,
                 f"{v:.1f}%", va="center", fontweight="bold", color=ACCENT_COLOR)

    fig2.tight_layout()
    st.pyplot(fig2)

    # ตารางสรุปผล (อ่านง่ายแม้ฟอนต์กราฟมีปัญหา)
    show = result.copy()
    show["prob"] = (show["prob"] * 100).round(2).astype(str) + " %"
    show.columns = ["หอพัก / Dormitory", "ความน่าจะเป็น / Probability"]
    st.dataframe(show.reset_index(drop=True), use_container_width=True)
else:
    st.info("👆 กรอกข้อมูลด้านบนแล้วกดปุ่ม \"แนะนำหอพัก\" / "
            "Fill in the form and click \"Recommend\".")
