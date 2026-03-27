
"""
====================================================================================================
📂 FILE: app.py | ملف واجهة المستخدم
====================================================================================================
🇬🇧 English Description:
This is the frontend entry point using Streamlit.
It handles:
1. UI Layout & Design (Sidebar, Inputs, Results).
2. Resource Monitoring (RAM, CPU, GPU Dashboard).
3. Bilingual Support (Switching between Ar/En).
4. Calling the backend `logic.py` to process answers.

🇪🇬 Arabic Description:
هذا هو مدخل الواجهة الأمامية باستخدام مكتبة Streamlit.
يتولى:
1. تصميم وتخطيط الواجهة (القائمة الجانبية، المدخلات، النتائج).
2. مراقبة الموارد (لوحة الرامات، المعالج، وكارت الشاشة).
3. دعم تعدد اللغات (التحويل بين العربية والإنجليزية).
4. استدعاء الخلفية `logic.py` لمعالجة الإجابات.
====================================================================================================
"""

import streamlit as st
import time
import psutil
import subprocess
from logic import load_model, predict, device
from translations import TRANSLATIONS

# ==========================================
# 📊 RESOURCE MONITOR HELPER | مساعد مراقبة الموارد
# ==========================================
def get_system_metrics():
    """
    🇬🇧 Collects real-time system stats.
    Why? To debug crashes on Colab by monitoring if RAM/VRAM is full.
    
    🇪🇬 يجمع إحصائيات النظام لحظياً.
    لماذا؟ لتتبع أسباب الانهيار على Colab عبر مراقبة امتلاء الرامات أو ذاكرة الفيديو.
    """
    # 🇬🇧 System RAM (Capacity: 12GB on Colab)
    # 🇪🇬 رامات النظام (السعة: 12 جيجا على Colab)
    ram = psutil.virtual_memory()
    ram_used = ram.used / (1024 ** 3) # Convert bytes to GB
    ram_total = ram.total / (1024 ** 3)
    ram_percent = ram.percent

    # 🇬🇧 CPU Usage (Capacity: 2 Cores on Colab)
    # 🇪🇬 استهلاك المعالج (السعة: نواتين على Colab)
    cpu_percent = psutil.cpu_percent(interval=None)

    # 🇬🇧 GPU VRAM (Capacity: 16GB on T4) - Via nvidia-smi command
    # 🇪🇬 ذاكرة الفيديو (السعة: 16 جيجا على T4) - عبر أمر nvidia-smi
    gpu_info = "N/A"
    gpu_memory = "N/A"
    try:
        # Run nvidia-smi query to get utilization and memory usage
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,nounits,noheader'], 
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if result.returncode == 0:
            util, used, total = result.stdout.strip().split(',')
            gpu_info = f"{util.strip()}%"
            gpu_memory = f"{int(used)}MB / {int(total)}MB"
    except:
        pass # Fail silently if no NVIDIA GPU found (e.g. local machine without CUDA)

    return ram_used, ram_total, ram_percent, cpu_percent, gpu_info, gpu_memory

# ==========================================
# 🎨 PAGE SETUP (Must be first) | إعداد الصفحة (يجب أن يكون أولاً)
# ==========================================
st.set_page_config(
    page_title="ASAG Grader AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🇬🇧 Load Custom CSS for advanced styling
# 🇪🇬 تحميل CSS المخصص للتنسيق المتقدم
with open("styles.css", "r") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==========================================
# 🌐 LANGUAGE SETUP | إعداد اللغات
# ==========================================
# 🇬🇧 Initialize Session State for Language (Default: Arabic)
# 🇪🇬 تهيئة حالة الجلسة للغة (الافتراضي: العربية)
if 'lang' not in st.session_state:
    st.session_state.lang = 'ar'

def toggle_lang():
    """Switches between 'ar' and 'en'"""
    if st.session_state.lang == 'ar':
        st.session_state.lang = 'en'
    else:
        st.session_state.lang = 'ar'

# 🇬🇧 Sidebar Button to Toggle Language
# 🇪🇬 زر القائمة الجانبية لتغيير اللغة
lang_btn_label = "Switch to English 🇺🇸" if st.session_state.lang == 'ar' else "التحويل للعربية 🇪🇬"
st.sidebar.button(lang_btn_label, on_click=toggle_lang)

# 🇬🇧 Select Dictionary based on current language
# 🇪🇬 اختيار القاموس بناءً على اللغة الحالية
txt = TRANSLATIONS[st.session_state.lang]

# 🇬🇧 Dynamic Directionality (RTL for Arabic, LTR for English)
# 🇪🇬 اتجاه ديناميكي (يمين لليسار للعربية، يسار لليمين للإنجليزية)
st.markdown(f"""
<style>
    .stApp {{ direction: {'rtl' if st.session_state.lang == 'ar' else 'ltr'}; }}
    .stTextInput, .stTextArea {{ direction: {'rtl' if st.session_state.lang == 'ar' else 'ltr'}; }}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 📟 SIDEBAR MONITOR | لوحة المراقبة الجانبية
# ==========================================
with st.sidebar.expander("📊 System Monitor (Live)", expanded=True):
    r_used, r_total, r_perc, c_perc, g_util, g_mem = get_system_metrics()
    
    # RAM Display
    st.caption("💻 **System RAM:**")
    st.progress(r_perc / 100)
    st.write(f"{r_used:.1f}GB / {r_total:.1f}GB ({r_perc}%)")
    
    # CPU Display
    st.caption("⚙️ **CPU Usage:**")
    st.progress(c_perc / 100)
    st.write(f"{c_perc}%")

    # GPU Display
    st.caption("🎮 **GPU VRAM:**")
    st.code(f"Util: {g_util}\nMem:  {g_mem}")
    
    # Refresh Button
    if st.button("🔄 Refresh Stats"):
        st.rerun()

# ==========================================
# 🧠 MODEL LOADING | تحميل الموديل
# ==========================================
with st.spinner(txt["loading_model"]):
    model, tokenizer = load_model(device)

if model is None:
    st.error(txt["error_model_not_found"])
    st.stop()

# ==========================================
# 🌌 UI LAYOUT | تخطيط الواجهة
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4712/4712038.png", width=100)
st.sidebar.title(txt["sidebar_title"])
st.sidebar.info(txt["sidebar_info"])

st.title(txt["main_title"])
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    question = st.text_area(txt["question_label"], height=100, placeholder=txt["question_placeholder"])
    model_answer = st.text_area(txt["model_answer_label"], height=150, placeholder=txt["model_answer_placeholder"])

with col2:
    student_answer = st.text_area(txt["student_answer_label"], height=290, placeholder=txt["student_answer_placeholder"])

# 🇬🇧 Analyze Button Logic
# 🇪🇬 منطق زر التحليل
if st.button(txt["analyze_btn"]):
    if not (question and model_answer and student_answer):
        st.warning(txt["warning_fill_fields"])
    else:
        # Progress Bar Animation
        my_bar = st.progress(0, text=txt["progress_analyzing"])
        time.sleep(0.5)
        my_bar.progress(50, text=txt["progress_measuring"])
        
        # 🇬🇧 Call Backend for Prediction
        # 🇪🇬 استدعاء الخلفية للتوقع
        s1, s2, s3, total, feedback = predict(question, model_answer, student_answer, model, tokenizer, lang=st.session_state.lang)
        
        my_bar.progress(100, text=txt["progress_done"])
        time.sleep(0.2)
        my_bar.empty()

        # ====================
        # 📊 RESULTS DASHBOARD | لوحة النتائج
        # ====================
        st.success(txt["final_score"].format(total=total))
        
        # Metrics Row
        m1, m2, m3 = st.columns(3)
        m1.metric(txt["metric_c1"], f"{s1:.2f}/5", delta_color="normal")
        m2.metric(txt["metric_c2"], f"{s2:.2f}/5", delta_color="normal")
        m3.metric(txt["metric_c3"], f"{s3:.2f}/5", delta_color="normal")

        # Visual Bars
        st.markdown(txt["details_title"])
        st.caption(txt["caption_c1"])
        st.progress(int((s1/5)*100))
        st.caption(txt["caption_c2"])
        st.progress(int((s2/5)*100))
        
        # Feedback Box
        st.markdown("---")
        st.markdown(txt["feedback_title"])
        # Prepare feedback HTML (Replace newlines with <br>)
        feedback_html = feedback.replace('\n', '<br>')
        
        st.markdown(f"""
        <div class="feedback-box">
        {feedback_html}
        </div>
        """, unsafe_allow_html=True)
