# Multi-language Dictionary

TRANSLATIONS = {
    "ar": {
        "page_title": "نظام تصحيح الإجابات الذكي",
        "sidebar_title": "🎓 نظام التصحيح الآلي",
        "sidebar_info": """
        **النظام الآلي لتصحيح الإجابات المقالية**
        
        مدعوم بواسطة:
        - **DeBERTa-v3-Large** (Fine-tuned).
        - **محرك تغذية راجعة هجين**.
        
        تطوير: **فريق المشروع**
        """,
        "main_title": "🧙‍♂️ المصحح الذكي (AI Grader)",
        "question_label": "✍️ نص السؤال:",
        "question_placeholder": "اكتب السؤال هنا...",
        "model_answer_label": "🔑 الإجابة النموذجية:",
        "model_answer_placeholder": "الإجابة الصحيحة...",
        "student_answer_label": "👨‍🎓 إجابة الطالب:",
        "student_answer_placeholder": "الإجابة المراد تصحيحها...",
        "analyze_btn": "🚀 تحليل وتصحيح الإجابة",
        "warning_fill_fields": "⚠️ يرجى ملء جميع الحقول أولاً!",
        "progress_analyzing": "جاري تحليل المعنى...",
        "progress_measuring": "قياس التشابه الدلالي...",
        "progress_done": "تم الانتهاء!",
        "final_score": "🏆 الدرجة النهائية: **{total:.2f} / 5.0**",
        "metric_c1": "دقة المحتوى (C1)",
        "metric_c2": "التسلسل المنطقي (C2)",
        "metric_c3": "سلامة اللغة (C3)",
        "details_title": "### 📊 تفاصيل التقييم:",
        "caption_c1": "دقة المحتوى (علمياً)",
        "caption_c2": "المنطق وتسلسل الأفكار",
        "feedback_title": "### 💬 التغذية الراجعة (AI Feedback):",
        "error_model_not_found": "🚨 خطأ: ملف الموديل `best_model_xxl.pth` غير موجود! يرجى تحميله أولاً.",
        "loading_model": "⏳ جارٍ تحميل نموذج الذكاء الاصطناعي (XXL)... يرجى الانتظار..."
    },
    "en": {
        "page_title": "AI ASAG System",
        "sidebar_title": "🎓 ASAG System",
        "sidebar_info": """
        **Automated Short Answer Grading System**
        
        Powered by:
        - **DeBERTa-v3-Large** (Fine-tuned).
        - **Hybrid Feedback Engine**.
        
        Developed by: **Project Team**
        """,
        "main_title": "🧙‍♂️ AI Grader",
        "question_label": "✍️ Question Text:",
        "question_placeholder": "Enter the question here...",
        "model_answer_label": "🔑 Model Answer:",
        "model_answer_placeholder": "The correct answer...",
        "student_answer_label": "👨‍🎓 Student Answer:",
        "student_answer_placeholder": "Answer to be graded...",
        "analyze_btn": "🚀 Analyze & Grade",
        "warning_fill_fields": "⚠️ Please fill in all fields first!",
        "progress_analyzing": "Analyzing semantics...",
        "progress_measuring": "Measuring similarity...",
        "progress_done": "Done!",
        "final_score": "🏆 Final Score: **{total:.2f} / 5.0**",
        "metric_c1": "Content Accuracy (C1)",
        "metric_c2": "Logical Flow (C2)",
        "metric_c3": "Language Quality (C3)",
        "details_title": "### 📊 Grading Details:",
        "caption_c1": "Content Accuracy (Scientific)",
        "caption_c2": "Logic & Flow",
        "feedback_title": "### 💬 AI Feedback:",
        "error_model_not_found": "🚨 Error: Model file `best_model_xxl.pth` not found! Please download it first.",
        "loading_model": "⏳ Loading AI Model (XXL)... Please wait..."
    }
}
