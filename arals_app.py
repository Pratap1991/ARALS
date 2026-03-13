"""
ARALS v4 — Agentic RAG-based Adaptive Learning System
======================================================
Research Pilot Version

CHANGES FROM V3:
- Chapters renumbered: Ch2→1, Ch3→2, Ch4→3, Ch5→4 (Ch1 of book ignored)
- No "AI will teach" language — neutral framing
- Doubt chat appears AFTER EACH lesson card (not at the end of all lessons)
- Removed all TEMSMET references
"""

import os, csv, time, json, datetime
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import gspread
from google.oauth2.service_account import Credentials

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ─── CONFIG ───────────────────────────────────────────────────────────────────
load_dotenv()
openai_key   = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY")
SHEET_ID     = os.getenv("SHEET_ID") or st.secrets.get("SHEET_ID")
FAISS_PATH   = "faiss_index"
PDF_PATH     = "pythonlearn.pdf"

# ─── GOOGLE SHEETS CONNECTION ─────────────────────────────────────────────────
@st.cache_resource
def get_gsheet():
    try:
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
        creds_dict = dict(st.secrets["gcp_service_account"])
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        client = gspread.authorize(creds)
        return client.open_by_key(SHEET_ID)
    except Exception as e:
        st.warning(f"Google Sheets not connected: {e}")
        return None

def ensure_headers(worksheet, headers):
    try:
        existing = worksheet.get_all_values()
        if not existing:
            worksheet.append_row(headers)
    except:
        pass

# ─── CHAPTER METADATA (Book Ch2→Our Ch1, Ch3→Ch2, Ch4→Ch3, Ch5→Ch4) ──────────
CHAPTERS = {
    1: {
        "book_chapter": 2,
        "name": "Variables, Expressions and Statements",
        "topics": ["variables", "data types", "modulus operator", "string operations",
                   "input()", "comments", "keywords", "expressions", "statements"]
    },
    2: {
        "book_chapter": 3,
        "name": "Conditional Execution",
        "topics": ["boolean expressions", "if else elif", "logical operators and or not",
                   "try except", "chained conditionals", "nested conditionals"]
    },
    3: {
        "book_chapter": 4,
        "name": "Functions",
        "topics": ["def keyword", "function calls", "parameters arguments",
                   "return value", "built-in functions", "int() float() str()", "void functions"]
    },
    4: {
        "book_chapter": 5,
        "name": "Iteration — Loops",
        "topics": ["while loop", "for loop", "break", "continue",
                   "range()", "counting loops", "infinite loops", "iteration"]
    },
}

# ─── PRE-TEST: 8 MCQs — 2 per chapter ────────────────────────────────────────
PRETEST_QUESTIONS = [
    # Our Ch1 (book Ch2) — Variables
    {"chapter": 1, "q": "Which of the following is a valid Python variable name?",
     "options": ["2name", "my-var", "my_var", "class"], "answer": 2},
    {"chapter": 1, "q": "What is the result of 7 % 3 in Python?",
     "options": ["2", "1", "3", "0"], "answer": 1},
    # Our Ch2 (book Ch3) — Conditionals
    {"chapter": 2, "q": "What is the purpose of the 'try' and 'except' block in Python?",
     "options": ["Define a function", "Create a loop", "Catch errors without crashing", "Import a module"],
     "answer": 2},
    {"chapter": 2, "q": "Which correctly checks if x is greater than 5 AND less than 10?",
     "options": ["if x > 5 or x < 10:", "if x > 5 and x < 10:", "if x > 5 not x < 10:", "if x between 5 and 10:"],
     "answer": 1},
    # Our Ch3 (book Ch4) — Functions
    {"chapter": 3, "q": "What keyword is used to define a new function in Python?",
     "options": ["function", "fun", "define", "def"], "answer": 3},
    {"chapter": 3, "q": "What does int('42') return in Python?",
     "options": ["Error", "The integer 42", "The string '42'", "4.2"], "answer": 1},
    # Our Ch4 (book Ch5) — Loops
    {"chapter": 4, "q": "Which keyword skips the current iteration and moves to the next?",
     "options": ["break", "pass", "continue", "skip"], "answer": 2},
    {"chapter": 4, "q": "What does the following print?\n\nfor i in [1, 2, 3]:\n    print(i)",
     "options": ["1 2 3 on one line", "1, 2, 3", "Each number on a new line", "Nothing"], "answer": 2},
]

# ─── POST-TEST: Same concepts, different wording ──────────────────────────────
POSTTEST_QUESTIONS = [
    # Our Ch1
    {"chapter": 1, "q": "Which variable name would cause a SyntaxError in Python?",
     "options": ["total_count", "score1", "class", "_value"], "answer": 2},
    {"chapter": 1, "q": "What does the modulus operator (%) return in Python?",
     "options": ["The quotient", "The remainder after division", "The percentage", "The absolute value"],
     "answer": 1},
    # Our Ch2
    {"chapter": 2, "q": "What is the role of the 'except' block in a try/except statement?",
     "options": ["Always runs", "Defines a function", "Runs only when an error occurs", "Stops the program"],
     "answer": 2},
    {"chapter": 2, "q": "Which logical operator returns True only when BOTH conditions are True?",
     "options": ["or", "not", "and", "xor"], "answer": 2},
    # Our Ch3
    {"chapter": 3, "q": "How do you begin writing a function named 'calculate' in Python?",
     "options": ["function calculate():", "def calculate():", "define calculate():", "fun calculate():"],
     "answer": 1},
    {"chapter": 3, "q": "What is the output of float('3') in Python?",
     "options": ["'3'", "3", "3.0", "Error"], "answer": 2},
    # Our Ch4
    {"chapter": 4, "q": "Which statement immediately exits a loop regardless of its condition?",
     "options": ["continue", "pass", "exit", "break"], "answer": 3},
    {"chapter": 4, "q": "How many times does the loop body execute?\n\ni = 0\nwhile i < 4:\n    i = i + 1",
     "options": ["3", "4", "5", "Infinite"], "answer": 1},
]

# ─── PROFILER AGENT ───────────────────────────────────────────────────────────
class ProfilerAgent:
    def __init__(self, learner_id):
        self.learner_id        = learner_id
        self.pretest_score     = 0.0
        self.posttest_score    = 0.0
        self.interaction_count = 0
        self.total_rt          = 0.0
        self.session_start     = datetime.datetime.now().isoformat()
        self.level             = "Beginner"
        self.weak_chapters     = []
        self.wrong_answers     = []

    def set_pretest_score(self, score, total, answers, questions):
        pct = (score / total) * 100
        self.pretest_score = round(pct, 1)
        self.level = "Beginner" if pct <= 40 else ("Intermediate" if pct <= 70 else "Advanced")
        weak = set()
        for i, q in enumerate(questions):
            if answers.get(i) != q["options"][q["answer"]]:
                weak.add(q["chapter"])
        self.weak_chapters = sorted(list(weak))

    def log_interaction(self, rt):
        self.interaction_count += 1
        self.total_rt += rt

    def avg_rt(self):
        return round(self.total_rt / self.interaction_count, 2) if self.interaction_count else 0

    def to_dict(self):
        return {
            "learner_id": self.learner_id, "level": self.level,
            "pretest_score": self.pretest_score, "posttest_score": self.posttest_score,
            "weak_chapters": self.weak_chapters,
            "interaction_count": self.interaction_count,
            "avg_response_time": self.avg_rt(),
            "session_start": self.session_start
        }

# ─── RAG CORE ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="📚 Loading knowledge base... please wait")
def load_or_build_vectorstore():
    embeddings = OpenAIEmbeddings(openai_api_key=openai_key)
    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    if not os.path.exists(PDF_PATH):
        st.error("pythonlearn.pdf not found in ARALS folder. Please add it and restart.")
        st.stop()
    reader = PdfReader(PDF_PATH)
    text = "".join(p.extract_text() or "" for p in reader.pages)
    splitter = CharacterTextSplitter(separator="\n", chunk_size=500, chunk_overlap=50)
    docs = [Document(page_content=d) for d in splitter.split_text(text)]
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(FAISS_PATH)
    return vs

def retrieve_context(vs, query, k=5):
    docs = vs.as_retriever(search_kwargs={"k": k}).invoke(query)
    return "\n\n".join(d.page_content for d in docs)

# ─── LESSON CARD GENERATOR ────────────────────────────────────────────────────
def generate_lesson_card(llm, vs, chapter_num, level):
    ch = CHAPTERS[chapter_num]
    query = f"chapter {ch['book_chapter']} {ch['name']} " + " ".join(ch['topics'])
    context = retrieve_context(vs, query, k=6)

    level_style = {
        "Beginner":     "Use very simple language. Give a real-life analogy first. Avoid jargon.",
        "Intermediate": "Use clear language with practical code. Mention one common mistake.",
        "Advanced":     "Be concise. Focus on nuances, edge cases, and Pythonic best practices."
    }

    prompt = f"""You are an expert Python instructor. Create a structured lesson for the following topic.

LEARNER LEVEL: {level}
STYLE INSTRUCTION: {level_style[level]}
CHAPTER: Chapter {chapter_num} — {ch['name']}

Structure your response EXACTLY as shown below. Do not add extra sections.

📌 TOPIC:
[One sentence — what this chapter is about]

📖 EXPLANATION:
[2–3 paragraphs at the learner's level. Use a simple analogy if Beginner.]

💻 CODE EXAMPLE:
[A short, well-commented Python code example directly from this chapter's content]

🔑 KEY POINT:
[One memorable sentence the learner must take away]

Use ONLY information from the context below:
{context}"""

    return llm.invoke([HumanMessage(content=prompt)]).content

# ─── PER-CHAPTER CHAT RESPONSE ────────────────────────────────────────────────
def get_chat_answer(llm, vs, level, chapter_num, question):
    ch = CHAPTERS[chapter_num]
    # Build a focused query combining the question + chapter context
    query = f"{ch['name']} {question}"
    context = retrieve_context(vs, query, k=4)

    level_style = {
        "Beginner":     "Use simple language, give a short analogy, then a brief code example. Be encouraging.",
        "Intermediate": "Give a clear explanation with code. Mention one common mistake.",
        "Advanced":     "Be concise. Focus on edge cases and best practices. End with a follow-up question."
    }

    system = SystemMessage(content=(
        f"You are an expert Python instructor. The learner's level is {level}. "
        f"{level_style[level]}\n"
        f"Answer ONLY questions related to this chapter: '{ch['name']}'. "
        f"If asked something outside this chapter, politely say: "
        f"'That topic is beyond this chapter — let's stay focused on {ch['name']} for now.'\n\n"
        f"Use ONLY the following context to answer:\n\nCONTEXT:\n{context}"
    ))
    return llm.invoke([system, HumanMessage(content=question)]).content

# ─── LOGGING — Google Sheets ──────────────────────────────────────────────────
def log_interaction(learner_id, level, chapter, question, rt, answer_len):
    try:
        sheet = get_gsheet()
        if sheet:
            ws = sheet.worksheet("session_log")
            headers = ["timestamp","learner_id","level","chapter",
                       "question_preview","response_time_sec","answer_length"]
            ensure_headers(ws, headers)
            ws.append_row([
                datetime.datetime.now().isoformat(),
                learner_id, level, chapter,
                question[:80].replace("\n"," "),
                round(rt, 2), answer_len
            ])
    except Exception as e:
        pass  # fail silently — never crash the app due to logging

def save_profile(p):
    try:
        # Save profile as a row in satisfaction_log sheet (updated on each interaction)
        pass  # profiles tracked via satisfaction log on session end
    except:
        pass

def save_satisfaction(p, s1, s2, s3):
    try:
        sheet = get_gsheet()
        if sheet:
            ws = sheet.worksheet("satisfaction_log")
            headers = ["timestamp","learner_id","level","pretest","posttest","gain",
                       "weak_chapters","interactions","avg_rt",
                       "sat_helpful","sat_adapt","sat_reuse","sat_avg"]
            ensure_headers(ws, headers)
            gain = round(p.posttest_score - p.pretest_score, 1)
            weak_str = ", ".join([f"Ch{c}" for c in p.weak_chapters])
            ws.append_row([
                datetime.datetime.now().isoformat(),
                p.learner_id, p.level,
                p.pretest_score, p.posttest_score, gain,
                weak_str, p.interaction_count, p.avg_rt(),
                s1, s2, s3, round((s1+s2+s3)/3, 2)
            ])
    except Exception as e:
        st.error(f"Could not save to Google Sheets: {e}")

# ─── QUIZ RENDERER ────────────────────────────────────────────────────────────
def run_quiz(questions, key_prefix):
    answers = {}
    for i, q in enumerate(questions):
        ch_name = CHAPTERS[q["chapter"]]["name"]
        st.markdown(f"**Q{i+1}.** &nbsp; `Chapter {q['chapter']}: {ch_name}`")
        st.markdown(f"**{q['q']}**")
        answers[i] = st.radio("", options=q["options"],
                               key=f"{key_prefix}_q{i}", index=None,
                               label_visibility="collapsed")
        st.markdown("---")
    return answers

def score_quiz(questions, answers):
    return sum(1 for i, q in enumerate(questions)
               if answers.get(i) == q["options"][q["answer"]])

# ─── APP SETUP ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="ARALS", layout="wide", page_icon="🎓")

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=80)
    st.title("ARALS")
    st.caption("Adaptive Learning System")
    st.divider()
    learner_id = st.text_input("Enter your Learner ID:", placeholder="e.g. L001")
    st.divider()
    st.markdown("**📘 Course:** Python for Everybody")
    for num, ch in CHAPTERS.items():
        st.markdown(f"&nbsp;&nbsp;• Ch {num}: {ch['name']}", unsafe_allow_html=True)
    st.divider()
    st.caption("📌 Research Pilot\nPratap Nayadkar | PhD Research")

# Session state init
defaults = {
    "stage": "login",
    "profiler": None,
    "vectorstore": None,
    "llm": None,
    "lesson_index": 0,       # which weak chapter we're currently on
    "chapter_chat": {},      # {chapter_num: [{"role":..,"content":..}]}
    "chapter_q_count": {},   # {chapter_num: int} — questions asked per chapter
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 0 — LOGIN
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.stage == "login":
    st.title("🎓 Welcome to ARALS")
    st.markdown("**ARALS** is an adaptive learning system for Python programming.")
    st.markdown("**📘 Course:** *Python for Everybody* — Chapters 1 to 4")

    st.markdown("**Chapters covered:**")
    cols = st.columns(2)
    for i, (num, ch) in enumerate(CHAPTERS.items()):
        cols[i % 2].markdown(f"**Ch {num}:** {ch['name']}")

    st.divider()
    st.markdown("""
**How your session works:**

| Step | Activity |
|------|----------|
| 1️⃣ Pre-Test | 8 MCQs — 2 per chapter — to assess your current level |
| 2️⃣ Study Lessons | Structured lesson for each chapter you need to review |
| 3️⃣ Chapter Q&A | Ask questions on each chapter right after its lesson |
| 4️⃣ Post-Test | Same 8 concepts, different wording — measures your learning |
| 5️⃣ Survey | 3 quick feedback questions |
""")
    st.info("⏱ Estimated time: 30–40 minutes")

    if learner_id:
        if st.button("🚀 Start My Session", type="primary", use_container_width=True):
            st.session_state.profiler = ProfilerAgent(learner_id)
            st.session_state.llm = ChatOpenAI(
                openai_api_key=openai_key, model="gpt-4o-mini", temperature=0.3)
            st.session_state.vectorstore = load_or_build_vectorstore()
            st.session_state.stage = "pretest"
            st.rerun()
    else:
        st.warning("👈 Enter your Learner ID in the sidebar to begin.")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — PRE-TEST
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "pretest":
    st.title("📝 Pre-Test — Python Knowledge Assessment")
    st.info(
        "This test has **8 questions** — 2 from each chapter. "
        "Answer honestly — your score determines your learning path. "
        "There are no penalties for wrong answers."
    )
    with st.expander("📚 Chapters in this test"):
        for num, ch in CHAPTERS.items():
            st.markdown(f"**Chapter {num}:** {ch['name']} — *2 questions*")
    st.divider()

    answers = run_quiz(PRETEST_QUESTIONS, "pre")

    if st.button("Submit Pre-Test ✅", type="primary", use_container_width=True):
        if None in answers.values():
            st.warning("⚠️ Please answer all 8 questions before submitting.")
        else:
            score = score_quiz(PRETEST_QUESTIONS, answers)
            p = st.session_state.profiler
            p.set_pretest_score(score, len(PRETEST_QUESTIONS), answers, PRETEST_QUESTIONS)
            save_profile(p)

            st.success(
                f"✅ Pre-test complete! Score: **{score}/8 ({p.pretest_score}%)** "
                f"→ Your level: **{p.level}**"
            )

            if p.weak_chapters:
                weak_names = [f"Ch {c}: {CHAPTERS[c]['name']}" for c in p.weak_chapters]
                st.info(f"📌 Chapters to review: **{', '.join(weak_names)}**")
            else:
                st.success("🌟 Excellent! You scored perfectly. Proceeding to Q&A.")

            time.sleep(2)
            st.session_state.lesson_index = 0
            # Initialize chat tracking for each weak chapter
            for ch_num in (p.weak_chapters or list(CHAPTERS.keys())):
                st.session_state.chapter_chat[ch_num] = []
                st.session_state.chapter_q_count[ch_num] = 0
            st.session_state.stage = "lesson_and_chat"
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — LESSON + PER-CHAPTER CHAT (combined, one chapter at a time)
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "lesson_and_chat":
    p = st.session_state.profiler
    llm = st.session_state.llm
    vs = st.session_state.vectorstore

    # Determine chapters to go through
    chapters_to_cover = p.weak_chapters if p.weak_chapters else list(CHAPTERS.keys())
    idx = st.session_state.lesson_index

    # All chapters done → go to post-test
    if idx >= len(chapters_to_cover):
        st.session_state.stage = "posttest"
        st.rerun()

    current_ch = chapters_to_cover[idx]
    ch_info = CHAPTERS[current_ch]
    q_count = st.session_state.chapter_q_count.get(current_ch, 0)

    # Progress indicator
    st.progress((idx) / len(chapters_to_cover),
                text=f"Chapter {idx+1} of {len(chapters_to_cover)}: {ch_info['name']}")
    st.title(f"📖 Chapter {current_ch}: {ch_info['name']}")
    st.caption(f"Your level: **{p.level}**")
    st.divider()

    # ── LESSON CARD ──────────────────────────────────────────────────────────
    lesson_key = f"lesson_ch{current_ch}"
    if lesson_key not in st.session_state:
        with st.spinner(f"Preparing lesson for '{ch_info['name']}'..."):
            lesson = generate_lesson_card(llm, vs, current_ch, p.level)
            st.session_state[lesson_key] = lesson

    with st.container(border=True):
        st.markdown(st.session_state[lesson_key])

    st.divider()

    # ── CHAT SECTION ─────────────────────────────────────────────────────────
    st.subheader("❓ Any doubts on this chapter?")

    # Suggested questions
    with st.expander("💡 Not sure what to ask? Click here for suggestions", expanded=False):
        st.markdown(f"**Suggested questions for this chapter:**")
        for topic in ch_info['topics'][:4]:
            st.markdown(f"- *What is {topic} in Python?*")
            st.markdown(f"- *Give me an example of {topic}*")

    # Show chat history for this chapter
    chat_history = st.session_state.chapter_chat.get(current_ch, [])
    for msg in chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Inline input — stays in position above Continue button ───────────────
    col_input, col_send = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            label="doubt_input",
            placeholder=f"Type your doubt about '{ch_info['name']}' here... (optional)",
            label_visibility="collapsed",
            key=f"doubt_input_ch{current_ch}"
        )
    with col_send:
        send_clicked = st.button("Ask ➤", use_container_width=True,
                                  key=f"send_btn_ch{current_ch}")

    if send_clicked and user_input.strip():
        chat_history.append({"role": "user", "content": user_input.strip()})
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                t0 = time.time()
                answer = get_chat_answer(llm, vs, p.level, current_ch, user_input.strip())
                rt = time.time() - t0
            st.markdown(answer)
            st.caption(f"⚡ {rt:.1f}s | 🎯 {p.level}")

        chat_history.append({"role": "assistant", "content": answer})
        st.session_state.chapter_chat[current_ch] = chat_history
        st.session_state.chapter_q_count[current_ch] = q_count + 1
        p.log_interaction(rt)
        log_interaction(p.learner_id, p.level, current_ch,
                        user_input.strip(), rt, len(answer))
        st.rerun()

        chat_history.append({"role": "assistant", "content": answer})
        st.session_state.chapter_chat[current_ch] = chat_history
        st.session_state.chapter_q_count[current_ch] = q_count + 1
        p.log_interaction(rt)
        log_interaction(p.learner_id, p.level, current_ch,
                        user_input.strip(), rt, len(answer))
        st.rerun()

    # ── NAVIGATION — always below chat ───────────────────────────────────────
    st.divider()
    q_count_now = st.session_state.chapter_q_count.get(current_ch, 0)
    is_last = (idx == len(chapters_to_cover) - 1)

    if q_count_now > 0:
        st.caption(f"✅ You've asked {q_count_now} question(s) on this chapter.")

    next_label = "Proceed to Post-Test 📝" if is_last else \
                 f"Continue to Chapter {chapters_to_cover[idx+1]}: {CHAPTERS[chapters_to_cover[idx+1]]['name']} →"

    if st.button(next_label, type="primary", use_container_width=True):
        st.session_state.lesson_index += 1
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — POST-TEST
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "posttest":
    st.title("📝 Post-Test")
    st.info(
        "This test covers the **same 8 concepts** as the Pre-Test but with **different wording**. "
        "Your improvement reflects what you learned during this session."
    )
    with st.expander("📚 Chapters in this test"):
        for num, ch in CHAPTERS.items():
            st.markdown(f"**Chapter {num}:** {ch['name']} — *2 questions*")
    st.divider()

    answers = run_quiz(POSTTEST_QUESTIONS, "post")

    if st.button("Submit Post-Test ✅", type="primary", use_container_width=True):
        if None in answers.values():
            st.warning("⚠️ Please answer all 8 questions.")
        else:
            p = st.session_state.profiler
            score = score_quiz(POSTTEST_QUESTIONS, answers)
            p.posttest_score = round((score / len(POSTTEST_QUESTIONS)) * 100, 1)
            save_profile(p)
            st.session_state.stage = "done"
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — RESULTS + SATISFACTION SURVEY
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.stage == "done":
    p = st.session_state.profiler
    gain = round(p.posttest_score - p.pretest_score, 1)

    st.title("🎉 Session Complete!")
    st.balloons()

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Pre-Test Score",    f"{p.pretest_score}%")
    with col2: st.metric("Post-Test Score",   f"{p.posttest_score}%", delta=f"{gain:+.1f}%")
    with col3: st.metric("Questions Asked",   p.interaction_count)
    with col4: st.metric("Avg Response Time", f"{p.avg_rt()}s")

    if p.weak_chapters:
        st.markdown("**📚 Chapters covered in your session:**")
        for c in p.weak_chapters:
            st.markdown(f"  ✅ Chapter {c}: {CHAPTERS[c]['name']}")

    st.divider()

    if gain >= 30:
        st.success(f"🚀 Outstanding! You improved by **{gain}%**.")
    elif gain >= 10:
        st.success(f"📈 Well done! You improved by **{gain}%**.")
    elif gain > 0:
        st.info(f"📊 You improved by **{gain}%**. Good progress!")
    else:
        st.warning("📊 Score unchanged — this is still valid research data. Thank you!")

    st.divider()
    st.subheader("📊 Quick Satisfaction Survey")
    st.markdown("*Your honest feedback helps improve this research.*")

    s1 = st.slider("How helpful was the learning content? (1=Not helpful → 5=Very helpful)", 1, 5, 3)
    s2 = st.slider("How well did the lessons match your level? (1=Poor → 5=Excellent)", 1, 5, 3)
    s3 = st.slider("Would you use this system again for learning? (1=No → 5=Definitely)", 1, 5, 3)

    if st.button("Submit & Finish 🙏", type="primary", use_container_width=True):
        save_satisfaction(p, s1, s2, s3)
        st.success("✅ All done! Thank you for participating. Your data has been saved.")
        st.info("You may now close this window.")
