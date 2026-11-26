
import os
import json
import time
from io import BytesIO
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
from google import genai

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

load_dotenv()

st.set_page_config(
    page_title="AI Content Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "gemini-3.5-flash-lite"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

CONTENT_FILE = DATA_DIR / "content_library.json"
PROMPT_FILE = DATA_DIR / "saved_prompts.json"
ACTIVITY_FILE = DATA_DIR / "activity_history.json"


# =====================================================
# DATA STORAGE
# =====================================================

def load_json(file_path, default):
    try:
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)
    except (json.JSONDecodeError, OSError):
        pass
    return default


def save_json(file_path, data):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


if "content_library" not in st.session_state:
    st.session_state.content_library = load_json(CONTENT_FILE, [])

if "saved_prompts" not in st.session_state:
    st.session_state.saved_prompts = load_json(PROMPT_FILE, [])

if "history" not in st.session_state:
    st.session_state.history = load_json(ACTIVITY_FILE, [])

if "chat" not in st.session_state:
    st.session_state.chat = []


def save_activity(feature, details):
    activity = {
        "Feature": feature,
        "Details": details,
        "Time": datetime.now().strftime("%d-%m-%Y %I:%M %p")
    }

    st.session_state.history.append(activity)
    save_json(ACTIVITY_FILE, st.session_state.history)


def save_content(title, content_type, content):
    item = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "title": title,
        "type": content_type,
        "content": content,
        "date": datetime.now().strftime("%d-%m-%Y %I:%M %p")
    }

    st.session_state.content_library.insert(0, item)
    save_json(CONTENT_FILE, st.session_state.content_library)


def save_prompt(title, prompt):
    item = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "title": title,
        "prompt": prompt,
        "date": datetime.now().strftime("%d-%m-%Y %I:%M %p")
    }

    st.session_state.saved_prompts.insert(0, item)
    save_json(PROMPT_FILE, st.session_state.saved_prompts)


# =====================================================
# PDF EXPORT
# =====================================================

def create_pdf(title, content):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#4936A8"),
        spaceAfter=20
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["BodyText"],
        leading=16,
        spaceAfter=10
    )

    story = [
        Paragraph(title, title_style),
        Spacer(1, 10)
    ]

    for line in content.splitlines():
        safe_line = (
            line.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        if safe_line.strip():
            story.append(Paragraph(safe_line, body_style))
        else:
            story.append(Spacer(1, 8))

    document.build(story)
    buffer.seek(0)

    return buffer.getvalue()


def show_downloads(content, filename, title):
    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇️ Download TXT",
            content,
            file_name=filename + ".txt",
            mime="text/plain",
            use_container_width=True
        )

    with col2:
        try:
            pdf_data = create_pdf(title, content)

            st.download_button(
                "📄 Download PDF",
                pdf_data,
                file_name=filename + ".pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.warning(f"PDF creation failed: {e}")


# =====================================================
# GEMINI CONNECTION
# =====================================================

@st.cache_resource
def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


client = get_gemini_client()


def ask_gemini(prompt):
    if client is None:
        raise ValueError(
            "Gemini API key not found. Please check your .env file."
        )

    last_error = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response.text

        except Exception as e:
            last_error = e
            error_text = str(e).upper()

            temporary_error = any(
                code in error_text
                for code in [
                    "503",
                    "429",
                    "UNAVAILABLE",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL"
                ]
            )

            if temporary_error and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue

            raise last_error

    raise last_error


# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #080b16, #101329 55%, #0b1020);
    color: #f4f4f8;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101426, #0a0e1b);
    border-right: 1px solid #252b45;
}

[data-testid="stSidebar"] h1 {
    color: white;
}

[data-testid="stSidebar"] p {
    color: #aab2ca;
}

h1, h2, h3 {
    color: white !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #c4cbe0;
}

.stTextInput input, .stTextArea textarea {
    background: #151b30 !important;
    color: white !important;
    border: 1px solid #303957 !important;
    border-radius: 10px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #151b30;
    border: 1px solid #303957;
    border-radius: 10px;
    color: white;
}

.stButton > button {
    background: linear-gradient(90deg, #7657f6, #3987ff);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6241e5, #2371ee);
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #1c2540;
    color: #c9d7ff;
    border: 1px solid #5265a0;
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #171e35, #11172a);
    border: 1px solid #303957;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #aab5d2;
}

[data-testid="stMetricValue"] {
    color: white;
}

.hero {
    background: linear-gradient(120deg, #20204a, #152c50, #192044);
    border: 1px solid #454c87;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 30px;
    margin-bottom: 8px;
}

.hero p {
    color: #c5c9ed;
}

.info-card {
    background: #151c31;
    border-left: 4px solid #8268ff;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
}

.library-card {
    background: linear-gradient(145deg, #171e35, #101629);
    border: 1px solid #303957;
    border-radius: 13px;
    padding: 18px;
    margin-bottom: 12px;
}

hr {
    border-color: #303957;
}

footer, #MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

pages = [
    "Content Generator",
    "Prompt Engineering",
    "Text Summarizer",
    "Sentiment Analysis",
    "AI Chatbot",
    "Image Prompt Generator",
    "Analytics Dashboard",
    "Content Library",
    "Saved Prompts",
    "User Guide"
]

st.sidebar.markdown("""
<div style="text-align:center; padding:15px 5px;">
    <div style="font-size:42px;">✨</div>
    <h1 style="font-size:23px; margin:0;">AI CONTENT STUDIO</h1>
    <p style="font-size:12px;">Intelligent Content Workspace</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.radio("WORKSPACE", pages)

st.sidebar.divider()

if client:
    st.sidebar.success("● Gemini AI Connected")
else:
    st.sidebar.error("● Gemini API Key Not Found")

st.sidebar.caption("AI Content Studio | Internship Capstone")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>✨ AI-Powered Content Generation Platform</h1>
    <p>
        Your intelligent workspace to create, improve, summarize
        and analyze content using Artificial Intelligence.
    </p>
    <p>
        Generate &nbsp; • &nbsp; Engineer Prompts &nbsp; • &nbsp;
        Summarize &nbsp; • &nbsp; Analyze &nbsp; • &nbsp; Chat
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 1. CONTENT GENERATOR
# =====================================================

if page == "Content Generator":

    st.header("📝 AI Content Generator")
    st.write("Create original content for different audiences and platforms.")

    topic = st.text_input(
        "Content Topic",
        placeholder="Benefits of Artificial Intelligence"
    )

    col1, col2 = st.columns(2)

    with col1:
        audience = st.selectbox(
            "Target Audience",
            ["Students", "Professionals", "Beginners",
             "Customers", "General audience"]
        )

        tone = st.selectbox(
            "Writing Tone",
            ["Professional", "Friendly", "Creative",
             "Informative", "Persuasive"]
        )

    with col2:
        platform = st.selectbox(
            "Content Format",
            ["Blog", "Instagram", "Email", "General"]
        )

        purpose = st.text_input(
            "Main Purpose",
            placeholder="Explain how AI helps students"
        )

    if st.button("✨ Generate Content", type="primary"):

        if topic.strip() and purpose.strip():

            prompt = f"""
            Act as an expert content writer.
            Create original content about: {topic}
            Target audience: {audience}
            Writing tone: {tone}
            Content format: {platform}
            Main purpose: {purpose}

            Use clear language, meaningful examples and suitable headings.
            Avoid repetition and unsupported facts.
            """

            with st.spinner("Gemini is generating your content..."):
                try:
                    result = ask_gemini(prompt)

                    st.session_state.generated_content = result

                    save_content(topic, "Generated Content", result)
                    save_activity("Content Generator", topic)

                    st.success("Content generated and saved to your library!")

                except Exception as e:
                    st.error(f"Content generation failed: {e}")

        else:
            st.warning("Please enter both topic and purpose.")

    if "generated_content" in st.session_state:

        st.divider()
        st.subheader("📄 Generated Content")

        st.text_area(
            "Your AI-generated draft",
            st.session_state.generated_content,
            height=300
        )

        show_downloads(
            st.session_state.generated_content,
            "generated_content",
            "Generated Content"
        )


# =====================================================
# 2. PROMPT ENGINEERING
# =====================================================

elif page == "Prompt Engineering":

    st.header("🎯 Prompt Engineering Studio")
    st.write("Build structured prompts and improve them using Gemini.")

    role = st.text_input("AI Role", "You are an expert AI tutor")
    task = st.text_input("Task", "Explain Artificial Intelligence")

    context = st.text_area(
        "Context",
        "Explain to college students with simple examples."
    )

    col1, col2 = st.columns(2)

    with col1:
        output_format = st.selectbox(
            "Expected Output",
            ["Bullet points", "Paragraphs",
             "Step-by-step guide", "Table"]
        )

    with col2:
        tone = st.selectbox(
            "Tone",
            ["Simple", "Professional", "Friendly", "Creative"]
        )

    if st.button("🎯 Build My Prompt", type="primary"):

        prompt = f"""
ROLE: {role}
TASK: {task}
CONTEXT: {context}
TONE: {tone}
OUTPUT FORMAT: {output_format}
INSTRUCTIONS: Be clear, accurate and relevant.
"""

        st.session_state.built_prompt = prompt
        save_activity("Prompt Engineering", task)

    if "built_prompt" in st.session_state:

        st.subheader("Structured Prompt")
        st.code(st.session_state.built_prompt)

        prompt_title = st.text_input(
            "Name this prompt",
            value=task,
            key="prompt_title"
        )

        if st.button("💾 Save This Prompt"):
            if prompt_title.strip():
                save_prompt(prompt_title, st.session_state.built_prompt)
                st.success("Prompt saved successfully!")
            else:
                st.warning("Enter a name for your prompt.")

        if st.button("✨ Improve with Gemini"):

            with st.spinner("Improving your prompt..."):
                try:
                    improved = ask_gemini(
                        "Improve this prompt. Make it clearer and more effective "
                        "while preserving its goal:\n\n"
                        + st.session_state.built_prompt
                    )

                    st.session_state.improved_prompt = improved
                    save_activity("Prompt Improvement", task)

                except Exception as e:
                    st.error(f"Prompt improvement failed: {e}")

    if "improved_prompt" in st.session_state:

        st.subheader("🚀 AI-Improved Prompt")
        st.code(st.session_state.improved_prompt)

        show_downloads(
            st.session_state.improved_prompt,
            "improved_prompt",
            "Improved Prompt"
        )


# =====================================================
# 3. TEXT SUMMARIZER
# =====================================================

elif page == "Text Summarizer":

    st.header("📄 AI Text Summarizer")
    st.write("Convert long text into clear and meaningful summaries.")

    input_text = st.text_area(
        "Paste your text here",
        height=250
    )

    length = st.selectbox(
        "Summary Length",
        ["Short", "Medium", "Detailed"]
    )

    if st.button("📄 Summarize Text", type="primary"):

        if input_text.strip():

            prompt = f"""
            Summarize the following text.
            Summary length: {length}

            Preserve the main ideas.
            Use simple language.
            Do not introduce information absent from the original.

            Text:
            {input_text}
            """

            with st.spinner("Creating your summary..."):
                try:
                    summary = ask_gemini(prompt)

                    st.session_state.summary = summary

                    save_content(
                        "Text Summary",
                        "Summary",
                        summary
                    )

                    save_activity(
                        "Text Summarizer",
                        f"{len(input_text.split())} input words"
                    )

                    st.success("Summary created and saved!")

                except Exception as e:
                    st.error(f"Summarization failed: {e}")

        else:
            st.warning("Please enter some text.")

    if "summary" in st.session_state:

        st.subheader("✨ AI Summary")
        st.write(st.session_state.summary)

        show_downloads(
            st.session_state.summary,
            "summary",
            "Text Summary"
        )


# =====================================================
# 4. SENTIMENT ANALYSIS
# =====================================================

elif page == "Sentiment Analysis":

    st.header("😊 Sentiment Analysis")
    st.write("Analyze the emotional tone of reviews and feedback.")

    review = st.text_area(
        "Enter Review or Feedback",
        placeholder="The service was excellent and helpful.",
        height=150
    )

    if st.button("📊 Analyze Sentiment", type="primary"):

        if review.strip():

            analyzer = SentimentIntensityAnalyzer()
            scores = analyzer.polarity_scores(review)
            compound = scores["compound"]

            if compound >= 0.05:
                result = "Positive"
            elif compound <= -0.05:
                result = "Negative"
            else:
                result = "Neutral"

            st.session_state.sentiment_result = {
                "result": result,
                "scores": scores
            }

            save_activity("Sentiment Analysis", result)

        else:
            st.warning("Please enter some text.")

    if "sentiment_result" in st.session_state:

        data = st.session_state.sentiment_result
        scores = data["scores"]

        st.subheader(f"Result: {data['result']}")

        c1, c2, c3 = st.columns(3)

        c1.metric("Positive", f"{scores['pos']:.2f}")
        c2.metric("Neutral", f"{scores['neu']:.2f}")
        c3.metric("Negative", f"{scores['neg']:.2f}")

        st.metric("Compound Score", f"{scores['compound']:.3f}")

        chart_data = pd.DataFrame({
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Score": [
                scores["pos"],
                scores["neu"],
                scores["neg"]
            ]
        })

        fig = px.bar(
            chart_data,
            x="Sentiment",
            y="Score",
            title="Sentiment Score Distribution",
            color="Sentiment",
            color_discrete_sequence=["#8b73ff", "#438cff", "#ed6b91"]
        )

        fig.update_layout(
            paper_bgcolor="#11172a",
            plot_bgcolor="#11172a",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption("VADER scores are linguistic sentiment estimates, not probabilities.")


# =====================================================
# 5. AI CHATBOT
# =====================================================

elif page == "AI Chatbot":

    st.header("💬 Gemini AI Chatbot")
    st.write("Ask questions about AI, prompt engineering and this platform.")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat = []
        st.rerun()

    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask Gemini anything...")

    if question:

        st.session_state.chat.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        conversation = ""

        for message in st.session_state.chat[-12:]:
            speaker = "User" if message["role"] == "user" else "Assistant"
            conversation += f"{speaker}: {message['content']}\n"

        chatbot_prompt = f"""
        You are the AI assistant inside AI Content Studio.

        Help users understand Artificial Intelligence, Prompt Engineering,
        Content Generation, Summarization, Sentiment Analysis,
        Image Prompt Generation and Responsible AI.

        Answer general educational questions too.
        Use simple language and examples.
        Do not invent platform capabilities.

        Conversation:
        {conversation}

        Give the next assistant response:
        """

        with st.chat_message("assistant"):

            with st.spinner("Gemini is thinking..."):

                try:
                    answer = ask_gemini(chatbot_prompt)

                    st.write(answer)

                    st.session_state.chat.append({
                        "role": "assistant",
                        "content": answer
                    })

                    save_activity("AI Chatbot", question)

                except Exception as e:
                    st.error(
                        "Gemini is temporarily unavailable. "
                        f"Please try again. Details: {e}"
                    )

                    st.session_state.chat.pop()


# =====================================================
# 6. IMAGE PROMPT GENERATOR
# =====================================================

elif page == "Image Prompt Generator":

    st.header("🎨 AI Image Prompt Generator")
    st.write("Create detailed prompts for image-generation models.")

    subject = st.text_input(
        "Image Subject",
        placeholder="A college student learning AI"
    )

    col1, col2 = st.columns(2)

    with col1:
        style = st.selectbox(
            "Art Style",
            ["Realistic photography", "Digital art",
             "3D illustration", "Watercolor", "Anime"]
        )

        lighting = st.selectbox(
            "Lighting",
            ["Natural light", "Soft studio lighting",
             "Golden hour", "Dramatic lighting"]
        )

    with col2:
        mood = st.selectbox(
            "Mood",
            ["Calm", "Energetic", "Professional",
             "Dreamlike", "Mysterious"]
        )

    details = st.text_area("Additional Details")

    if st.button("🎨 Generate Image Prompt", type="primary"):

        if subject.strip():

            prompt = f"""
            Create a detailed image-generation prompt.

            Subject: {subject}
            Art style: {style}
            Lighting: {lighting}
            Mood: {mood}
            Additional details: {details}

            Include composition, background, perspective and visual details.
            Return only the final image prompt.
            """

            with st.spinner("Gemini is creating your image prompt..."):

                try:
                    image_prompt = ask_gemini(prompt)

                    st.session_state.image_prompt = image_prompt

                    save_content(
                        subject,
                        "Image Prompt",
                        image_prompt
                    )

                    save_activity("Image Prompt Generator", subject)

                    st.success("Image prompt saved to your library!")

                except Exception as e:
                    st.error(f"Image prompt generation failed: {e}")

        else:
            st.warning("Please enter an image subject.")

    if "image_prompt" in st.session_state:

        st.subheader("✨ Generated Image Prompt")
        st.code(st.session_state.image_prompt)

        show_downloads(
            st.session_state.image_prompt,
            "image_prompt",
            "Image Prompt"
        )


# =====================================================
# 7. ANALYTICS DASHBOARD
# =====================================================

elif page == "Analytics Dashboard":

    st.header("📊 Analytics Dashboard")
    st.write("Monitor platform usage and activity.")

    history = st.session_state.history

    if history:

        df = pd.DataFrame(history)

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Activities", len(df))
        c2.metric("Features Used", df["Feature"].nunique())

        c3.metric(
            "Chat Questions",
            sum(1 for item in history if item["Feature"] == "AI Chatbot")
        )

        counts = df["Feature"].value_counts().reset_index()
        counts.columns = ["Feature", "Uses"]

        st.subheader("📈 Feature Usage")

        fig = px.bar(
            counts,
            x="Feature",
            y="Uses",
            title="Activities by Feature",
            text="Uses",
            color="Feature"
        )

        fig.update_layout(
            paper_bgcolor="#11172a",
            plot_bgcolor="#11172a",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Activity Distribution")

        pie = px.pie(
            counts,
            names="Feature",
            values="Uses",
            title="Feature Usage Percentage"
        )

        pie.update_layout(
            paper_bgcolor="#11172a",
            font_color="white"
        )

        st.plotly_chart(pie, use_container_width=True)

        st.subheader("Activity History")
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Activity Report",
            csv,
            file_name="activity_report.csv",
            mime="text/csv"
        )

    else:
        st.info("No activity yet. Use other features to create analytics.")


# =====================================================
# 8. CONTENT LIBRARY
# =====================================================

elif page == "Content Library":

    st.header("📚 Content Library")
    st.write("View and download your previously generated content.")

    library = st.session_state.content_library

    if library:

        st.metric("Saved Items", len(library))

        search_text = st.text_input(
            "Search your library",
            placeholder="Search by title or content..."
        )

        type_filter = st.selectbox(
            "Filter by content type",
            ["All", "Generated Content", "Summary", "Image Prompt"]
        )

        filtered = []

        for item in library:

            matches_search = (
                search_text.lower() in item["title"].lower()
                or search_text.lower() in item["content"].lower()
            )

            matches_type = (
                type_filter == "All"
                or item["type"] == type_filter
            )

            if matches_search and matches_type:
                filtered.append(item)

        if filtered:

            for item in filtered:

                with st.expander(
                    f"📄 {item['title']} — {item['date']}"
                ):

                    st.caption(f"Type: {item['type']}")

                    st.text_area(
                        "Saved content",
                        item["content"],
                        height=200,
                        key=f"library_{item['id']}"
                    )

                    show_downloads(
                        item["content"],
                        f"content_{item['id']}",
                        item["title"]
                    )

                    if st.button(
                        "🗑️ Delete This Item",
                        key=f"delete_{item['id']}"
                    ):

                        st.session_state.content_library = [
                            x for x in st.session_state.content_library
                            if x["id"] != item["id"]
                        ]

                        save_json(
                            CONTENT_FILE,
                            st.session_state.content_library
                        )

                        st.success("Item deleted.")
                        st.rerun()

        else:
            st.info("No matching content found.")

    else:
        st.info(
            "Your library is empty. Generate content, summaries or image prompts "
            "to see them here."
        )


# =====================================================
# 9. SAVED PROMPTS
# =====================================================

elif page == "Saved Prompts":

    st.header("💾 Saved Prompts")
    st.write("Store, view and reuse your useful AI prompts.")

    prompts = st.session_state.saved_prompts

    if prompts:

        st.metric("Saved Prompts", len(prompts))

        for item in prompts:

            with st.expander(
                f"🎯 {item['title']} — {item['date']}"
            ):

                st.code(item["prompt"])

                st.download_button(
                    "⬇️ Download Prompt",
                    item["prompt"],
                    file_name=f"{item['title']}.txt",
                    key=f"download_prompt_{item['id']}"
                )

                if st.button(
                    "🗑️ Delete Prompt",
                    key=f"delete_prompt_{item['id']}"
                ):

                    st.session_state.saved_prompts = [
                        x for x in st.session_state.saved_prompts
                        if x["id"] != item["id"]
                    ]

                    save_json(
                        PROMPT_FILE,
                        st.session_state.saved_prompts
                    )

                    st.success("Prompt deleted.")
                    st.rerun()

    else:
        st.info(
            "No saved prompts yet. Visit Prompt Engineering and save a prompt."
        )


# =====================================================
# 10. USER GUIDE
# =====================================================

elif page == "User Guide":

    st.header("📖 User Guide")
    st.write("Learn how to use AI Content Studio.")

    with st.expander("1. Content Generator"):
        st.write(
            "Enter a topic, choose your target audience, writing tone "
            "and content format. Add the purpose and click Generate Content."
        )

    with st.expander("2. Prompt Engineering"):
        st.write(
            "Enter the AI role, task, context, tone and expected output. "
            "Build a structured prompt, save it or improve it using Gemini."
        )

    with st.expander("3. Text Summarizer"):
        st.write(
            "Paste a paragraph or article, choose the summary length "
            "and click Summarize Text."
        )

    with st.expander("4. Sentiment Analysis"):
        st.write(
            "Enter a review or feedback message. The VADER model "
            "classifies the sentiment as positive, negative or neutral."
        )

    with st.expander("5. AI Chatbot"):
        st.write(
            "Ask educational questions and receive answers from Gemini AI. "
            "Your conversation stays available during the current session."
        )

    with st.expander("6. Image Prompt Generator"):
        st.write(
            "Choose an image subject, style, lighting and mood. "
            "Gemini creates a detailed text prompt for an image-generation tool."
        )

    with st.expander("7. Analytics Dashboard"):
        st.write(
            "View feature usage, total activities and activity history. "
            "Download the activity report as CSV."
        )

    with st.expander("8. Content Library"):
        st.write(
            "Generated content, summaries and image prompts are saved here. "
            "Search, filter, download or delete saved items."
        )

    with st.expander("9. Saved Prompts"):
        st.write(
            "View and download prompts saved from the Prompt Engineering Studio."
        )

    with st.expander("10. Technology Used"):
        st.markdown("""
        - **Python:** Main programming language
        - **Streamlit:** Web application interface
        - **Google Gemini API:** AI content generation and chatbot
        - **VADER:** Sentiment analysis
        - **Pandas:** Data handling
        - **Plotly:** Interactive charts
        - **ReportLab:** PDF generation
        - **JSON:** Local data storage
        """)

    st.divider()

    st.subheader("Responsible AI")
    st.write(
        "AI-generated information may contain errors. Review important "
        "content before using or sharing it. Avoid entering confidential "
        "or sensitive personal information."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#929bb7; font-size:12px;">
        ✨ AI Content Studio | Built with Streamlit and Google Gemini
    </p>
    <p style="color:#66718f; font-size:11px;">
        AI-powered productivity • Prompt Engineering • Responsible AI
    </p>
</div>
""", unsafe_allow_html=True)
