
import os
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
from google import genai

load_dotenv()

st.set_page_config(
    page_title="AI Content Studio",
    page_icon="✨",
    layout="wide"
)

MODEL_NAME = "gemini-3.5-flash-lite"

@st.cache_resource
def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

client = get_gemini_client()

if "history" not in st.session_state:
    st.session_state.history = []

if "chat" not in st.session_state:
    st.session_state.chat = []

def save_activity(feature, details):
    st.session_state.history.append({
        "Feature": feature,
        "Details": details,
        "Time": datetime.now().strftime("%d-%m-%Y %I:%M %p")
    })

def ask_gemini(prompt):
    if client is None:
        raise ValueError("Gemini API key not found. Check your .env file.")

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

def show_ai_status():
    if client:
        st.sidebar.success("Gemini AI Connected")
    else:
        st.sidebar.error("Gemini API key not found")

st.title("✨ AI-Powered Content Generation Platform")
st.caption("Generate • Engineer Prompts • Summarize • Analyze • Chat")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a feature",
    [
        "Content Generator",
        "Prompt Engineering",
        "Text Summarizer",
        "Sentiment Analysis",
        "AI Chatbot",
        "Image Prompt Generator",
        "Analytics Dashboard"
    ]
)

show_ai_status()

st.sidebar.divider()
st.sidebar.caption("AI Content Studio | Internship Capstone")

# 1. CONTENT GENERATOR

if page == "Content Generator":

    st.header("📝 AI Content Generator")
    st.write("Generate original content using Gemini AI.")

    topic = st.text_input(
        "Enter your topic",
        placeholder="Example: Benefits of Artificial Intelligence"
    )

    audience = st.selectbox(
        "Target audience",
        ["Students", "Professionals", "Beginners", "Customers", "General audience"]
    )

    tone = st.selectbox(
        "Writing tone",
        ["Professional", "Friendly", "Creative", "Informative", "Persuasive"]
    )

    platform = st.selectbox(
        "Content format",
        ["Blog", "Instagram", "Email", "General"]
    )

    purpose = st.text_area(
        "Main points or purpose",
        placeholder="Explain how AI helps students in education."
    )

    if st.button("✨ Generate Content", type="primary"):

        if topic.strip() and purpose.strip():

            prompt = f"""
            Act as an expert content writer.

            Create original and useful content about: {topic}

            Target audience: {audience}
            Writing tone: {tone}
            Content format: {platform}
            Main purpose: {purpose}

            Instructions:
            - Use clear and natural language.
            - Provide meaningful information and examples.
            - Avoid repeating ideas.
            - Use suitable headings where appropriate.
            - Do not invent facts or statistics.
            - Make the content suitable for the selected format.
            """

            with st.spinner("Gemini is generating your content..."):
                try:
                    result = ask_gemini(prompt)
                    st.session_state.generated_content = result
                    save_activity("Content Generator", topic)

                except Exception as e:
                    st.error(f"Content generation failed: {e}")

        else:
            st.warning("Please enter both topic and purpose.")

    if "generated_content" in st.session_state:

        st.subheader("Generated Content")

        st.text_area(
            "Your AI-generated draft",
            st.session_state.generated_content,
            height=350
        )

        st.download_button(
            "Download Content",
            st.session_state.generated_content,
            file_name="generated_content.txt"
        )

# 2. PROMPT ENGINEERING

elif page == "Prompt Engineering":

    st.header("🎯 Prompt Engineering Studio")
    st.write("Build and improve structured AI prompts.")

    role = st.text_input(
        "AI role",
        "You are an expert AI tutor"
    )

    task = st.text_input(
        "Task",
        "Explain Artificial Intelligence"
    )

    context = st.text_area(
        "Context",
        "Explain to college students with simple examples."
    )

    output_format = st.selectbox(
        "Expected output",
        ["Bullet points", "Paragraphs", "Step-by-step guide", "Table"]
    )

    tone = st.selectbox(
        "Tone",
        ["Simple", "Professional", "Friendly", "Creative"]
    )

    if st.button("Build My Prompt", type="primary"):

        prompt = f"""
ROLE: {role}
TASK: {task}
CONTEXT: {context}
TONE: {tone}
OUTPUT FORMAT: {output_format}
INSTRUCTIONS: Be clear, accurate and relevant. Avoid unsupported claims.
"""

        st.session_state.built_prompt = prompt
        save_activity("Prompt Engineering", task)

    if "built_prompt" in st.session_state:

        st.subheader("Structured Prompt")
        st.code(st.session_state.built_prompt)

        if st.button("Improve This Prompt with Gemini"):

            with st.spinner("Improving your prompt..."):
                try:
                    improved = ask_gemini(
                        "Improve the following prompt to make it clearer, "
                        "more specific and effective. Preserve its original goal:\n\n"
                        + st.session_state.built_prompt
                    )

                    st.session_state.improved_prompt = improved
                    save_activity("Prompt Improvement", task)

                except Exception as e:
                    st.error(f"Prompt improvement failed: {e}")

    if "improved_prompt" in st.session_state:

        st.subheader("AI-Improved Prompt")
        st.code(st.session_state.improved_prompt)

# 3. TEXT SUMMARIZER

elif page == "Text Summarizer":

    st.header("📄 AI Text Summarizer")
    st.write("Summarize long text using Gemini AI.")

    input_text = st.text_area(
        "Paste your text here",
        height=250
    )

    length = st.selectbox(
        "Summary length",
        ["Short", "Medium", "Detailed"]
    )

    if st.button("Summarize Text", type="primary"):

        if input_text.strip():

            prompt = f"""
            Summarize the following text.

            Summary length: {length}

            Instructions:
            - Preserve the main ideas.
            - Use simple and clear language.
            - Do not introduce information absent from the original.
            - Avoid unnecessary repetition.

            Text:
            {input_text}
            """

            with st.spinner("Creating your summary..."):
                try:
                    summary = ask_gemini(prompt)
                    st.session_state.summary = summary

                    save_activity(
                        "Text Summarizer",
                        f"{len(input_text.split())} input words"
                    )

                except Exception as e:
                    st.error(f"Summarization failed: {e}")

        else:
            st.warning("Please enter some text.")

    if "summary" in st.session_state:

        st.subheader("AI Summary")
        st.write(st.session_state.summary)

        st.download_button(
            "Download Summary",
            st.session_state.summary,
            file_name="summary.txt"
        )

# 4. SENTIMENT ANALYSIS

elif page == "Sentiment Analysis":

    st.header("😊 Sentiment Analysis")
    st.write("Analyze emotions using the VADER sentiment analysis model.")

    review = st.text_area(
        "Enter a review or feedback",
        placeholder="The service was excellent and the staff were helpful."
    )

    if st.button("Analyze Sentiment", type="primary"):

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
            title="Sentiment Score Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption("VADER scores are linguistic sentiment estimates, not probabilities.")

# 5. GEMINI AI CHATBOT

elif page == "AI Chatbot":

    st.header("💬 Gemini AI Chatbot")
    st.write("Ask questions about AI, prompt engineering and this platform.")

    if st.button("Clear Chat"):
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

            speaker = (
                "User"
                if message["role"] == "user"
                else "Assistant"
            )

            conversation += f"{speaker}: {message['content']}\n"

        chatbot_prompt = f"""
        You are the AI assistant inside AI Content Studio.

        Help users understand:
        - Artificial Intelligence
        - Prompt Engineering
        - Content Generation
        - Text Summarization
        - Sentiment Analysis
        - Image Prompt Generation
        - Responsible AI

        Answer general educational questions too.
        Use simple language and useful examples.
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
                        "Please try again in a little while. "
                        f"Details: {e}"
                    )

                    st.session_state.chat.pop()

# 6. IMAGE PROMPT GENERATOR

elif page == "Image Prompt Generator":

    st.header("🎨 AI Image Prompt Generator")
    st.write("Create detailed prompts for image-generation models.")

    subject = st.text_input(
        "Image subject",
        placeholder="A college student learning Artificial Intelligence"
    )

    style = st.selectbox(
        "Art style",
        [
            "Realistic photography",
            "Digital art",
            "3D illustration",
            "Watercolor",
            "Anime"
        ]
    )

    lighting = st.selectbox(
        "Lighting",
        [
            "Natural light",
            "Soft studio lighting",
            "Golden hour",
            "Dramatic lighting"
        ]
    )

    mood = st.selectbox(
        "Mood",
        ["Calm", "Energetic", "Professional", "Dreamlike", "Mysterious"]
    )

    details = st.text_area(
        "Additional details",
        placeholder="Colors, background, objects and composition"
    )

    if st.button("Generate Image Prompt", type="primary"):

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

                    save_activity("Image Prompt Generator", subject)

                except Exception as e:
                    st.error(f"Image prompt generation failed: {e}")

        else:
            st.warning("Please enter an image subject.")

    if "image_prompt" in st.session_state:

        st.subheader("Generated Image Prompt")
        st.code(st.session_state.image_prompt)

        st.download_button(
            "Download Image Prompt",
            st.session_state.image_prompt,
            file_name="image_prompt.txt"
        )

# 7. ANALYTICS DASHBOARD

elif page == "Analytics Dashboard":

    st.header("📊 Analytics Dashboard")
    st.write("Explore your platform usage and activity.")

    history = st.session_state.history

    if history:

        df = pd.DataFrame(history)

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Activities", len(df))
        c2.metric("Features Used", df["Feature"].nunique())

        c3.metric(
            "Chat Messages",
            sum(
                1 for item in history
                if item["Feature"] == "AI Chatbot"
            )
        )

        counts = df["Feature"].value_counts().reset_index()
        counts.columns = ["Feature", "Uses"]

        st.subheader("Feature Usage")

        fig = px.bar(
            counts,
            x="Feature",
            y="Uses",
            title="Activities by Feature",
            text="Uses"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Activity Distribution")

        pie = px.pie(
            counts,
            names="Feature",
            values="Uses",
            title="Feature Usage Percentage"
        )

        st.plotly_chart(pie, use_container_width=True)

        st.subheader("Activity History")
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Activity Report",
            csv,
            file_name="activity_report.csv",
            mime="text/csv"
        )

    else:
        st.info("No activity yet. Use the other features to create analytics.")
