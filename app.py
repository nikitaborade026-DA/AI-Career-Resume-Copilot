import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)

st.set_page_config(page_title="AI Career & Resume Copilot", page_icon="🚀", layout="wide")
st.title("🚀 AI Career & Resume Copilot (Multi-Agent System)")
st.markdown("Upload your resume and paste a Job Description (JD) to get ATS scoring, resume optimization, and tailored mock interview prep.")

# Initialize session state so results persist across reruns
for key in ["ats_result", "rewrite_result", "interview_result"]:
    if key not in st.session_state:
        st.session_state[key] = None

with st.sidebar:
    st.header("🔑 API Setup")
    groq_api_key = st.text_input("Enter Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    
    st.header("📂 1. Upload Details")
    uploaded_resume = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
    job_description = st.text_area("Paste the Job Description (JD) here", height=220)
    analyze_btn = st.button("🚀 Analyze & Run Agents", use_container_width=True)

if analyze_btn:
    if not groq_api_key or uploaded_resume is None or not job_description.strip():
        st.error("⚠️ Please enter your Groq API Key, upload your Resume PDF, and paste a Job Description first!")
        st.stop()
        
    try:
        reader = PdfReader(uploaded_resume)
        resume_text = "".join(page.extract_text() or "" for page in reader.pages)
        
        if not resume_text.strip():
            st.error("⚠️ Could not extract text from this PDF. Please upload a text-based PDF (not a scanned image).")
            st.stop()

        with st.spinner("Multi-Agent system is analyzing your profile..."):
            llm = ChatGroq(api_key=groq_api_key, model="llama-3.3-70b-versatile", temperature=0.3)
            inputs = {"resume": resume_text, "jd": job_description}
            
            p1 = ChatPromptTemplate.from_template(
                "You are an expert Technical Recruiter and ATS specialist. Compare the Resume and Job Description (JD) and provide: "
                "1. **ATS Match Score (out of 100)**, 2. **Missing Keywords & Skills**, and 3. **Key Strengths**.\n\nResume: {resume}\nJob Description: {jd}"
            )
            st.session_state.ats_result = (p1 | llm).invoke(inputs).content

            p2 = ChatPromptTemplate.from_template(
                "You are an executive Resume Writer. Rewrite the candidate's project and experience bullet points to align with the Job Description "
                "using strong action verbs and quantifiable impact metrics.\n\nResume: {resume}\nJob Description: {jd}"
            )
            st.session_state.rewrite_result = (p2 | llm).invoke(inputs).content

            p3 = ChatPromptTemplate.from_template(
                "You are a Senior Hiring Manager. Generate the 5 most likely technical and scenario-based interview questions with concise ideal answers "
                "based on the Resume and JD.\n\nResume: {resume}\nJob Description: {jd}"
            )
            st.session_state.interview_result = (p3 | llm).invoke(inputs).content

    except Exception as e:
        st.error(f"❌ An error occurred while running the agents: {e}")

tab1, tab2, tab3 = st.tabs([
    "📊 Agent 1: ATS Score & Gap Analysis", 
    "✍️ Agent 2: Smart Resume Rewriter", 
    "🎯 Agent 3: Mock Interview Prep"
])

with tab1:
    st.subheader("📊 ATS Evaluation & Skill Gaps")
    if st.session_state.ats_result:
        st.markdown(st.session_state.ats_result)
        st.download_button("⬇️ Download ATS Report", st.session_state.ats_result, file_name="ats_report.md")
    else:
        st.info("Upload your resume and click **Analyze & Run Agents** in the sidebar to see your ATS score.")

with tab2:
    st.subheader("✍️ Tailored & Impactful Resume Bullet Points")
    if st.session_state.rewrite_result:
        st.markdown(st.session_state.rewrite_result)
        st.download_button("⬇️ Download Rewritten Bullets", st.session_state.rewrite_result, file_name="rewritten_resume.md")
    else:
        st.info("Your tailored resume bullet points will appear here after analysis.")

with tab3:
    st.subheader("🎯 Role-Specific Mock Interview Q&A")
    if st.session_state.interview_result:
        st.markdown(st.session_state.interview_result)
        st.download_button("⬇️ Download Interview Prep", st.session_state.interview_result, file_name="mock_interview_qa.md")
    else:
        st.info("Your custom interview questions and ideal answers will appear here after analysis.")
