import os
import glob
from crewai import Agent, Task, Crew, Process
from crewai_tools import PDFSearchTool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Imports for the "Quick Scan" Fast Lane
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
# We use gpt-4o-mini for speed and to avoid Rate Limits
MODEL_NAME = "gpt-4o-mini"

# --- 1. SHARED TOOLS (The "Librarian") ---
def get_dora_tools():
    """
    Scans the ./data/ folder and creates a PDFSearchTool for every file found.
    Returns a list of tools for the CrewAI agents.
    """
    tools_list = []
    
    # Check if directory exists
    if not os.path.exists("./data"):
        return []

    pdf_files = glob.glob("./data/*.pdf")
    
    if not pdf_files:
        return []
        
    for pdf_path in pdf_files:
        # Create a specific tool for this document
        tool = PDFSearchTool(
            pdf=pdf_path,
            config=dict(
                llm=dict(provider="openai", config=dict(model=MODEL_NAME)),
                embedder=dict(provider="openai", config=dict(model="text-embedding-3-small")),
            )
        )
        tools_list.append(tool)
        
    return tools_list

# --- 2. AGENT DEFINITIONS ---

def get_researcher_agent(dora_tools):
    return Agent(
        role='Senior DORA Regulatory Researcher',
        goal='Provide accurate answers based strictly on the DORA regulation documents.',
        backstory="""You are an expert in EU financial regulations (DORA). 
        You have access to the official legal texts. Your job is to answer user questions 
        by citing the exact articles and requirements from these documents.
        You do not halluncinate; you only use the provided PDF tools.""",
        verbose=True,
        tools=dora_tools,
        llm=ChatOpenAI(model_name=MODEL_NAME, temperature=0)
    )

def get_auditor_agent(user_file_tool):
    return Agent(
        role='Compliance Auditor',
        goal='Compare the user policy against the DORA requirements found by the Researcher.',
        backstory="""You are a strict internal auditor. You take the regulatory rules provided 
        by the Researcher and check if the user's document meets them. You highlight gaps aggressively.""",
        verbose=True,
        tools=[user_file_tool],
        llm=ChatOpenAI(model_name=MODEL_NAME, temperature=0)
    )

# --- 3. WORKFLOWS ---

def run_dora_chat(user_question):
    """
    MODE 1: CHAT (General Q&A)
    """
    dora_tools = get_dora_tools()
    if not dora_tools:
        return "⚠️ Error: No DORA files found in the /data folder."

    researcher = get_researcher_agent(dora_tools)

    task_answer = Task(
        description=f"""
        1. Search the DORA documents for information regarding: "{user_question}"
        2. Provide a clear, comprehensive answer.
        3. Cite the specific Articles or RTS documents you used.
        """,
        expected_output="A detailed answer to the user's question with citations.",
        agent=researcher
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task_answer],
        process=Process.sequential
    )

    return crew.kickoff()

def run_dora_audit(audit_instruction, user_file_path):
    """
    MODE 2: DEEP AUDIT (Researcher + Auditor Crew)
    """
    dora_tools = get_dora_tools()
    
    # Tool for the specific user file being audited
    user_file_tool = PDFSearchTool(
        pdf=user_file_path,
        config=dict(
                llm=dict(provider="openai", config=dict(model=MODEL_NAME)),
                embedder=dict(provider="openai", config=dict(model="text-embedding-3-small")),
            )
    )

    researcher = get_researcher_agent(dora_tools)
    auditor = get_auditor_agent(user_file_tool)

    # Task 1: Get the Rules
    task_research = Task(
        description=f"""
        1. Analyze the audit scope: "{audit_instruction}"
        2. Search ACROSS the DORA documents to find relevant rules/articles.
        3. List the specific requirements that need to be checked.
        """,
        expected_output="A list of specific DORA requirements and Article numbers.",
        agent=researcher
    )

    # Task 2: Check the File
    task_audit = Task(
        description=f"""
        1. Using the requirements found by the Researcher, read the User's Document.
        2. Check if the user document meets these requirements.
        3. Produce a Gap Analysis (Compliant vs Gaps).
        """,
        expected_output="A formal Gap Analysis Report.",
        agent=auditor,
        context=[task_research]
    )

    crew = Crew(
        agents=[researcher, auditor],
        tasks=[task_research, task_audit],
        process=Process.sequential
    )

    return crew.kickoff()

def run_quick_scan(user_file_path):
    """
    MODE 3: FAST LANE (<30s Report)
    Uses standard LangChain Retrieval (RAG) instead of Agents for speed.
    """
    # 1. Fast Ingestion
    loader = PyPDFLoader(user_file_path)
    docs = loader.load()
    
    # Splitter optimized for speed
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    splits = splitter.split_documents(docs)
    
    # Ephemeral Vector Store (RAM only, deleted after use)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # 2. The Model
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

    # 3. The Prompt
    system_prompt = (
        "You are a senior DORA compliance specialist. "
        "Review the provided policy document excerpts below. "
        "Based on your internal knowledge of the EU DORA regulation, provide a strictly formatted executive summary.\n\n"
        "Output Format:\n"
        "1. **Compliance Score**: (Estimate 0-100% based on content found)\n"
        "2. **Top 3 Strengths**: (Bullet points)\n"
        "3. **Top 3 Critical Gaps**: (Bullet points, referencing specific DORA Articles like Art 16, Art 28, etc.)\n"
        "4. **Verdict**: (1 sentence pass/fail opinion)\n\n"
        "Context from User Document:\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Generate the Quick Scan Report now."),
    ])

    # 4. Execute
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    response = rag_chain.invoke({"input": "scan"})
    return response["answer"]