import os
import json
import re
import sys
import io
import contextlib
import warnings
from typing import Optional, List, Any, Tuple
from PIL import Image
import streamlit as st
import pandas as pd
import base64
from io import BytesIO
from openai import OpenAI
from e2b_code_interpreter import Sandbox

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

def code_interpret(e2b_code_interpreter: Sandbox, code: str) -> Any:
    with st.spinner('Executing code in E2B sandbox...'):
        exec_result = e2b_code_interpreter.run_code(code)
        return exec_result

def match_code_blocks(llm_response: str) -> str:
    match = re.search(r"```(?:python|py)\n(.*?)\n```", llm_response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)
    
    match = re.search(r"```\n(.*?)\n```", llm_response, re.DOTALL)
    if match:
        return match.group(1)
    return ""

def chat_with_llm(e2b_code_interpreter: Sandbox, user_message: str, dataset_path: str, df: pd.DataFrame) -> Tuple[str, Any, str]:
    # Pass dataset schema context to stop hallucinated column names
    dataset_columns = ", ".join(df.columns.tolist())
    dataset_head = df.head(3).to_string()

    # System prompt strictly for reasoning and generating the final python code
    system_prompt = f"""You're a Python data scientist and data visualization expert. 
You are given a dataset at path '{dataset_path}'.
The dataset has the following columns: {dataset_columns}
Here is a sample of the data:
{dataset_head}

Your goal is to answer the user's query by writing Python code that will be executed in a secure Sandbox environment.

IMPORTANT RULES:
1. First, provide a short text explanation of your approach.
2. Then, write EXACTLY ONE Python code block wrapped in ```python ... ``` that implements your solution.
3. Always use the dataset path variable '{dataset_path}' in your code when reading the CSV file (`pd.read_csv('{dataset_path}')`).
4. NEVER invent or hallucinate column names. ONLY use columns from the provided list: {dataset_columns}.
5. You MUST ALWAYS generate a visualization (chart or plot) using matplotlib or seaborn to answer the user's query, even if they don't explicitly ask for one.
6. You MUST include `import matplotlib.pyplot as plt` and explicitly call `plt.show()` at the end of your code so the Sandbox captures and displays the image output.
7. Print strictly what is relevant to answering the query."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    with st.spinner(f'Getting response from {st.session_state.provider} LLM model...'):
        client = OpenAI(
            api_key=st.session_state.llm_api_key,
            base_url=st.session_state.base_url
        )
        response = client.chat.completions.create(
            model=st.session_state.model_name,
            messages=messages,
        )

        response_message = response.choices[0].message
        python_code = match_code_blocks(response_message.content)
        
        # Remove the python code block from the LLM's text response to avoid duplicating it in the UI
        llm_response_clean = re.sub(r"```(?:python|py)?\n.*?\n```", "", response_message.content, flags=re.DOTALL | re.IGNORECASE).strip()
        
        if python_code:
            code_interpreter_results = code_interpret(e2b_code_interpreter, python_code)
            return python_code, code_interpreter_results, llm_response_clean
        else:
            st.warning(f"Failed to match any Python code in model's response")
            return "", None, llm_response_clean

def upload_dataset(code_interpreter: Sandbox, uploaded_file) -> str:
    dataset_path = f"./{uploaded_file.name}"
    
    try:
        code_interpreter.files.write(dataset_path, uploaded_file)
        return dataset_path
    except Exception as error:
        st.error(f"Error during file upload: {error}")
        raise error


def main():
    """Main Streamlit application."""
    st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
    
    # Custom CSS for a cleaner look
    st.markdown("""
        <style>
        .stButton button { width: 100%; border-radius: 6px; }
        .stExpander { border-radius: 8px; border: 1px solid #e0e0e0; }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("AI Data Visualization Agent")
    st.markdown("Upload your dataset and ask questions in plain English. The AI will write and execute Python code to analyze and visualize your data.")

    # Initialize session state variables
    if 'llm_api_key' not in st.session_state:
        st.session_state.llm_api_key = ''
    if 'e2b_api_key' not in st.session_state:
        st.session_state.e2b_api_key = ''
    if 'model_name' not in st.session_state:
        st.session_state.model_name = ''
    if 'provider' not in st.session_state:
        st.session_state.provider = 'Google Gemini'
    if 'base_url' not in st.session_state:
        st.session_state.base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    with st.sidebar:
        st.header("API Keys and Model Configuration")
        
        st.session_state.provider = st.selectbox(
            "Select LLM Provider",
            options=["Google Gemini", "Groq", "Together AI", "OpenAI"],
            index=0
        )
        
        if st.session_state.provider == "Google Gemini":
            st.session_state.base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            api_key_link = "[Get Google Gemini API Key](https://aistudio.google.com/app/apikey)"
            model_options = {
                "Gemini 2.5 Flash": "gemini-2.5-flash",
                "Gemini 2.5 Pro": "gemini-2.5-pro",
                "Gemini 2.0 Flash": "gemini-2.0-flash",
                "Gemini 2.0 Pro Experimental": "gemini-2.0-pro-exp",
            }
        elif st.session_state.provider == "Groq":
            st.session_state.base_url = "https://api.groq.com/openai/v1"
            api_key_link = "[Get Groq API Key](https://console.groq.com/keys)"
            model_options = {
                "Llama 3.3 70B": "llama-3.3-70b-versatile",
                "DeepSeek R1 Distill Llama 70B": "deepseek-r1-distill-llama-70b",
                "Mixtral 8x7B": "mixtral-8x7b-32768",
            }
        elif st.session_state.provider == "Together AI":
            st.session_state.base_url = "https://api.together.xyz/v1"
            api_key_link = "[Get Together AI API Key](https://api.together.ai/signin)"
            model_options = {
                "Meta-Llama 3.1 405B": "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo",
                "DeepSeek V3": "deepseek-ai/DeepSeek-V3",
                "Qwen 2.5 7B": "Qwen/Qwen2.5-7B-Instruct-Turbo",
                "Meta-Llama 3.3 70B": "meta-llama/Llama-3.3-70B-Instruct-Turbo"
            }
        elif st.session_state.provider == "OpenAI":
            st.session_state.base_url = "https://api.openai.com/v1"
            api_key_link = "[Get OpenAI API Key](https://platform.openai.com/api-keys)"
            model_options = {
                "GPT-4o": "gpt-4o",
                "GPT-4o mini": "gpt-4o-mini",
                "o1": "o1",
                "o3-mini": "o3-mini"
            }
        
        st.session_state.llm_api_key = st.sidebar.text_input(f"{st.session_state.provider} API Key", type="password")
        st.sidebar.markdown(api_key_link)
        
        st.session_state.e2b_api_key = st.sidebar.text_input("Enter E2B API Key", type="password")
        st.sidebar.markdown("[Get E2B API Key](https://e2b.dev/docs/legacy/getting-started/api-key)")
        
        st.session_state.model_name = st.selectbox(
            "Select Model",
            options=list(model_options.keys()),
            index=0
        )
        st.session_state.model_name = model_options[st.session_state.model_name]

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", help="Upload your data to get started")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        # Split layout into two columns
        col1, col2 = st.columns([1, 1], gap="large")
        
        with col1:
            st.markdown("### Dataset Overview")
            show_full = st.toggle("Show full dataset", value=False)
            if show_full:
                st.dataframe(df, use_container_width=True, height=400)
            else:
                st.dataframe(df.head(), use_container_width=True)
                st.caption(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
                
        with col2:
            st.markdown("### Ask the AI")
            # Query input
            query = st.text_area("What would you like to know about your data?",
                                "What are the top 5 entries? Can you plot them?", 
                                height=100)
            
            if st.button("Analyze Data", type="primary"):
                if not st.session_state.llm_api_key or not st.session_state.e2b_api_key:
                    st.error("Please enter both API keys in the sidebar.")
                else:
                    with Sandbox(api_key=st.session_state.e2b_api_key) as code_interpreter:
                        # Upload the dataset
                        dataset_path = upload_dataset(code_interpreter, uploaded_file)
                        
                        # Pass dataset_path and dataframe to chat_with_llm
                        python_code, exec_result, llm_response = chat_with_llm(code_interpreter, query, dataset_path, df)
                        
                        st.divider()
                        
                        # Display LLM's text response
                        st.markdown("### Analysis")
                        st.info(llm_response)
                        
                        if python_code:
                            with st.expander("View Generated Python Code"):
                                st.code(python_code, language="python")
                                
                            if exec_result:
                                if exec_result.error:
                                    st.error(f"**Execution Error:** {exec_result.error.name} - {exec_result.error.value}")
                                    st.code(exec_result.error.traceback, language="text")

                                # Display results/visualizations
                                if exec_result.results:
                                    st.markdown("### Visualizations & Output")
                                    for result in exec_result.results:
                                        if hasattr(result, 'png') and result.png:  # Check if PNG data is available
                                            # Decode the base64-encoded PNG data
                                            png_data = base64.b64decode(result.png)
                                            # Convert PNG data to an image and display it
                                            image = Image.open(BytesIO(png_data))
                                            st.image(image, use_container_width=True)
                                        elif hasattr(result, 'figure'):  # For matplotlib figures
                                            fig = result.figure  # Extract the matplotlib figure
                                            st.pyplot(fig)  # Display using st.pyplot
                                        elif hasattr(result, 'show'):  # For plotly figures
                                            st.plotly_chart(result, use_container_width=True)
                                        elif isinstance(result, (pd.DataFrame, pd.Series)):
                                            st.dataframe(result, use_container_width=True)
                                        else:
                                            st.write(result)
                                            
                                # Show logs only if there was actual output or warnings
                                if exec_result.logs.stdout or exec_result.logs.stderr:
                                    with st.expander("Execution Logs"):
                                        if exec_result.logs.stdout:
                                            st.text(exec_result.logs.stdout)
                                        if exec_result.logs.stderr:
                                            st.warning(exec_result.logs.stderr)

if __name__ == "__main__":
    main()
