# 📊 AI Data Visualization Agent
This Streamlit application creates an interactive Data Visualization Assistant that can understand Natural Language Queries and generate appropriate Visualizations using LLMs.
The demand for AI-powered data visualization tools is surging as businesses seek faster, more intuitive ways to understand their data. We can tap into this growing market by building our own AI-powered visualization tools that integrate seamlessly with existing data workflows.

![AI Data Visualization Agent](https://github.com/GURPREETKAURJETHRA/AI-Data-Visualization-Agent/blob/main/img/AI%20DVA.jpg) 

We'll build an AI Data Visualization Agent using top-tier LLM providers (Google Gemini, Groq, OpenAI, Together AI) and E2B's secure code execution environment. This agent will understand natural language queries about your data and automatically generate appropriate visualizations, making data exploration intuitive and efficient.

![AI Data Visualization Agent](https://github.com/GURPREETKAURJETHRA/AI-Data-Visualization-Agent/blob/main/img/AI%20DVA1.jpg)

This project leverages the generic OpenAI python client, allowing seamless integration with any OpenAI-compatible endpoint!

Features:
💬 Natural language query interface for data visualization                                             
📊 Support for multiple visualization types (line, bar, scatter, pie, bubble charts)                                      
🧹 Automatic data preprocessing and cleaning                                                        
🔐 Secure code execution in E2B's sandboxed environment                                                              
💻 Interactive Streamlit interface for easy data upload and visualization                                                        
⏳ Real-time visualization generation and display                                               
🤖 Supported LLM Providers:                                   
     → Google Gemini (Gemini 2.5 Pro, 2.5 Flash, etc.)
     → Groq (Llama 3.3 70B, DeepSeek R1, etc.)
     → OpenAI (GPT-4o, o3-mini, etc.)
     → Together AI (Meta-Llama 3.1 405B, DeepSeek V3, etc.)

## Features
A Streamlit application that acts as your personal data visualization expert, powered by LLMs. Simply upload your dataset and ask questions in natural language - the AI agent will analyze your data, generate appropriate visualizations, and provide insights through a combination of charts, statistics, and explanations.

#### Natural Language Data Analysis
- Ask questions about your data in plain English
- Get instant visualizations and statistical analysis
- Receive explanations of findings and insights
- Interactive follow-up questioning

#### Intelligent Visualization Selection
- Automatic choice of appropriate chart types
- Dynamic visualization generation
- Statistical visualization support
- Custom plot formatting and styling

#### Multi-Provider AI Architecture
- Google Gemini Integration (Free tier available)
- Groq Ultra-Fast Inference (Free tier available)
- Together AI Support
- OpenAI Standard Models (GPT-4o, o1, etc.)

![AI Data Visualization Agent](https://github.com/GURPREETKAURJETHRA/AI-Data-Visualization-Agent/blob/main/img/AI%20DVA3.jpg)

## How to Run

Follow the steps below to set up and run the application:
- Obtain a free API key from your preferred LLM provider:
  - Google Gemini: https://aistudio.google.com/app/apikey
  - Groq: https://console.groq.com/keys
  - Together AI: https://api.together.ai/signin
  - OpenAI: https://platform.openai.com/api-keys
- Get a free E2B API Key here: https://e2b.dev/ ; https://e2b.dev/docs/legacy/getting-started/api-key

1. **Clone the Repository**
   ```bash
   git clone https://github.com/GURPREETKAURJETHRA/AI-Data-Visualization-Agent.git
   cd AI-Data-Visualization-Agent

   ```
2. **Install the dependencies**
    ```bash
    pip install -r requirements.txt
    ```
3. **Run the Streamlit app**
    ```bash
    streamlit run ai_data_visualisation_agent.py
    ```

## Made By

- Abhijeet Shukla
- Mudit Maheshwari
- Rishab Kumar Jha
- Vihan Tandon
