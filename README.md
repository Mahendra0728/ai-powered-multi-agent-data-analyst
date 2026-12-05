\# AI-Powered Multi-Agent Data Analyst



\## 🚀 Live Demo



\*\*Try the application here:\*\*  

https://mahendra0728-ai-powered-multi-agent-data-analyst-app-ezri3h.streamlit.app/



\## 📌 Project Overview



The AI-Powered Multi-Agent Data Analyst is an intelligent data analysis application built using Python, LangGraph, Google Gemini API, and Streamlit.



The application uses multiple specialized AI agents to automate the end-to-end data analysis workflow, from loading and profiling datasets to data validation, cleaning, analysis, visualization, and report generation.



Instead of performing all tasks through a single agent, the project follows a modular multi-agent architecture in which each agent is responsible for a specific stage of the data analysis process.



Users can upload datasets, perform automated data analysis, explore interactive visualizations, and generate HTML reports containing analytical findings and AI-generated insights.



\## 🛠️ Tools \& Technologies



\- \*\*Programming Language:\*\* Python

\- \*\*Data Manipulation:\*\* Pandas

\- \*\*Data Visualization:\*\* Plotly

\- \*\*AI Workflow Orchestration:\*\* LangGraph

\- \*\*Large Language Model:\*\* Google Gemini API

\- \*\*Web Application:\*\* Streamlit

\- \*\*Database Connectivity:\*\* SQLAlchemy

\- \*\*Version Control:\*\* Git

\- \*\*Code Hosting:\*\* GitHub



\## 🤖 Multi-Agent Architecture



The project consists of seven specialized agents:



\### 1. Data Loading Agent

\- Loads datasets into the application.

\- Supports the initial data-loading process.

\- Prepares the dataset for subsequent analysis stages.



\### 2. Data Profiling Agent

\- Examines dataset structure and dimensions.

\- Identifies data types and missing values.

\- Generates an overview of the dataset.

\- Helps understand the overall data quality.



\### 3. Data Validation Agent

\- Checks the dataset against predefined validation rules.

\- Identifies data quality issues.

\- Detects invalid or inconsistent values.



\### 4. Data Cleaning Agent

\- Handles missing values.

\- Removes duplicate records.

\- Corrects data inconsistencies.

\- Prepares clean data for analysis.



\### 5. Data Analysis Agent

\- Performs exploratory data analysis (EDA).

\- Generates statistical summaries.

\- Identifies patterns and trends.

\- Performs analysis based on predefined analysis rules.



\### 6. Data Visualization Agent

\- Generates visualizations based on the dataset.

\- Creates different types of charts using Plotly.

\- Supports histograms, bar charts, line charts, pie charts, scatter plots, boxplots, violin plots, area charts, and correlation heatmaps.



\### 7. Reporting Agent

\- Generates an HTML analysis report.

\- Organizes the outputs from the data analysis workflow.

\- Includes visualizations and AI-generated insights for individual charts.



\## ⚙️ Key Project Features



\- Automated end-to-end data analysis workflow.

\- Seven specialized and reusable AI agents.

\- Agent orchestration using LangGraph.

\- Dataset profiling and data quality validation.

\- Automated data cleaning.

\- Exploratory data analysis.

\- Interactive data visualizations using Plotly.

\- AI-generated insights using Google Gemini API.

\- HTML report generation.

\- Streamlit-based user interface.

\- Supports analysis of different datasets.



\## 📊 Interactive Dashboard



The application includes an interactive dashboard with:



\- \*\*3 KPI Cards\*\* – Display key performance indicators.

\- \*\*2 Slicers\*\* – Allow users to filter dashboard data.

\- \*\*4 Charts\*\* – Present important data insights visually.



The dashboard is designed to help users understand important metrics, compare results, and explore data through interactive filters.



\## 🔄 Workflow Architecture



The project uses LangGraph to connect and orchestrate the seven agents into a structured workflow.



Each agent performs its assigned task and passes the relevant results to the next stage through a shared state.



\*\*Workflow:\*\*



1\. Data Loading

2\. Data Profiling

3\. Data Validation

4\. Data Cleaning

5\. Data Analysis

6\. Data Visualization

7\. Report Generation



\## 📄 HTML Report Generation



The Reporting Agent generates an HTML report containing the outputs of the data analysis workflow.



The report includes:



\- Dataset overview

\- Data profiling results

\- Data validation results

\- Data cleaning summary

\- Data analysis results

\- Data visualizations

\- Individual Gemini-generated insights for each visualization



Each visualization receives its own AI-generated insights based on the chart's underlying data.



\## 🧠 AI Integration



Google Gemini API is integrated into the project to generate meaningful insights from analytical results.



The AI integration helps interpret visualization data and provides observations, comparisons, and patterns that can support better understanding of the dataset.



\## 🚀 Deployment



The application is deployed using \*\*Streamlit Community Cloud\*\* and is publicly accessible through the live demo link.



The source code is maintained in GitHub, and sensitive API credentials are stored securely using Streamlit Secrets rather than being exposed in the repository.



\## 🏁 Conclusion



This project demonstrates how multiple specialized AI agents can work together to automate a complete data analysis workflow.



By combining Python, Pandas, Plotly, LangGraph, Google Gemini API, and Streamlit, the application provides an integrated solution for dataset processing, analysis, visualization, AI-powered insights, and report generation.

