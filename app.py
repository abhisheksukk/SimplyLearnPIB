# pip install streamlit langchain-google-genai langchain-experimental langchain langchain-classic plotly pandas

import streamlit as st
import pandas as pd
import plotly.express as px
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_classic.evaluation.qa import QAEvalChain

# --- Page Configuration ---
st.set_page_config(page_title="InsightForge BI", layout="wide")
st.title("🛠️ InsightForge: AI Business Intelligence")

# --- Sidebar: Data Upload & API ---
st.sidebar.header("Data Control Center")
api_key = st.sidebar.text_input("Enter Google API Key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload Business CSV", type="csv")

if uploaded_file and api_key:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Data Loaded Successfully!")

    # --- LLM + Agent ---
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True
    )

    # --- Session Memory ---
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # --- Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(
        ["💬 AI Assistant", "📊 Visual Analytics", "📈 Statistical Summary", "✅ Model Evaluation"]
    )

    # =========================
    # TAB 1: AI ASSISTANT + MEMORY
    # =========================
    with tab1:
        st.subheader("Chat with your Data")

        if st.button("Clear Memory"):
            st.session_state.chat_history = []
            st.success("Memory cleared.")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_query = st.chat_input("Ask a question about your data")

        if user_query:
            st.session_state.chat_history.append({"role": "user", "content": user_query})

            recent_history = st.session_state.chat_history[-6:]
            memory_context = "\n".join(
                [f"{m['role'].upper()}: {m['content']}" for m in recent_history]
            )

            enhanced_query = f"""
You are an AI business intelligence assistant working with a pandas dataframe.

Use the conversation history below to understand context from previous interactions.
Answer the latest user question based only on the uploaded dataframe.
If the answer is not available in the dataframe, say that clearly.

Conversation history:
{memory_context}

Latest user question:
{user_query}
"""

            with st.chat_message("user"):
                st.write(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing with memory..."):
                    response = agent.run(enhanced_query)
                    st.write(response)

            st.session_state.chat_history.append({"role": "assistant", "content": response})

    # =========================
    # TAB 2: VISUAL ANALYTICS
    # =========================
    with tab2:
        st.subheader("Automated Visualizations")

        # Normalize column names for flexible matching
        cols_lower = {col.lower(): col for col in df.columns}

        # -------- 1. Sales Trends Over Time --------
        st.markdown("### 1. Sales Trends Over Time")
        date_col = next((df.columns[i] for i, c in enumerate(df.columns) if c.lower() == "date"), None)
        sales_col = next((col for col in df.columns if col.lower() in ["sales", "revenue", "amount"]), None)

        if date_col and sales_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            trend_df = df.dropna(subset=[date_col]).copy()
            trend_df["Month"] = trend_df[date_col].dt.to_period("M").astype(str)
            sales_trend = trend_df.groupby("Month", as_index=False)[sales_col].sum()

            fig_trend = px.line(
                sales_trend,
                x="Month",
                y=sales_col,
                title="Sales Trend Over Time",
                markers=True
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Need columns like Date and Sales/Revenue/Amount for sales trend chart.")

        # -------- 2. Product Performance Comparisons --------
        st.markdown("### 2. Product Performance Comparisons")
        product_col = next((col for col in df.columns if col.lower() in ["product", "productname", "item"]), None)

        if product_col and sales_col:
            product_perf = df.groupby(product_col, as_index=False)[sales_col].sum().sort_values(
                by=sales_col, ascending=False
            )

            fig_product = px.bar(
                product_perf,
                x=product_col,
                y=sales_col,
                title="Product Performance Comparison"
            )
            st.plotly_chart(fig_product, use_container_width=True)
        else:
            st.info("Need columns like Product and Sales/Revenue/Amount for product comparison.")

        # -------- 3. Regional Analysis --------
        st.markdown("### 3. Regional Analysis")
        region_col = next((col for col in df.columns if col.lower() in ["region", "state", "area", "location"]), None)

        if region_col and sales_col:
            regional_perf = df.groupby(region_col, as_index=False)[sales_col].sum().sort_values(
                by=sales_col, ascending=False
            )

            fig_region = px.bar(
                regional_perf,
                x=region_col,
                y=sales_col,
                color=region_col,
                title="Regional Analysis"
            )
            st.plotly_chart(fig_region, use_container_width=True)
        else:
            st.info("Need columns like Region and Sales/Revenue/Amount for regional analysis.")

        # -------- 4. Customer Demographics and Segmentation --------
        st.markdown("### 4. Customer Demographics and Segmentation")
        age_col = next((col for col in df.columns if col.lower() in ["age", "customer_age"]), None)
        gender_col = next((col for col in df.columns if col.lower() in ["gender", "sex"]), None)
        segment_col = next((col for col in df.columns if col.lower() in ["segment", "customer_segment", "category"]), None)

        demo_col1, demo_col2 = st.columns(2)

        if gender_col:
            gender_counts = df[gender_col].value_counts().reset_index()
            gender_counts.columns = [gender_col, "Count"]

            fig_gender = px.pie(
                gender_counts,
                names=gender_col,
                values="Count",
                title="Customer Gender Distribution"
            )
            demo_col1.plotly_chart(fig_gender, use_container_width=True)
        else:
            demo_col1.info("Need a Gender column for demographic distribution.")

        if age_col:
            fig_age = px.histogram(
                df,
                x=age_col,
                nbins=10,
                title="Customer Age Distribution"
            )
            demo_col2.plotly_chart(fig_age, use_container_width=True)
        else:
            demo_col2.info("Need an Age column for age segmentation.")

        if segment_col and sales_col:
            segment_perf = df.groupby(segment_col, as_index=False)[sales_col].sum().sort_values(
                by=sales_col, ascending=False
            )
            fig_segment = px.bar(
                segment_perf,
                x=segment_col,
                y=sales_col,
                color=segment_col,
                title="Customer Segment Performance"
            )
            st.plotly_chart(fig_segment, use_container_width=True)
        elif segment_col:
            seg_counts = df[segment_col].value_counts().reset_index()
            seg_counts.columns = [segment_col, "Count"]
            fig_segment = px.bar(
                seg_counts,
                x=segment_col,
                y="Count",
                color=segment_col,
                title="Customer Segmentation"
            )
            st.plotly_chart(fig_segment, use_container_width=True)
        else:
            st.info("Need a Segment/Customer_Segment/Category column for segmentation.")

    # =========================
    # TAB 3: STAT SUMMARY
    # =========================
    with tab3:
        st.subheader("Key Metrics")
        st.write(df.describe(include="all"))

        st.markdown("### Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

    # =========================
    # TAB 4: MODEL EVALUATION
    # =========================
    with tab4:
        st.subheader("Evaluate Model Answers with QAEvalChain")

        st.markdown("Enter evaluation questions and expected answers.")
        st.markdown("Example: question = `What is the total sales?`, expected answer = `15000`")

        default_eval_data = pd.DataFrame([
            {"query": "What is the total sales?", "answer": ""},
            {"query": "Which region has the highest sales?", "answer": ""},
            {"query": "Which product performs best?", "answer": ""}
        ])

        eval_df = st.data_editor(
            default_eval_data,
            num_rows="dynamic",
            use_container_width=True,
            key="eval_editor"
        )

        if st.button("Run Evaluation"):
            valid_rows = eval_df[
                eval_df["query"].astype(str).str.strip().ne("") &
                eval_df["answer"].astype(str).str.strip().ne("")
            ]

            if valid_rows.empty:
                st.warning("Please enter at least one question and expected answer.")
            else:
                with st.spinner("Evaluating model responses..."):
                    examples = []
                    predictions = []

                    for _, row in valid_rows.iterrows():
                        query = str(row["query"]).strip()
                        expected_answer = str(row["answer"]).strip()

                        prediction = agent.run(query)

                        examples.append({
                            "query": query,
                            "answer": expected_answer
                        })
                        predictions.append({
                            "result": prediction
                        })

                    evaluator = QAEvalChain.from_llm(llm)
                    graded_outputs = evaluator.evaluate(
                        examples=examples,
                        predictions=predictions,
                        question_key="query",
                        prediction_key="result"
                    )

                    results = []
                    for i, grade in enumerate(graded_outputs):
                        results.append({
                            "Question": examples[i]["query"],
                            "Expected Answer": examples[i]["answer"],
                            "Model Prediction": predictions[i]["result"],
                            "Evaluation Result": grade.get("results", "N/A")
                        })

                    results_df = pd.DataFrame(results)
                    st.dataframe(results_df, use_container_width=True)

                    if "Evaluation Result" in results_df.columns:
                        correct_count = results_df["Evaluation Result"].astype(str).str.upper().str.contains("CORRECT").sum()
                        total_count = len(results_df)
                        accuracy = (correct_count / total_count) * 100 if total_count > 0 else 0
                        st.metric("Estimated Accuracy", f"{accuracy:.2f}%")

else:
    st.info("Please upload a CSV file and enter your API key to begin.")