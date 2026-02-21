import streamlit as st
from dotenv import load_dotenv
import pandas as pd
from sqlalchemy import create_engine, text
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from rag import retrieve_context

load_dotenv()

DB_URL = "postgresql://postgres:ihEgYwWnDcYuBqzNPQMHhqmkxAgkZqFg@maglev.proxy.rlwy.net:35904/railway"
engine = create_engine(DB_URL)

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

st.set_page_config(page_title="Postgres SQL Chatbot")
st.title("Chat with your Database")

@st.cache_data
def get_schema():
    inspector_query = text("""
        SELECT table_name, column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
        ORDER BY table_name, ordinal_position;
    """)

    schema_str = ""
    try:
        with engine.connect() as conn:
            result = conn.execute(inspector_query)
            current_table = ""
            for row in result:
                table_name, column_name = row[0], row[1]
                if table_name != current_table:
                    schema_str += f"\nTable: \"{table_name}\"\nColumns: "
                    current_table = table_name
                schema_str += f"\"{column_name}\", "
        return schema_str
    except Exception as e:
        return f"Error fetching schema: {e}"

def run_query(query):
    try:
        with engine.connect() as conn:
            result = conn.execute(text(query))
            df = pd.DataFrame(result.fetchall(), columns=result.keys())
            return df
    except Exception as e:
        st.error(f"SQL Execution Error: {e}")
        return pd.DataFrame()

def clean_sql_output(text):
    return text.replace("```sql", "").replace("```", "").replace("sql", "").strip()

sql_prompt = ChatPromptTemplate.from_template("""
    You are an expert PostgresSql Data Analyst.

    Here is the database schema:
    {schema}
    
    Examples:
    {examples}

    Your task is to write a SQL query that answers the following question:
    {question}

    1. Double Quotes: You MUST use double quotes for ALL table names and column names to prevent casing errors (e.g., use "Customer", not Customer).
    2. No Markdown: Return ONLY the raw SQL query. Do not use markdown blocks (```sql).
    3. Date Casting: If a column looks like a date but might be text, CAST it to date (e.g., "InvoiceDate"::DATE) before using date functions like EXTRACT.
""")

write_sql_chain = (
    sql_prompt 
    | llm 
    | StrOutputParser() 
    | clean_sql_output
)

response_prompt = ChatPromptTemplate.from_template("""
    User Question: {question}
    Data returned from SQL query: {data}

    Task: Answer the user's question based on the data returned from the SQL query.
    If the user is not asking about the database or having a normal code respond to him without the data."
    If the data has ('Results length in DB: x. Only y selected') tell the user how many exists in DB and how many is shown.
""")

answer_chain = (
    response_prompt 
    | llm 
    | StrOutputParser()
)

def limit_results(df, limit):
    df_len = len(df)
    exceed = ""
    if df_len > limit:
        df = df[:limit]
        exceed = f"Results length in DB: {df_len}. Only {limit} Selected"
    return f"{exceed}\n{df.to_string(index=False)}"


st.subheader("Ask a question about your database")
question = st.text_input("Enter your question:")

if st.button("Run Query") and question:
    with st.spinner("Analyzing database and generating SQL..."):
        
        schema_str = get_schema()
        examples = retrieve_context(question)
        
        generated_sql = write_sql_chain.invoke({
            "question": question, 
            "schema": schema_str,
            "examples": examples
        })
        
        st.code(generated_sql, language="sql")

        df = run_query(generated_sql)
        
        if df.empty:
            st.warning("No data returned from SQL query.")
            data_str = "No data found."
        else:
            st.dataframe(df)
            data_str = limit_results(df, 10)

        final_answer = answer_chain.invoke({
            "question": question, 
            "data": data_str
        })
        
        st.success("Answer from AI:")
        st.write(final_answer)