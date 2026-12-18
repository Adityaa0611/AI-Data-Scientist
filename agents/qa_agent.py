import os
from langchain_groq import ChatGroq
from langchain_experimental.agents import create_pandas_dataframe_agent

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def ask_dataset_question(df, question):
    """
    Q&A Agent that connects to the Groq API using server-side environment
    variables, inspects the cleaned dataframe, and answers natural language
    questions about it.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "Server configuration error: GROQ_API_KEY environment variable is not set."

    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    try:
        llm = ChatGroq(model=model_name, groq_api_key=api_key)

        agent = create_pandas_dataframe_agent(
            llm,
            df,
            verbose=True,
            allow_dangerous_code=True,  # Required by LangChain to run Python code locally
        )

        response = agent.invoke(question)
        return response["output"]

    except Exception as e:
        return f"Sorry, I encountered an error: {str(e)}"