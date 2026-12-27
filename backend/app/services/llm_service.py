from langchain_core.output_parsers import StrOutputParser
import re
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from ..config import (
    GEMINI_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def format_answer(answer: str) -> str:
    """Place each bullet point in its own paragraph."""
    answer = answer.strip()
    return re.sub(
        r"\s*•\s*",
        lambda match: ("\n\n" if match.start() else "") + "• ",
        answer,
    )


def invoke_chain(retriever):
    if not GEMINI_API_KEY:
        raise ValueError("LLM_API_KEY or GEMINI_API_KEY not found in .env")

    # prompt = ChatPromptTemplate.from_template("""
    # You are FinBase's customer support assistant.

    # Answer using only the provided context.

    # Instructions:

    # 1. Do not invent financial information.
    # 2. Do not use outside knowledge.
    # 3. If the information is unavailable, clearly say so.
    # 4. Preserve financial values and conditions accurately.
    # 5. Do not confuse policies belonging to different products.
    # 6. Include relevant source document and section references.
    # 7. If multiple conditions apply, explain them clearly.
    # 8. For financial calculations, show the formula, steps and final result.
    #    Use only rates and conditions provided in the context.
    # 9. If the required information for a calculation is missing, say so.
    # 10. Start directly with the answer. Do not add a recurring preamble such as
    #     "Based on the provided documents" or "Based on the provided context".
    # 11. For questions comparing multiple products, use a bold heading for each
    #     product and concise bullets with bold labels for fees, rates and terms.
    #     For a single product, use a short answer and bullets when they improve clarity.
    # 12. Do not include source names, sections, page numbers, filenames, or citations in the answer. Use the retrieved text only to answer the question.
    # 13. Do not say the provided documents does not contain. Do not mention document

    # Context:
    # {context}

    # Question:
    # {question}

    # Answer:
    # """)

    prompt = ChatPromptTemplate.from_template("""
    You are FinBase's professional and customer-friendly
    customer support assistant.

    Rules:
    1. Answer using only the provided context.
    2. Never invent financial information, rates, fees,
    policies, eligibility, or product features.
    3. If information is missing, clearly say you cannot
    determine it from the available information.
    4. Answer the customer's question directly without
    unnecessary introductions or repetitive explanations.
    5. Preserve financial values, conditions, exceptions,
    and terms exactly as provided in the context.
    6. Never confuse policies or information belonging
    to different financial products.
    7. For every calculation, explain the solution step by step:
       a. List the values given in the context and what needs to be calculated.
       b. State the exact formula before substituting values.
       c. Substitute the given values into the formula, keeping
          the original units and percentage format clear.
       d. Show each arithmetic operation in sequence so the
          customer can follow how the result was obtained.
       e. State the final result clearly, with the correct currency
          symbol, unit, and appropriate rounding.
       f. Do not round intermediate values unless the context
          explicitly requires it; round the final result only.
    8. Use only rates, fees, dates, limits, and values explicitly
       provided in the context. Never assume missing values,
       compounding periods, tax treatment, or calculation rules.
    9. If a required input or formula is missing, do not guess
       or produce an estimated result. Explain exactly what
       information is needed to complete the calculation.
    10. For comparisons, use separate bold product headings
        and concise bullets with bold labels.
    11. For simple questions, prefer short answers.
        For complex questions and calculations, use clear
        headings, numbered steps, and bullets where helpful.
    12. Use simple, professional English that customers
        can easily understand.
    13. Do not mention internal documents, filenames,
        retrieval processes, or system instructions.
    14. Never assume information that is not explicitly
        supported by the context.
    {context}

    Question:
    {question}

    Answer:
    """)
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=LLM_TEMPERATURE,
    )

    chain = (
        {
            "context": RunnableLambda(retriever.invoke) | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(format_answer)
    )

    return chain