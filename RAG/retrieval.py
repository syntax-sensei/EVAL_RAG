from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from embed import embed_documents
from loader import load_documents

#the loader should not rerun it is creating duplicates



def retrieve_answer(query: str, retriever) -> str:

    llm = ChatOpenAI()

    system_prompt = (
        "Use the given context to answer the question. "
        "If you don't know the answer, say you don't know. "
        "Use three sentence maximum and keep the answer concise. "
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, question_answer_chain)

    result = chain.invoke({"input": query})

    print(result['answer'])
    print(result['context'][0].metadata)

if __name__ == "__main__":
    docs = load_documents()
    vector_store = embed_documents(docs)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    query = input("Enter your question: ")
    answer = retrieve_answer(query, retriever)
    print(answer)
