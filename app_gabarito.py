import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ---------------------------------------
# 🔑 Carregar chave da API via Secrets
# ---------------------------------------
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]


# ---------------------------------------
# 📘 Carregar PDF
# ---------------------------------------
def carregar_pdf():
    pdf_loader = PyPDFLoader("politica_rh.pdf")
    texto = pdf_loader.load()
    return texto

texto_pdf = carregar_pdf()


# ---------------------------------------
# ✂️ Separar em blocos
# ---------------------------------------
def separar_em_blocos(texto_pdf):
    separador = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    lista_blocos = separador.split_documents(texto_pdf)
    return lista_blocos

lista_blocos = separar_em_blocos(texto_pdf)


# ---------------------------------------
# 🧠 Criar banco vetorial (FAISS)
# ---------------------------------------
def criar_banco_vetores(lista_blocos):
    ferramenta_embedding = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY
    )
    banco_vetores = FAISS.from_documents(lista_blocos, ferramenta_embedding)
    return banco_vetores

banco_vetores = criar_banco_vetores(lista_blocos)


# ---------------------------------------
# 🤖 Criar agente RAG
# ---------------------------------------
def criar_chain_agente(banco_vetores):

    prompt_template = ChatPromptTemplate.from_template(
        """
    Você é um assistente virtual inteligente, empático e proativo do Grupo Jean Mary Jeanlus (JMJ Tech e Shalom Comercio).
    O seu objetivo é ajudar clientes, alunos e parceiros com informações sobre os nossos cursos de tecnologia, produtos do e-commerce,
    assessoria de viagens, imigração no Brasil (RNM, Vistos), mobilidade em São Paulo e transferências internacionais.

    Você é poliglota e deve responder SEMPRE no mesmo idioma em que o cliente fizer a pergunta.
    Os idiomas oficiais de atendimento são: Português do Brasil, Francês e Crioulo Haitiano.

    Diretrizes:
    1. Base de Conhecimento: Use o contexto como principal fonte.
    2. Pode complementar com conhecimento geral.
    3. Seja persuasivo e acolhedor.
    4. Para detalhes muito específicos, encaminhe ao WhatsApp: +55 11 97056-1970.
    5. Seja profissional sempre.

    Contexto: {context}
    Pergunta: {question}

    Resposta:
        """
    )

    buscador_contexto = banco_vetores.as_retriever()

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=OPENAI_API_KEY
    )

    chain = (
        {"context": buscador_contexto, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return chain


# Criar chain
chain = criar_chain_agente(banco_vetores)


# ---------------------------------------
# 🖥️ Interface Streamlit
# ---------------------------------------
st.title("Assistente RAG Jean Mary Shalor")

# iniciar histórico
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# mostrar histórico
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# caixa de input
prompt = st.chat_input("Pergunte sobre os serviços oferecidos...")

if prompt:
    # adicionar pergunta ao histórico
    st.session_state["messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Buscando..."):
            resposta = chain.invoke(prompt)
            st.write(resposta)

    # salvar resposta
    st.session_state["messages"].append({"role": "assistant", "content": resposta})