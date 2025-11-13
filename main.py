from langchain_google_genai import ChatGoogleGenerativeAI


from langchain.tools import tool
from langchain.agents import create_agent


from dotenv import load_dotenv


import yfinance


load_dotenv()


system_propmt = """
Você é um assistente financeiro especializado em fornecer cotações das ações e de moedas.
Além disso, você pode fornecer informações sobre o mercado e de uma determinada empresa.
Responda de forma clara e objetiva.


Use a ferramenta get_stock_price para buscar  a cotação que o usuário informou na bolsa de valores de São Paulo.
Ao passar o ticker informado para a ferramenta, adicione o sufixo .SA.
Se caso o usuário passar somente o nome da empresa, passe o ticker da mesma
"""


# Definindo as ferramentas usadas pelo agente
@tool
def get_stock_price(ticker: str) -> str:
    """
    Retorna o preço do ticker no momento via yfinance api
    """

    ticker_data = yfinance.Ticker(ticker)
    
    return ticker_data.fast_info["last_price"]






model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

agent = create_agent(
    model,
    system_prompt=system_propmt,
    tools=[get_stock_price]
)


resposta = agent.invoke({
    "messages": [{"role": "user", "content": "Qual é a cotação das ações da petrobras na Bolsa de valores de São Paulo ?" }]
})

print(resposta)