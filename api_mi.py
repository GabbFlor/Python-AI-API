import joblib
import pandas as pd
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel

class InputData(BaseModel):
    buying: float
    maint: float
    lug_boot: float
    safety: float
    doors_2: int
    doors_3: int
    doors_4: int
    doors_5more: int
    persons_2: int
    persons_4: int
    persons_more: int

app = FastAPI()

# Nesse endpoint ele usa o "InputData" como uma espécie de DTO para filtrar as entradas
@app.post('/api/')
async def recive_data(data: InputData):
    # 1 - Resgata os arquivos de scalonamento e o modelo para usar
    pre_path = "scaler.pkl"
    modelo_path = "modelo_SVM.pkl"
    scaler = joblib.load(pre_path)
    modelo = joblib.load(modelo_path)

    # 2 - Criando um dicionario com os valores
    dado = {}
    dado['buying'] = [data.buying]
    dado['maint'] = [data.maint]
    dado['lug_boot'] = [data.lug_boot]
    dado['safety'] = [data.safety]
    dado['doors_2'] = [data.doors_2]
    dado['doors_3'] = [data.doors_3]
    dado['doors_4'] = [data.doors_4]
    dado['doors_5more'] = [data.doors_5more]
    dado['persons_2'] = [data.persons_2]
    dado['persons_4'] = [data.persons_4]
    dado['persons_more'] = [data.persons_more]

    # 3 - Transformando em dataframe
    dado_previsao = pd.DataFrame(dado)

    # 4 - Ajustando escala dos dados
    dado_previsao = scaler.transform(dado_previsao)

    # 5 - Fazendo a previsão
    res = modelo.predict(dado_previsao)

    return {"previsao": res[0]}

uvicorn.run(app, host='127.0.0.1', port=8000)