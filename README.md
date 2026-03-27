# CardioLab Web App

Aplicacao web baseada nos notebooks do diretorio para predicao de risco em tres modulos:

- AVC (input manual)
- DAC (input manual)
- Arritmia (selecao de amostra de exemplo)
- Painel comparativo com tabela e grafico de probabilidades
- Gerador de dados sample para testes

## Como executar

1. Instale as dependencias:

```bash
pip install -r requirements.txt
```

2. Rode o app:

```bash
streamlit run app.py
```

3. Abra o navegador no endereco exibido pelo Streamlit (normalmente http://localhost:8501).

## Observacoes

- O objetivo do app e academico.
- As predicoes nao devem ser usadas para decisao clinica real.
