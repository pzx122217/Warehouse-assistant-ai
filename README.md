# Warehouse Assistant AI
Prototyp edukacyjny asystenta magazyniera w Pythonie i Streamlit.

## Funkcje
- chatbot odpowiadający na podstawie przykładowych procedur,
- baza procedur magazynowych,
- checklista przyjęcia dostawy,
- generator raportu niezgodności,
- opcjonalna integracja z API OpenAI.

## Uruchomienie (Python 3.10+)
```bash
python -m venv .venv
```
Windows:
```powershell
.venv\\Scripts\\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```
Następnie:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Opcjonalne AI API
Ustaw `OPENAI_API_KEY` jako zmienną środowiskową. Opcjonalnie ustaw `OPENAI_MODEL` na model dostępny na Twoim koncie.

Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="TWÓJ_KLUCZ"
streamlit run app.py
```
macOS/Linux:
```bash
export OPENAI_API_KEY="TWÓJ_KLUCZ"
streamlit run app.py
```
Nigdy nie umieszczaj klucza API w publicznym repozytorium. Przy wdrożeniu online użyj Secrets hostingu.

## Pliki
- `app.py` — aplikacja,
- `requirements.txt` — biblioteki,
- `procedures.json` — przykładowe procedury,
- `.gitignore` — pliki wykluczone z repozytorium,
- `README.md` — instrukcja.

**Ważne:** przykładowe procedury wymagają zatwierdzenia i dostosowania do zasad konkretnego magazynu.
