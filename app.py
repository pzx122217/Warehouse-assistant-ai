import json, os
from datetime import date
import streamlit as st

st.set_page_config(page_title="Warehouse Assistant AI", page_icon="📦", layout="wide")
st.title("📦 Warehouse Assistant AI")
st.caption("Asystent magazyniera — procedury, checklisty i raporty")
st.info("Prototyp edukacyjny. Przykładowe instrukcje nie zastępują procedur zatwierdzonych w Twojej firmie.")

DEFAULT = [
 {"title":"Niezgodność ilościowa przy przyjęciu dostawy","category":"Przyjęcie dostawy","keywords":["brak","mniej","ilość","sztuk","dostawa","dokument","niezgodność"],"steps":["Wstrzymaj zatwierdzenie niezgodnej ilości w systemie.","Przelicz towar ponownie, najlepiej z drugim pracownikiem.","Porównaj wynik z dokumentem dostawy i zamówieniem.","Zapisz rzeczywistą ilość i wielkość różnicy.","Poinformuj przełożonego lub osobę odpowiedzialną za dostawę.","Sporządź protokół niezgodności zgodnie z procedurą firmy."],"warning":"Nie zmieniaj samodzielnie dokumentów ani stanów magazynowych bez upoważnienia."},
 {"title":"Uszkodzony towar podczas dostawy","category":"Reklamacje i uszkodzenia","keywords":["uszkodzony","uszkodzenie","zniszczony","opakowanie","reklamacja"],"steps":["Oddziel uszkodzony towar od pełnowartościowego.","Wykonaj zdjęcia uszkodzeń i opakowania.","Zapisz liczbę uszkodzonych sztuk.","Poinformuj przełożonego.","Przygotuj protokół szkody zgodnie z procedurą firmy."],"warning":"Nie wyrzucaj opakowania ani nie utylizuj towaru przed otrzymaniem decyzji."},
 {"title":"Kompletowanie zamówienia","category":"Kompletacja","keywords":["kompletacja","kompletowanie","zamówienie","picking"],"steps":["Sprawdź numer zamówienia.","Zweryfikuj lokalizację produktu w systemie.","Pobierz właściwy indeks i wariant.","Porównaj ilość z listą kompletacyjną.","Potwierdź operację zgodnie z instrukcją WMS."],"warning":"Nie zastępuj brakującego produktu samodzielnie."},
 {"title":"Przygotowanie do inwentaryzacji","category":"Inwentaryzacja","keywords":["inwentaryzacja","spis","stan","zapas","liczenie"],"steps":["Zapoznaj się z harmonogramem.","Przygotuj skaner i arkusze spisowe.","Policz towary według indeksu i jednostki.","Zapisz wyniki zgodnie z zasadami firmy.","Zgłoś różnice do weryfikacji."],"warning":"Nie koryguj stanów magazynowych bez zatwierdzenia."}
]
def load_data():
    try:
        with open("procedures.json", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list) and len(data) > 0:
            return data
        return DEFAULT
    except Exception:
        return DEFAULT
procedures=load_data()

def matches_for(q):
 q=q.lower()
 found=[]
 for p in procedures:
  score=sum(k in q for k in p.get("keywords",[]))
  if score: found.append((score,p))
 return [p for _,p in sorted(found,key=lambda x:x[0],reverse=True)[:2]]

def local_reply(q):
 found=matches_for(q)
 if not found:
  return "Nie znalazłem pasującej procedury w przykładowej bazie. Doprecyzuj pytanie lub skontaktuj się z przełożonym.", found
 parts=[]
 for p in found:
  parts.append("### "+p["title"]+"\n"+"\n".join(f"{i}. {s}" for i,s in enumerate(p["steps"],1))+"\n\n**Ważne:** "+p["warning"])
 return "\n\n---\n\n".join(parts),found

def ai_reply(q, context):
 key=os.getenv("OPENAI_API_KEY")
 if not key: return None,"Nie skonfigurowano OPENAI_API_KEY — pokazuję odpowiedź z lokalnej bazy procedur."
 try:
  from openai import OpenAI
  client=OpenAI(api_key=key)
  result=client.responses.create(
   model=os.getenv("OPENAI_MODEL","gpt-5"),
   instructions=("Jesteś Warehouse Assistant AI. Odpowiadaj po polsku, jasno i krok po kroku. "
   "Korzystaj z przekazanych procedur, nie wymyślaj zasad firmy. Jeśli brakuje informacji, powiedz to "
   "i skieruj pracownika do przełożonego lub oficjalnej instrukcji. Nie zalecaj zmian stanów ani dokumentów bez uprawnień."),
   input="Dostępne procedury:\n"+json.dumps(context,ensure_ascii=False)+"\n\nPytanie pracownika: "+q)
  return result.output_text,None
 except Exception as e: return None,"Połączenie z AI nie powiodło się ("+type(e).__name__+"). Pokazuję odpowiedź lokalną."

chat,procs,checks,reports=st.tabs(["💬 Zapytaj asystenta","📚 Procedury","☑️ Checklisty","📝 Raport błędu"])
with chat:
 st.subheader("Zadaj pytanie")
 examples=["Co zrobić, gdy dostawa zawiera mniej produktów niż w dokumentach?","Co zrobić, jeśli towar jest uszkodzony?","Jak skompletować zamówienie?","Co sprawdzić przed inwentaryzacją?"]
 sample=st.selectbox("Przykładowe pytanie",["Wybierz…"]+examples)
 q=st.text_area("Twoje pytanie",value="" if sample=="Wybierz…" else sample,placeholder="Np. Co zrobić, jeśli liczba sztuk nie zgadza się z dokumentem?")
 use_ai=st.toggle("Użyj AI API, jeśli klucz jest skonfigurowany",value=True)
 if st.button("Uzyskaj odpowiedź",type="primary"):
  if not q.strip(): st.warning("Najpierw wpisz pytanie.")
  else:
   local,found=local_reply(q)
   answer,note=ai_reply(q,found if found else procedures) if use_ai else (None,None)
   st.markdown("### Odpowiedź asystenta")
   if note: st.caption(note)
   st.markdown(answer or local)
   st.download_button("Pobierz odpowiedź TXT",answer or local,"odpowiedz_asystenta.txt")
  with procs:
    st.subheader("Przykładowe procedury magazynowe")
 search = st.text_input(
        "🔎 Wyszukaj procedurę",
        placeholder="Np. uszkodzony towar, dostawa, inwentaryzacja..."
    )
 filtered = procedures
 if search.strip():
        phrase = search.lower()
        filtered = [
            p for p in procedures
            if phrase in p["title"].lower()
            or phrase in p["category"].lower()
            or any(phrase in k.lower() for k in p.get("keywords", []))
        ]
  
        if filtered:
            for p in filtered:
                with st.expander(p["category"] + " — " + p["title"]):
                    for i, step in enumerate(p["steps"], 1):
                        st.write(f"{i}. {step}")
                    st.warning(p["warning"])
        else:
            st.info("Nie znaleziono procedury. Spróbuj wpisać inne słowo.")
with checks:
    st.subheader("Checklista przed przyjęciem dostawy")

    tasks = [
        "Sprawdź numer dostawy i dokumenty.",
        "Zweryfikuj stan opakowań.",
        "Porównaj indeksy produktów z dokumentem.",
        "Przelicz ilości i sprawdź jednostki miary.",
        "Odnotuj braki, nadwyżki lub uszkodzenia.",
        "Zgłoś niezgodności przełożonemu.",
        "Zatwierdź przyjęcie zgodnie z uprawnieniami."
    ]

    done = []

    for t in tasks:
        if st.checkbox(t):
            done.append(t)

    st.caption(
        f"Wykonano {len(done)} z {len(tasks)} czynności."
    )

    st.download_button(
        "Pobierz checklistę",
        "\n".join(
            ("[x] " if t in done else "[ ] ") + t
            for t in tasks
        ),
        "checklista_przyjecia.txt"
    )

 
with reports:
 st.subheader("Generator raportu niezgodności")
 c1,c2=st.columns(2)
 with c1:
  kind=st.selectbox("Rodzaj błędu",["Brak ilościowy","Nadwyżka ilościowa","Uszkodzony towar","Niezgodność indeksu","Błąd dokumentacji","Inny"])
  order=st.text_input("Numer dostawy / zamówienia")
  code=st.text_input("Indeks / kod produktu")
 with c2:
  qty=st.text_input("Ilość, której dotyczy problem")
  loc=st.text_input("Lokalizacja magazynowa")
  when=st.date_input("Data zdarzenia",value=date.today())
 desc=st.text_area("Opis sytuacji")
 if st.button("Utwórz raport"):
  if not desc.strip(): st.warning("Dodaj opis sytuacji.")
  else:
   report=f"""RAPORT NIEZGODNOŚCI MAGAZYNOWEJ
Data: {when}
Rodzaj błędu: {kind}
Numer dostawy / zamówienia: {order or 'Nie podano'}
Indeks produktu: {code or 'Nie podano'}
Ilość: {qty or 'Nie podano'}
Lokalizacja: {loc or 'Nie podano'}

Opis:
{desc}

Dalsze działania:
- Zabezpieczyć towar lub dokumenty, jeśli to konieczne.
- Poinformować osobę odpowiedzialną.
- Dołączyć zdjęcia/dokumenty, jeśli są wymagane.
- Nie wprowadzać korekt bez autoryzacji.
"""
   st.success("Raport przygotowany.")
   st.text_area("Podgląd raportu",report,height=260)
   st.download_button("Pobierz raport TXT",report,"raport_niezgodnosci.txt")
st.divider()
st.caption("Warehouse Assistant AI • Prototyp edukacyjny. Zastąp przykładowe procedury zatwierdzonymi instrukcjami konkretnej firmy.")
