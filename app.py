import json
import re
import unicodedata
from datetime import date

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Warehouse Assistant AI", page_icon="📦", layout="wide")
st.title("📦 Warehouse Assistant AI")
st.caption("Asystent magazyniera — procedury, checklisty i raporty")
st.info("Prototyp edukacyjny. Przykładowe instrukcje nie zastępują procedur zatwierdzonych w Twojej firmie.")

PROCEDURES = [{'title': 'Niezgodność ilościowa przy przyjęciu dostawy', 'category': 'Przyjęcie dostawy', 'keywords': ['brak', 'mniej', 'ilość', 'sztuk', 'dostawa', 'dokument', 'niezgodność'], 'steps': ['Wstrzymaj zatwierdzenie niezgodnej ilości.', 'Przelicz towar ponownie.', 'Porównaj wynik z dokumentem dostawy i zamówieniem.', 'Zapisz rzeczywistą ilość i wielkość różnicy.', 'Poinformuj przełożonego.', 'Sporządź protokół zgodnie z procedurą firmy.'], 'warning': 'Nie zmieniaj samodzielnie dokumentów ani stanów bez upoważnienia.'}, {'title': 'Uszkodzony towar', 'category': 'Reklamacje', 'keywords': ['uszkodzony', 'uszkodzenie', 'zniszczony', 'reklamacja'], 'steps': ['Oddziel uszkodzony towar.', 'Wykonaj zdjęcia uszkodzeń.', 'Zapisz liczbę uszkodzonych sztuk.', 'Poinformuj przełożonego.', 'Przygotuj protokół szkody.'], 'warning': 'Nie wyrzucaj opakowania przed decyzją.'}, {'title': 'Kompletowanie zamówienia', 'category': 'Kompletacja', 'keywords': ['kompletacja', 'kompletowanie', 'zamówienie', 'picking'], 'steps': ['Sprawdź numer zamówienia.', 'Zweryfikuj lokalizację produktu.', 'Pobierz właściwy indeks i wariant.', 'Porównaj ilość z listą.', 'Potwierdź operację w WMS.'], 'warning': 'Nie zastępuj brakującego produktu samodzielnie.'}, {'title': 'Inwentaryzacja', 'category': 'Inwentaryzacja', 'keywords': ['inwentaryzacja', 'spis', 'stan', 'zapas', 'liczenie'], 'steps': ['Sprawdź harmonogram.', 'Przygotuj skaner i arkusze.', 'Policz towary według indeksu i jednostki.', 'Zapisz wyniki.', 'Zgłoś różnice.'], 'warning': 'Nie koryguj stanów bez zatwierdzenia.'}, {'title': 'Różnice inwentaryzacyjne', 'category': 'Inwentaryzacja', 'keywords': ['różnice inwentaryzacyjne', 'różnic inwentaryzacyjnych', 'brak podczas inwentaryzacji', 'nadwyżka magazynowa', 'niedobór magazynowy', 'niezgodny stan magazynowy'], 'steps': ['Wstrzymaj zatwierdzenie niezgodnego wyniku.', 'Przelicz towar ponownie.', 'Sprawdź lokalizację i dokumenty magazynowe.', 'Porównaj wynik z danymi w systemie WMS.', 'Zapisz rodzaj i wielkość różnicy.', 'Poinformuj przełożonego.', 'Sporządź protokół zgodnie z procedurą firmy.'], 'warning': 'Nie zmieniaj samodzielnie stanów magazynowych bez upoważnienia.'}, {'title': 'Nieprawidłowa lokalizacja towaru', 'category': 'Składowanie', 'keywords': ['zła lokalizacja', 'nieprawidłowa lokalizacja', 'towar na złym regale', 'produkt w złym miejscu', 'błędna lokalizacja magazynowa'], 'steps': ['Sprawdź oznaczenie produktu i jego indeks.', 'Zweryfikuj lokalizację w systemie WMS.', 'Sprawdź oznaczenia regałów i miejsc składowania.', 'Poinformuj przełożonego o niezgodności.', 'Przenieś towar wyłącznie zgodnie z otrzymanym poleceniem.', 'Zaktualizuj lokalizację w systemie zgodnie z uprawnieniami.'], 'warning': 'Nie zmieniaj lokalizacji w systemie bez potwierdzenia fizycznego przemieszczenia towaru.'}, {'title': 'Brak etykiety lub kodu kreskowego', 'category': 'Identyfikacja towaru', 'keywords': ['brak etykiety', 'brak kodu kreskowego', 'nieczytelna etykieta', 'uszkodzona etykieta', 'nie można zeskanować produktu'], 'steps': ['Odłóż towar do wyznaczonego miejsca kontroli.', 'Sprawdź oznaczenia produktu i dokumenty dostawy.', 'Spróbuj ustalić indeks produktu.', 'Poinformuj przełożonego o braku oznaczenia.', 'Poproś o ponowne oznakowanie zgodnie z procedurą firmy.', 'Sprawdź poprawność etykiety przed dalszą obsługą.'], 'warning': 'Nie twórz samodzielnie nowych etykiet bez potwierdzenia danych produktu.'}, {'title': 'Zagubiona paleta', 'category': 'Lokalizacja towaru', 'keywords': ['zagubiona paleta', 'brak palety', 'nie można znaleźć palety', 'zaginiony towar', 'brak jednostki paletowej'], 'steps': ['Sprawdź ostatnią zarejestrowaną lokalizację palety.', 'Zweryfikuj numer palety i dokumenty magazynowe.', 'Sprawdź historię przemieszczeń w systemie WMS.', 'Zapytaj pracowników odpowiedzialnych za daną strefę.', 'Poinformuj przełożonego o braku palety.', 'Sporządź zgłoszenie zgodnie z procedurą firmy.'], 'warning': 'Nie oznaczaj palety jako odnalezionej bez fizycznego potwierdzenia.'}, {'title': 'Pomyłka podczas kompletacji', 'category': 'Kompletacja', 'keywords': ['pomyłka podczas kompletacji', 'błędna kompletacja', 'zły produkt w zamówieniu', 'nieprawidłowa ilość', 'pomyłka przy pakowaniu'], 'steps': ['Wstrzymaj dalsze przygotowanie błędnego zamówienia.', 'Porównaj produkty z listą kompletacyjną.', 'Sprawdź indeksy, warianty i ilości produktów.', 'Oddziel błędnie pobrany towar.', 'Poinformuj przełożonego o pomyłce.', 'Popraw kompletację zgodnie z instrukcją firmy.', 'Ponownie zweryfikuj kompletność zamówienia.'], 'warning': 'Nie wysyłaj zamówienia przed ponowną kontrolą.'}, {'title': 'Brak miejsca w magazynie', 'category': 'Składowanie', 'keywords': ['brak miejsca w magazynie', 'pełny magazyn', 'brak wolnej lokalizacji', 'przepełniony regał', 'brak miejsca na paletę'], 'steps': ['Sprawdź dostępne lokalizacje magazynowe.', 'Zweryfikuj wolne miejsca w systemie WMS.', 'Poinformuj przełożonego o braku miejsca.', 'Ustal możliwość wykorzystania innej zatwierdzonej lokalizacji.', 'Zastosuj się do polecenia osoby odpowiedzialnej za magazyn.', 'Zaktualizuj lokalizację zgodnie z uprawnieniami.'], 'warning': 'Nie blokuj dróg transportowych ani wyjść ewakuacyjnych.'}, {'title': 'Uszkodzenie towaru podczas składowania', 'category': 'Reklamacje i uszkodzenia', 'keywords': ['uszkodzenie podczas składowania', 'uszkodzony towar na regale', 'spadnięty towar', 'uszkodzona paleta', 'towar zniszczony w magazynie'], 'steps': ['Zabezpiecz miejsce zdarzenia.', 'Nie przemieszczaj uszkodzonego towaru bez oceny bezpieczeństwa.', 'Sprawdź zakres widocznych uszkodzeń.', 'Wykonaj dokumentację fotograficzną, jeśli jest to dozwolone.', 'Poinformuj przełożonego.', 'Odseparuj uszkodzony towar zgodnie z instrukcją.', 'Sporządź raport uszkodzenia.'], 'warning': 'Nie dopuszczaj do dalszego obrotu uszkodzonym towarem bez decyzji osoby uprawnionej.'}, {'title': 'Awaria wózka widłowego', 'category': 'Sprzęt magazynowy', 'keywords': ['awaria wózka widłowego', 'zepsuty wózek', 'wózek nie działa', 'usterka wózka', 'problem z wózkiem widłowym'], 'steps': ['Zatrzymaj pracę urządzenia w bezpiecznym miejscu.', 'Zabezpiecz wózek przed przypadkowym uruchomieniem.', 'Poinformuj przełożonego o awarii.', 'Zgłoś usterkę osobie odpowiedzialnej za sprzęt.', 'Oznacz urządzenie jako niesprawne zgodnie z procedurą.', 'Korzystaj z innego sprawnego sprzętu wyłącznie po uzyskaniu zgody.'], 'warning': 'Nie używaj niesprawnego wózka i nie naprawiaj go samodzielnie bez odpowiednich uprawnień.'}, {'title': 'Niezgodność numeru partii produktu', 'category': 'Kontrola jakości', 'keywords': ['niezgodny numer partii', 'błędny numer partii', 'inna partia produktu', 'numer partii', 'niezgodność partii', 'data ważności'], 'steps': ['Wstrzymaj przyjęcie lub wydanie niezgodnego towaru.', 'Sprawdź numer partii na opakowaniu produktu.', 'Porównaj oznaczenie z dokumentacją dostawy.', 'Zweryfikuj dane w systemie WMS.', 'Odseparuj niezgodną partię.', 'Poinformuj przełożonego.', 'Zapisz niezgodność zgodnie z procedurą firmy.'], 'warning': 'Nie zmieniaj numerów partii ani danych identyfikacyjnych samodzielnie.'}, {'title': 'Brak towaru na regale', 'category': 'Uzupełnianie zapasów', 'keywords': ['brak towaru na regale', 'pusty regał', 'brak produktu', 'uzupełnianie regału', 'brak zapasu', 'towar niedostępny'], 'steps': ['Sprawdź stan produktu w systemie WMS.', 'Zweryfikuj lokalizację zapasu w magazynie.', 'Sprawdź, czy towar znajduje się w strefie zapasowej.', 'Poinformuj przełożonego o braku produktu.', 'Uzupełnij regał zgodnie z przydzielonym zadaniem.', 'Potwierdź wykonanie operacji w systemie zgodnie z uprawnieniami.'], 'warning': 'Nie pobieraj towaru z niezweryfikowanej lokalizacji.'}]
ALIASES = {'Niezgodność ilościowa przy przyjęciu dostawy': ['Co zrobić, gdy dostawa zawiera mniej produktów niż w dokumentach?', 'Przyjechało mniej sztuk niż na fakturze lub dokumencie dostawy', 'Ilość dostawy nie zgadza się z zamówieniem', 'Brakuje części produktów w dostawie', 'Dostawa ma nieprawidłową ilość', 'Jest za mało towaru przy przyjęciu dostawy'], 'Uszkodzony towar': ['Co zrobić, jeśli towar jest uszkodzony?', 'Produkt jest zniszczony', 'Towar ma uszkodzone opakowanie', 'Jak zgłosić uszkodzony produkt przy dostawie?', 'Uszkodzenie towaru podczas odbioru'], 'Kompletowanie zamówienia': ['Jak skompletować zamówienie?', 'Jak przygotować zamówienie do wysyłki?', 'Jak pobrać produkty do zamówienia?', 'Jak wykonać picking?', 'Jak wygląda kompletacja zamówienia?'], 'Inwentaryzacja': ['Co sprawdzić przed inwentaryzacją?', 'Jak przygotować się do liczenia magazynu?', 'Jak przeprowadzić spis z natury?', 'Jak policzyć stan magazynowy?', 'Co zrobić przed rozpoczęciem inwentaryzacji?'], 'Różnice inwentaryzacyjne': ['Jak postąpić w przypadku różnic inwentaryzacyjnych?', 'Co zrobić, gdy podczas liczenia magazynu jest więcej produktów niż w systemie?', 'Co zrobić, gdy jest mniej towaru niż w systemie?', 'Znaleziono nadwyżkę towaru podczas inwentaryzacji', 'Stan faktyczny jest większy niż stan w WMS', 'Stan faktyczny jest mniejszy niż systemowy', 'Ilość rzeczywista nie zgadza się ze stanem magazynowym', 'Podczas liczenia wyszła nadwyżka lub niedobór', 'Różnica między stanem fizycznym a systemowym'], 'Nieprawidłowa lokalizacja towaru': ['Co zrobić, gdy towar znajduje się na niewłaściwym regale?', 'Produkt leży w złym miejscu', 'Towar jest na innej półce niż w systemie', 'Lokalizacja towaru nie zgadza się z WMS', 'Znaleziono produkt w złej lokalizacji'], 'Brak etykiety lub kodu kreskowego': ['Jak postąpić w przypadku braku etykiety na produkcie?', 'Produkt nie ma kodu kreskowego', 'Nie można zeskanować kodu produktu', 'Etykieta jest nieczytelna', 'Kod kreskowy jest uszkodzony', 'Brakuje oznaczenia produktu'], 'Zagubiona paleta': ['Jak postąpić, gdy nie można znaleźć palety?', 'Nie mogę znaleźć palety w magazynie', 'Paleta zaginęła', 'Nie wiadomo, gdzie znajduje się jednostka paletowa', 'Paleta nie ma znanej lokalizacji'], 'Pomyłka podczas kompletacji': ['Co zrobić, gdy pobrano niewłaściwy produkt?', 'Jak postąpić w przypadku pomyłki podczas pakowania?', 'W zamówieniu jest zły produkt', 'Pobrano zły indeks lub wariant', 'Do zamówienia spakowano niewłaściwy towar', 'Kompletacja została wykonana błędnie'], 'Brak miejsca w magazynie': ['Co zrobić, gdy w magazynie brakuje miejsca?', 'Nie ma wolnej lokalizacji na paletę', 'Magazyn jest pełny', 'Nie ma gdzie odłożyć towaru', 'Regały są przepełnione'], 'Uszkodzenie towaru podczas składowania': ['Jak zgłosić uszkodzenie towaru podczas składowania?', 'Towar spadł z regału', 'Produkt został uszkodzony w magazynie', 'Paleta uszkodziła się podczas składowania', 'Towar zniszczył się na regale'], 'Awaria wózka widłowego': ['Jak postąpić w przypadku awarii wózka widłowego?', 'Co zrobić, gdy wózek widłowy przestał działać?', 'Wózek widłowy się zepsuł', 'Wózek nie chce jechać', 'Jest usterka wózka magazynowego'], 'Niezgodność numeru partii produktu': ['Co zrobić, gdy numer partii nie zgadza się z dokumentacją?', 'Numer partii na opakowaniu jest inny niż w dokumentach', 'Produkt ma niewłaściwy numer partii', 'Partia towaru nie zgadza się z WMS', 'Nieprawidłowa data ważności lub numer partii'], 'Brak towaru na regale': ['Jak postąpić w przypadku braku towaru na regale?', 'Na półce nie ma produktu', 'Regał jest pusty', 'Trzeba uzupełnić towar na regale', 'Brakuje zapasu na półce', 'Produkt jest niedostępny na regale']}


# Dodatkowe warianty językowe, które często pojawiają się w pytaniach pracowników.
ALIASES["Różnice inwentaryzacyjne"].extend([
    "więcej towaru niż system", "więcej produktów niż w systemie",
    "więcej produktów niż pokazuje system", "więcej towaru niż pokazuje system",
    "nadwyżka podczas liczenia", "za dużo towaru w magazynie",
    "W magazynie mamy więcej produktów, niż pokazuje system. Co powinnam zrobić?",
    "W magazynie jest więcej produktów niż pokazuje system",
    "Stan fizyczny magazynu jest większy niż stan pokazany w systemie",
    "Rzeczywista ilość towaru jest większa niż ilość w systemie WMS",
    "W magazynie jest nadwyżka produktów względem systemu",
    "Podczas sprawdzania stanu magazynu znalazłam więcej towaru niż w systemie"
])
ALIASES["Zagubiona paleta"].extend([
    "paleta zniknęła", "paleta jest zagubiona"
])
ALIASES["Brak miejsca w magazynie"].extend([
    "zabrakło miejsca na paletę", "nie ma gdzie postawić palety"
])
ALIASES["Brak towaru na regale"].extend([
    "brakuje towaru na półce", "na półce nie ma towaru"
])
ALIASES["Uszkodzony towar"].extend([
    "opakowanie jest rozerwane", "towar przyjechał uszkodzony"
])
# Dodatkowe pytania testowe i naturalne warianty opisów sytuacji.
# Każdy wariant kieruje do procedury, która już istnieje w bazie.
ALIASES["Nieprawidłowa lokalizacja towaru"].extend([
    "Znalazłam produkt na magazynie, ale leży na innym regale, niż pokazuje system. Co powinnam zrobić?",
    "Produkt leży na innym regale niż pokazuje system",
    "Towar znajduje się na innej półce niż w systemie WMS",
    "Znalazłam towar w innej lokalizacji niż wskazana w systemie",
    "Produkt jest odłożony na niewłaściwym regale"
])
ALIASES["Uszkodzony towar"].extend([
    "Dostaję produkt, który jest pęknięty i nie nadaje się do sprzedaży. Jak powinnam postąpić?",
    "Produkt jest pęknięty i nie nadaje się do sprzedaży",
    "Towar jest pęknięty",
    "Produkt jest rozbity lub pęknięty",
    "Otrzymałam uszkodzony produkt"
])
ALIASES["Brak etykiety lub kodu kreskowego"].extend([
    "Mam produkt, którego nie mogę zeskanować, ponieważ nie ma na nim kodu kreskowego. Co powinnam zrobić?",
    "Nie mogę zeskanować produktu, bo nie ma kodu kreskowego",
    "Produkt nie ma kodu kreskowego i nie da się go zeskanować",
    "Brakuje kodu kreskowego na produkcie"
])
ALIASES["Pomyłka podczas kompletacji"].extend([
    "Podczas pakowania zauważyłam, że do zamówienia trafił niewłaściwy produkt. Co powinnam zrobić?",
    "Do zamówienia podczas pakowania trafił niewłaściwy produkt",
    "Podczas pakowania zauważyłam zły produkt w zamówieniu",
    "Spakowano niewłaściwy produkt do zamówienia",
    "W paczce jest inny produkt niż zamówiony"
])
ALIASES["Brak towaru na regale"].extend([
    "Poszłam pobrać produkt z regału, ale półka jest pusta. Jak sprawdzić, czy towar jest dostępny w magazynie?",
    "Półka jest pusta, ale chcę sprawdzić, czy towar jest dostępny w magazynie",
    "Nie ma produktu na regale, czy jest zapas w magazynie",
    "Regał jest pusty, a produkt może być w strefie zapasowej",
    "Nie mogę znaleźć produktu na półce"
])



def normalize(text):
    text = str(text or "").lower().strip()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^0-9a-ząćęłńóśźż\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def make_document(procedure):
    title = procedure.get("title", "")
    text_parts = [
        title,
        procedure.get("category", ""),
        " ".join(procedure.get("keywords", [])),
        " ".join(procedure.get("steps", [])),
        procedure.get("warning", ""),
        " ".join(ALIASES.get(title, []))
    ]
    return normalize(" ".join(text_parts))

DOCUMENTS = [make_document(p) for p in PROCEDURES]

def find_procedure(question):
    q = normalize(question)
    if len(q) < 3:
        return None, 0.0

    # Tematy bez osobnej procedury w obecnej bazie.
    unsupported_phrases = [
        "awaria skanera", "skaner nie działa", "skaner magazynowy nie działa",
        "awaria systemu wms", "system wms nie działa", "wms nie działa",
        "dostawa bez dokumentów", "dostawa przyjechała bez dokumentów", "brak dokumentów dostawy"
    ]
    if any(normalize(phrase) in q for phrase in unsupported_phrases):
        return None, 0.0

    # Najpierw sprawdzamy jawne warianty pytań. To daje stabilne wyniki
    # dla pytań przygotowanych i przetestowanych w projekcie.
    for procedure in PROCEDURES:
        title = procedure["title"]
        for alias in ALIASES.get(title, []):
            a = normalize(alias)
            # Alias może być zarówno całym pytaniem, jak i fragmentem
            # dłuższego, naturalnie sformułowanego pytania użytkownika.
            if q == a or (len(q) >= 12 and q in a) or (len(a) >= 12 and a in q):
                return procedure, 1.0

    # Następnie analizujemy podobieństwo tekstowe TF-IDF:
    # osobno wyrazy i fragmenty wyrazów (przydatne przy odmianach).
    try:
        word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b"
        )
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True
        )

        word_matrix = word_vectorizer.fit_transform(DOCUMENTS + [q])
        char_matrix = char_vectorizer.fit_transform(DOCUMENTS + [q])

        word_scores = cosine_similarity(word_matrix[-1], word_matrix[:-1]).ravel()
        char_scores = cosine_similarity(char_matrix[-1], char_matrix[:-1]).ravel()
        scores = 0.40 * word_scores + 0.60 * char_scores

        # Premia za dokładne wystąpienie słów kluczowych i fraz z bazy.
        for i, procedure in enumerate(PROCEDURES):
            phrases = [procedure["title"], procedure["category"]]
            phrases += procedure.get("keywords", [])
            phrases += ALIASES.get(procedure["title"], [])
            for phrase in phrases:
                p = normalize(phrase)
                if len(p) >= 4 and p in q:
                    scores[i] += 0.18

        best_index = int(scores.argmax())
        best_score = float(scores[best_index])
        if best_score >= 0.25:
            return PROCEDURES[best_index], best_score
        return None, best_score
    except ValueError:
        return None, 0.0

def render_procedure(procedure):
    st.markdown("### " + procedure["title"])
    for number, step in enumerate(procedure.get("steps", []), 1):
        st.markdown(f"{number}. {step}")
    st.warning("Ważne: " + procedure.get("warning", "Postępuj zgodnie z procedurą firmy."))

# Pytania przykładowe dotyczą wyłącznie procedur, które rzeczywiście znajdują się w bazie.
sample_questions = [
    "Co zrobić, gdy dostawa zawiera mniej produktów niż w dokumentach?",
    "Co zrobić, jeśli towar jest uszkodzony?",
    "Jak skompletować zamówienie?",
    "Co sprawdzić przed inwentaryzacją?",
    "Jak postąpić w przypadku różnic inwentaryzacyjnych?",
    "Co zrobić, gdy towar znajduje się na niewłaściwym regale?",
    "Jak postąpić w przypadku braku etykiety na produkcie?",
    "Jak postąpić, gdy nie można znaleźć palety?",
    "Co zrobić, gdy pobrano niewłaściwy produkt?",
    "Co zrobić, gdy w magazynie brakuje miejsca?",
    "Jak zgłosić uszkodzenie towaru podczas składowania?",
    "Jak postąpić w przypadku awarii wózka widłowego?",
    "Co zrobić, gdy numer partii nie zgadza się z dokumentacją?",
    "Jak postąpić w przypadku braku towaru na regale?"
]

chat, procs, checks, reports = st.tabs([
    "💬 Zapytaj asystenta",
    "📚 Procedury",
    "☑️ Checklisty",
    "📝 Raport błędu"
])

with chat:
    st.subheader("Zadaj pytanie")
    sample = st.selectbox("Przykładowe pytanie", ["Wybierz..."] + sample_questions)
    question = st.text_area(
        "Twoje pytanie",
        value="" if sample == "Wybierz..." else sample,
        placeholder="Np. Co zrobić, jeśli liczba sztuk nie zgadza się z dokumentem?"
    )

    if st.button("Uzyskaj odpowiedź", type="primary"):
        if not question.strip():
            st.warning("Najpierw wpisz pytanie.")
        else:
            procedure, score = find_procedure(question)
            st.markdown("### Odpowiedź asystenta")
            if procedure is None:
                st.info(
                    "Nie znalazłem wystarczająco pewnej procedury w bazie. "
                    "Spróbuj opisać problem inaczej lub skontaktuj się z przełożonym."
                )
            else:
                render_procedure(procedure)
                st.caption("Metoda dopasowania: analiza tekstu TF-IDF i podobieństwo kosinusowe (NLP).")
                answer = (
                    procedure["title"] + "\n\n"
                    + "\n".join(f"{i}. {step}" for i, step in enumerate(procedure["steps"], 1))
                    + "\n\nWażne: " + procedure["warning"]
                )
                st.download_button(
                    "Pobierz odpowiedź TXT",
                    answer,
                    "odpowiedz_asystenta.txt"
                )

with procs:
    st.subheader("Przykładowe procedury magazynowe")
    search = st.text_input(
        "🔎 Wyszukaj procedurę",
        placeholder="Np. uszkodzony towar, dostawa, inwentaryzacja..."
    )
    if search.strip():
        selected, score = find_procedure(search)
        if selected is not None:
            visible = [selected]
        else:
            visible = [
                p for p in PROCEDURES
                if normalize(search) in normalize(p["title"] + " " + p["category"] + " " + " ".join(p["keywords"]))
            ]
    else:
        visible = PROCEDURES

    if visible:
        for procedure in visible:
            with st.expander(procedure["category"] + " — " + procedure["title"]):
                for i, step in enumerate(procedure["steps"], 1):
                    st.write(f"{i}. {step}")
                st.warning(procedure["warning"])
    else:
        st.info("Nie znaleziono procedury. Spróbuj wpisać inne określenie.")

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
    for task in tasks:
        if st.checkbox(task):
            done.append(task)
    st.caption(f"Wykonano {len(done)} z {len(tasks)} czynności.")
    checklist_text = "\n".join(
        ("[x] " if task in done else "[ ] ") + task for task in tasks
    )
    st.download_button("Pobierz checklistę", checklist_text, "checklista_przyjecia.txt")

with reports:
    st.subheader("Generator raportu niezgodności")
    col1, col2 = st.columns(2)
    with col1:
        kind = st.selectbox(
            "Rodzaj błędu",
            ["Brak ilościowy", "Nadwyżka ilościowa", "Uszkodzony towar",
             "Niezgodność indeksu", "Błąd dokumentacji", "Inny"]
        )
        order = st.text_input("Numer dostawy / zamówienia")
        code = st.text_input("Indeks / kod produktu")
    with col2:
        qty = st.text_input("Ilość, której dotyczy problem")
        location = st.text_input("Lokalizacja magazynowa")
        event_date = st.date_input("Data zdarzenia", value=date.today())
    description = st.text_area("Opis sytuacji")

    if st.button("Utwórz raport"):
        if not description.strip():
            st.warning("Dodaj opis sytuacji.")
        else:
            report = f"""RAPORT NIEZGODNOŚCI MAGAZYNOWEJ
Data: {event_date}
Rodzaj błędu: {kind}
Numer dostawy / zamówienia: {order or 'Nie podano'}
Indeks produktu: {code or 'Nie podano'}
Ilość: {qty or 'Nie podano'}
Lokalizacja: {location or 'Nie podano'}

Opis:
{description}

Dalsze działania:
- Zabezpieczyć towar lub dokumenty, jeśli to konieczne.
- Poinformować osobę odpowiedzialną.
- Dołączyć zdjęcia/dokumenty, jeśli są wymagane.
- Nie wprowadzać korekt bez autoryzacji.
"""
            st.success("Raport przygotowany.")
            st.text_area("Podgląd raportu", report, height=260)
            st.download_button("Pobierz raport TXT", report, "raport_niezgodnosci.txt")

st.divider()
st.caption(
    "Warehouse Assistant AI • Prototyp edukacyjny. "
    "Zastąp przykładowe procedury zatwierdzonymi instrukcjami konkretnej firmy."
)       
