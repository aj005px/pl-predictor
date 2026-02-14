import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# --- 1. PL THEME & CSS ---
st.set_page_config(page_title="PL Predictor", layout="wide")

st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #38003c 0%, #1a001c 100%);
        color: white;
    }
    /* Official PL Green for text and buttons */
    h1, h2, h3, label { color: #00ff85 !important; }

    div.stButton > button {
        background-color: #00ff85;
        color: #38003c;
        font-weight: bold;
        border: none;
        height: 3.5em;
        width: 100%;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background-color: #00cc6a;
        transform: scale(1.02);
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA & MODEL (Your Original Logic) ---
df = pd.read_csv("results.csv", encoding="latin1")
logo_df = pd.read_csv("logo.csv")

le_home = LabelEncoder()
df['HomeTeam_num'] = le_home.fit_transform(df['HomeTeam'])
le_away = LabelEncoder()
df['AwayTeam_num'] = le_away.fit_transform(df['AwayTeam'])

x = df[['HomeTeam_num','AwayTeam_num']]
y = df['FTR']

imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(x), columns=x.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# --- 3. FRONT END INTERFACE ---
# Using the high-contrast white lion head logo
st.image("https://upload.wikimedia.org/wikipedia/en/f/f2/Premier_League_Logo.svg", width=120)
st.title("Premier League Match Predictor")

col1, col2, col3 = st.columns([2, 1, 2])

with col1:
    st.subheader("Home")
    home_sel = st.selectbox("Select Home Team", sorted(df['HomeTeam'].unique()))
    h_url = logo_df[logo_df['Team'] == home_sel]['LogoURL'].values[0]
    st.image(h_url, width=150)

with col3:
    st.subheader("Away")
    away_sel = st.selectbox("Select Away Team", sorted(df['AwayTeam'].unique()))
    a_url = logo_df[logo_df['Team'] == away_sel]['LogoURL'].values[0]
    st.image(a_url, width=150)

with col2:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    if st.button("KICK OFF"):
        # The 2D Array [[ ]] Tax
        h_idx = le_home.transform([home_sel])
        a_idx = le_away.transform([away_sel])

        # The [0] Unwrapping Result
        prediction = model.predict([[h_idx[0], a_idx[0]]])[0]

        # Displaying Results
        st.markdown("### Result")
        if prediction == 'H':
            st.success(f" {home_sel} Win")
        elif prediction == 'A':
            st.success(f" {away_sel} Win")
        else:
            st.info("It's a Draw")
