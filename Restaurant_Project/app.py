import streamlit as st
import pandas as pd
import numpy as np
from database import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout="wide")

# ---------------- INIT ----------------
create_table()

if "loaded" not in st.session_state:
    load_csv_to_db("data.csv")
    st.session_state.loaded = True

# ---------------- LOGIN ----------------
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.title("Restaurant Recommendation System")

    mode = st.selectbox("Login / Signup", ["Login", "Signup"])
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Submit"):
        if mode == "Login":
            if login_user(username, password):
                st.session_state.user = username
                st.rerun()
            else:
                st.error("Invalid credentials")
        else:
            if create_user(username, password):
                st.success("Account created")
            else:
                st.error("User already exists")
    st.stop()

# ---------------- LOAD DATA ----------------
df = get_data()

# 🔴 FIX: reset index for TF-IDF alignment
df = df.drop_duplicates(subset=["name", "city"]).reset_index(drop=True)
df["cuisine"] = df["cuisine"].fillna("")

bookings = get_user_bookings(st.session_state.user)

# ---------------- TF-IDF ----------------
df["features"] = df["cuisine"] + " " + df["city"]
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["features"])
content_sim = cosine_similarity(tfidf_matrix)

# ---------------- COLLAB FILTER ----------------
if not bookings.empty:
    user_matrix = pd.pivot_table(
        bookings,
        index="username",
        columns="restaurant",
        values="people",
        aggfunc="sum"
    ).fillna(0)

    user_sim = cosine_similarity(user_matrix)
    user_sim_df = pd.DataFrame(user_sim, index=user_matrix.index, columns=user_matrix.index)

    def get_collab_score(rest_name):
        if st.session_state.user not in user_matrix.index:
            return 0

        sim_users = user_sim_df[st.session_state.user].sort_values(ascending=False)[1:3]
        score = 0
        for u in sim_users.index:
            if rest_name in user_matrix.columns:
                score += user_matrix.loc[u, rest_name]
        return score
else:
    def get_collab_score(x):
        return 0

# ---------------- HYBRID SCORE ----------------
def compute_score(i):
    row = df.iloc[i]

    rating = row["rating"] / 5
    sim_score = np.mean(content_sim[i])
    collab = get_collab_score(row["name"])
    price_score = 1 - (row["cost"] / df["cost"].max())
    trend = 1 if row["rating"] > 4 else 0.5

    return (0.4*rating + 0.2*sim_score + 0.2*price_score + 0.2*trend + 0.1*collab)

df["score"] = [compute_score(i) for i in range(len(df))]
df = df.sort_values(by="score", ascending=False).reset_index(drop=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Analytics"])

# ================= HOME =================
if page == "Home":

    st.sidebar.header("Filters")

    city_filter = st.sidebar.selectbox("City", ["ALL"] + sorted(df["city"].unique()))

    cuisines = sorted({c.strip() for val in df["cuisine"] for c in val.split(",")})
    cuisine_filter = st.sidebar.multiselect("Cuisine", cuisines)

    min_price = st.sidebar.number_input("Min Price", int(df["cost"].min()), int(df["cost"].max()), int(df["cost"].min()))
    max_price = st.sidebar.number_input("Max Price", int(df["cost"].min()), int(df["cost"].max()), int(df["cost"].max()))

    rating_filter = st.sidebar.slider("Min Rating", 0.0, 5.0, 3.0)

    filtered = df.copy()

    if city_filter != "ALL":
        filtered = filtered[filtered["city"] == city_filter]

    if cuisine_filter:
        filtered = filtered[
            filtered["cuisine"].apply(lambda x: any(c.lower() in x.lower() for c in cuisine_filter))
        ]

    filtered = filtered[(filtered["cost"] >= min_price) & (filtered["cost"] <= max_price)]
    filtered = filtered[filtered["rating"] >= rating_filter]

    st.title("🍽️ Restaurant Recommendation System")
    st.subheader(f"Welcome {st.session_state.user}")

    for idx, row in filtered.head(10).iterrows():

        col1, col2 = st.columns([1,2])

        with col1:
            st.image(f"https://source.unsplash.com/400x200/?food,{row['cuisine'].split(',')[0]}")

        with col2:
            st.markdown(f"### {row['name']}")
            st.write(f"⭐ {row['rating']} | ₹{row['cost']} | 📍 {row['city']}")
            st.write(f"Score: {round(row['score'],2)}")

            with st.expander("📅 Book Table"):
                date = st.date_input("Date", key=f"d{idx}")
                time = st.selectbox("Time", ["12:00","13:00","19:00","20:00"], key=f"t{idx}")
                people = st.number_input("People", 1, 10, key=f"p{idx}")

                if st.button("Book", key=f"b{idx}"):
                    if insert_booking(st.session_state.user, row["name"], row["city"], str(date), time, people):
                        st.success("Booked")
                    else:
                        st.error("Slot full")

    st.subheader("📖 My Bookings")
    st.dataframe(bookings)

# ================= ANALYTICS =================
else:

    st.title("📊 Analytics Dashboard")

    # -------- USER ANALYTICS --------
    if bookings.empty:
        st.warning("No bookings yet")
    else:
        st.subheader("📈 Your Booking Insights")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Bookings", len(bookings))
        col2.metric("Restaurants Tried", bookings["restaurant"].nunique())
        col3.metric("Fav Time", bookings["time"].mode()[0])

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🍽️ Top Restaurants")
            st.bar_chart(bookings["restaurant"].value_counts())

        with col2:
            st.subheader("⏰ Booking Pattern")
            st.line_chart(bookings["time"].value_counts().sort_index())

        st.subheader("📖 Booking History")
        st.dataframe(bookings)

    st.markdown("---")

    # -------- ADVANCED ML ANALYTICS --------
    st.subheader("🤖 Advanced Data Insights")

    # KMeans
    kmeans = KMeans(n_clusters=3, random_state=0)
    df["cluster"] = kmeans.fit_predict(df[["cost","rating"]])

    fig1, ax1 = plt.subplots()
    sns.scatterplot(data=df, x="cost", y="rating", hue="cluster", ax=ax1)
    ax1.set_title("Restaurant Segmentation")
    st.pyplot(fig1)

    # Regression
    X = df[["cost"]]
    y = df["rating"]
    model = LinearRegression().fit(X,y)
    preds = model.predict(X)

    fig2, ax2 = plt.subplots()
    ax2.scatter(df["cost"], df["rating"], alpha=0.3)
    ax2.plot(df["cost"], preds, color="red")
    ax2.set_title("Cost vs Rating Trend")
    st.pyplot(fig2)

    # Heatmap
    df["primary"] = df["cuisine"].apply(lambda x: x.split(",")[0])
    pivot = pd.pivot_table(df, values="rating", index="city", columns="primary")

    fig3, ax3 = plt.subplots(figsize=(10,5))
    sns.heatmap(pivot, cmap="coolwarm", ax=ax3)
    ax3.set_title("City vs Cuisine Heatmap")
    st.pyplot(fig3)