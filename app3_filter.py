import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

universities = [
    {"name": "Stanford University", "ranking": 2, "tuition_fees": 50000, "specialization": "Computer Science"},
    {"name": "University of Oxford", "ranking": 4, "tuition_fees": 45000, "specialization": "Data Science"},
    {"name": "University of Toronto", "ranking": 8, "tuition_fees": 30000, "specialization": "AI and Robotics"},
    {"name": "Technical University of Munich", "ranking": 5, "tuition_fees": 1200, "specialization": "Computer Science"},
    {"name": "University of Melbourne", "ranking": 3, "tuition_fees": 35000, "specialization": "Biomedical Engineering"},
    {"name": "ETH Zurich", "ranking": 7, "tuition_fees": 11600, "specialization": "Electrical Engineering"},
    {"name": "National University of Singapore", "ranking": 6, "tuition_fees": 25000, "specialization": "Information Systems"},
    {"name": "University of Tokyo", "ranking": 9, "tuition_fees": 40000, "specialization": "Physics"},
    {"name": "McGill University", "ranking": 10, "tuition_fees": 22000, "specialization": "Civil Engineering"},
    {"name": "USA University", "ranking": 1, "tuition_fees": 40000, "specialization": "Data Science"}
]

university_df = pd.DataFrame(universities)

# ---------------------------
# Recommendation function 
# ---------------------------
def recommend_universities(student_pref, university_df, top_n=3, threshold=0.30):

    filtered_df = university_df[
        (university_df["specialization"] == student_pref["specialization"].iloc[0]) &
        (university_df["tuition_fees"] <= student_pref["tuition_fees"].iloc[0])
    ]

    if filtered_df.empty:
        return pd.DataFrame()  # nothing matches filter

   
    combined = pd.concat([student_pref, filtered_df.drop(columns=["name"])], ignore_index=True)

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(combined[["specialization"]])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(["specialization"]))
    combined_encoded = pd.concat([combined.drop(columns=["specialization"]).reset_index(drop=True), encoded_df], axis=1)

    scaler = MinMaxScaler()
    combined_encoded[["tuition_fees", "ranking"]] = scaler.fit_transform(combined_encoded[["tuition_fees", "ranking"]])

    student_vector = combined_encoded.iloc[0].values.reshape(1, -1)
    university_vectors = combined_encoded.iloc[1:].values

    similarity_scores = cosine_similarity(student_vector, university_vectors)

    result = filtered_df.reset_index(drop=True).copy()
    result["similarity"] = similarity_scores[0]

 
    final = result[result["similarity"] >= threshold].sort_values(by="similarity", ascending=False).head(top_n)

    return final

st.title("Vidysea :: University Recommendation System")

tuition_fees = st.number_input(" Enter your budget (USD)", min_value=1000, max_value=100000, value=50000, step=1000)
ranking = st.slider("Preferred Ranking (1 = best)", 1, 10, 3)
specialization = st.selectbox("Select Specialization", [
    "Computer Science", "AI and Robotics", "Data Science",
    "Information Systems", "Biomedical Engineering", 
    "Electrical Engineering", "Civil Engineering", "Physics"
])

if st.button("Get Recommendations"):
    student_pref = pd.DataFrame({
        "tuition_fees": [tuition_fees],
        "ranking": [ranking],
        "specialization": [specialization]
    })

    recommendations = recommend_universities(student_pref, university_df, top_n=3, threshold=0.30)
    if recommendations.empty:
        st.error("No universities found matching specialization and Tuition fees please refine your search criteria.")
    else:
        st.subheader("Top Recommended Universities")
        st.table(recommendations[["name", "tuition_fees", "ranking", "specialization", "similarity"]])
