import streamlit as st
import pandas as pd
import pickle


st.title('Covid Classification')

# ----------load model===========
dbfile=open("Covid_Classification.pickle",'rb')
model = pickle.load(dbfile)

#-------------------------------mapping-----------------
# sex_map = {"Male":1,"Female":0}
Known_contact_map = {"Abroad":0,"Contact with confirmed":1,"Other":2}
result_map = {1:"Positive",0:"Negative"}

# ------------------------------------taking data from user-------------

Cough_symptoms= st.selectbox("Cough Symptoms ", [True,False])
Fever         = st.selectbox("Fever", [True,False])
Sore_throat   = st.selectbox("Sore Throat", [True, False])
Shortness_of_breath =   st.selectbox("Shortness_of_breath", [True,False])
Headache = st.selectbox("Headache", [True,False])
Known_contact=st.selectbox("Known_contact?", ["Abroad","Contact with confirmed","Other"])
Known_contact_data = Known_contact_map[Known_contact]

# ------------------creating dataframe-------------

if st.button("Predict"):
    df = pd.DataFrame(
        {
            "Cough_symptoms":[Cough_symptoms],
            "Fever":[Fever],
            "Sore_throat":[Sore_throat],
            "Shortness_of_breath":[Shortness_of_breath],
            "Headache":[Headache],
            "Known_contact":[Known_contact_data]
        }
    )
    st.write(df)
    result = model.predict(df)[0] #why 0? result is in the form of numpy array
    st.write("The predicted Category=",result_map[result])
