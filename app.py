import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="学生成绩预测系统", page_icon="")

@st.cache_resource
def load_models():
    def path(filename):
        if os.path.exists(os.path.join("models", filename)):
            return os.path.join("models", filename)
        return filename

    model = joblib.load(path("best_model.pkl"))
    feature_columns = joblib.load(path("feature_columns.pkl"))
    scaler = joblib.load(path("scaler.pkl"))
    return model, feature_columns, scaler

model, feature_columns, scaler = load_models()

st.title(" 学生期末成绩及格预测系统")
st.write("请填写学生信息，系统将预测该学生期末成绩是否及格。")

with st.form("student_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("学校", ["GP", "MS"])
        sex = st.selectbox("性别", ["F", "M"])
        age = st.number_input("年龄", min_value=15, max_value=22, value=17)
        address = st.selectbox("住址", ["U", "R"])
        famsize = st.selectbox("家庭人数", ["LE3", "GT3"])
        Pstatus = st.selectbox("父母同住情况", ["T", "A"])
        Medu = st.slider("母亲教育程度", 0, 4, 2)
        Fedu = st.slider("父亲教育程度", 0, 4, 2)

    with col2:
        Mjob = st.selectbox("母亲职业", ["teacher", "health", "services", "at_home", "other"])
        Fjob = st.selectbox("父亲职业", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("选择学校原因", ["home", "other", "reputation", "course"])
        guardian = st.selectbox("监护人", ["mother", "father", "other"])
        traveltime = st.slider("上学通勤时间", 1, 4, 2)
        studytime = st.slider("每周学习时间", 1, 4, 2)
        failures = st.slider("过往不及格次数", 0, 4, 0)

    with col3:
        schoolsup = st.selectbox("学校辅导", ["yes", "no"])
        famsup = st.selectbox("家庭辅导", ["yes", "no"])
        paid = st.selectbox("付费辅导", ["yes", "no"])
        activities = st.selectbox("课外活动", ["yes", "no"])
        nursery = st.selectbox("幼儿园经历", ["yes", "no"])
        higher = st.selectbox("希望接受高等教育", ["yes", "no"])
        internet = st.selectbox("家中网络", ["yes", "no"])
        romantic = st.selectbox("恋爱情况", ["yes", "no"])
        famrel = st.slider("家庭关系", 1, 5, 4)
        freetime = st.slider("空闲时间", 1, 5, 3)
        goout = st.slider("外出频率", 1, 5, 3)
        Dalc = st.slider("工作日饮酒", 1, 5, 1)
        Walc = st.slider("周末饮酒", 1, 5, 2)
        health = st.slider("健康状况", 1, 5, 4)
        absences = st.number_input("缺勤次数", min_value=0, max_value=93, value=0)
        G1 = st.slider("第一阶段成绩 G1", 0, 20, 10)
        G2 = st.slider("第二阶段成绩 G2", 0, 20, 10)

    submitted = st.form_submit_button("开始预测")

if submitted:
    input_data = pd.DataFrame({
        "school": [school],
        "sex": [sex],
        "age": [age],
        "address": [address],
        "famsize": [famsize],
        "Pstatus": [Pstatus],
        "Medu": [Medu],
        "Fedu": [Fedu],
        "Mjob": [Mjob],
        "Fjob": [Fjob],
        "reason": [reason],
        "guardian": [guardian],
        "traveltime": [traveltime],
        "studytime": [studytime],
        "failures": [failures],
        "schoolsup": [schoolsup],
        "famsup": [famsup],
        "paid": [paid],
        "activities": [activities],
        "nursery": [nursery],
        "higher": [higher],
        "internet": [internet],
        "romantic": [romantic],
        "famrel": [famrel],
        "freetime": [freetime],
        "goout": [goout],
        "Dalc": [Dalc],
        "Walc": [Walc],
        "health": [health],
        "absences": [absences],
        "G1": [G1],
        "G2": [G2]
    })

    input_encoded = pd.get_dummies(input_data, drop_first=True)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)
    input_scaled = scaler.transform(input_encoded)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("预测结果")
    if prediction == 1:
        st.success(f"预测结果：及格。及格概率为 {probability:.2%}")
    else:
        st.error(f"预测结果：不及格。及格概率为 {probability:.2%}")

    st.caption("说明：本系统基于 UCI 学生成绩数据集和逻辑回归模型进行预测，结果仅供教学演示。")
