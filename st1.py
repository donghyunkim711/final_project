import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegressio
from sklearn import r2_score, mean_squared_error



plt.rc('font', family='Malgun Gothic')
plt.rcParams['axes.unicode_minus'] = False

@ st.cache_data
def load_data():
    df1 = pd.read_csv("csv/통합_2.csv", encoding='utf-8-sig')
    df2 = pd.read_csv("csv/통합_2.csv", encoding='euc-kr')
    df3 = pd.read_csv("csv/통합_2.csv", encoding='utf-8-sig')
    df4 = pd.read_csv("csv/통합_2.csv", encoding='utf-8-sig')
    return df1, df2, df3, df4

st.set_page_config(
    page_title = '물가지수 데이터를 통한 내년 가격예측',
    page_icon = "📊",
    layout ="wide",
    initial_sidebar_state = "expanded"
)
# 사이드 바 추가

with st.sidebar:
    name = st.text_input("이름을 입력하세요")

st.sidebar.subheader("📊 모델 성능")
if model_info :
    # 모델 정보가 불러온 상태라면 모델 성능 표시
    st.sidebar.metric("R² score", f"{model_info['r2_score'] : .3f}")
    st.sidebar.metric("RMSE", f"{model_info['rmse'] : .3f}")
    st.sidebar.metric("MSE", f"{model_info['mse'] : .3f}")



tab1, tab2, tab3 = st.tabs(['메인 화면','데이터 보기','시각화 화면'])

with tab1:
    st.title(f"반갑습니다, {name}님 !!")

with tab2:
    st.subheader("사용한 데이터자료 보기")
    df1, df2,df3,df4= load_data() 
    data_choice = st.selectbox("확인할 데이터를 선택하세요", ['변화율','유가','환율','평균'])

    if data_choice == '변화율':
        st.dataframe(df1, use_container_width=True)
    elif data_choice == '유가':
        st.dataframe(df2,use_container_width=True)
    elif data_choice == '환율':
         st.dataframe(df3,use_container_width=True)
    else :
        st.dataframe(df4,use_container_width=True)

with tab3:
    st.subheader("📊 선형 회귀 분석 및 가격 예측 모델")

# [환율 변화율, 통화 변화율, 유가 변화율]
    X_data = np.array([
        [1.297, 0.691, 0.17, 0.177, 0.689, 1.146, 1.43, 0.793, 1.135, 0.008, 0.067, 0.871, 0.363, 1.893, 0.926, 1.21, 1.814, 0.068, 0.52, 0.701, 0.771, 0.038, 0.561, 0.134, 0.128, 0.229, 0.614, 0.002, 0.117, 0.27, 0.351, 0.095, 0.093, 0.078, 0.231, 1.189, 0.256, 0.506, 0.228, 0.095, 0.114, 0.064, 0.54, 0.357, 0.235, 0.454],
        [0.875, 2.875, 0.134, 0.878, 2.122, 0.294, 0.711, 0.826, 2.28, 1.464, 0.416, 0.024, 1.481, 0.882, 1.19, 0.292, 0.017, 2.617, -2.199, 0.301, 1.311, -2.066, -0.153, -2.385, 1.309, -1.112, 0.196, 1.615, -0.785, 1.234, -0.141, -0.675, -0.163, 0.299, 0.203, 1.349, -0.659, 1.665, 0.081, 0.56, -0.677, 1.616, -0.011, 0.183, 0.76, 0.238],
        [0.971, 2.803, 1.118, 0.542, 1.704, 2.708, 1.096, -0.134, 3.213, 0.441, -3.834, -0.072, 3.479, 11.159, 1.954, -0.459, 5.258, -1.615, -8.122, -2.914, -3.058, -0.996, -3.635, -0.686, 0.004, 0.134, 2.02, -0.202, -1.671, -0.005, 5.223, 2.33, 0.465, -2.902, -3.553, -1.474, 1.583, 0.787, 1.947, 0.466, -1.399, 1.906, -0.626, -2.554, -1.392, 1.263]
    ])
    
    # 소비자 물가 지수 (Target)
    Y_target = np.array([0.534, 0.256, 0.137, 0.069, 0.0, 0.206, 0.479, 0.409, 0.174, 0.503, 0.164, 0.779, 0.544, 0.645, 0.688, 0.627, 0.66, 0.481, -0.092, 0.175, 0.312, -0.082, 0.174, 0.741, 0.236, 0.172, 0.226, 0.325, 0.027, 0.117, 0.89, 0.508, 0.372, -0.521, 0.044, 0.39, 0.539, 0.149, 0.053, 0.079, -0.228, 0.255, 0.359, 0.096, 0.035, -0.253])

    # 모델 학습
    model = LinearRegression()
    model.fit(X_data.T, Y_target.reshape(-1, 1))
    
    # 2. 시각화 Scatter Plot(산점도)
    with st.expander("📈 과거 변화율(2021~2025) 분포 확인"):
        fig, ax = plt.subplots(figsize=(11, 6))

        # 그래프의 X축 좌표
        indices = [str(i) for i in range(len(Y_target))]
        
        # 산점도 그래프 그리기
        ax.scatter(indices, Y_target, color='gray', alpha=0.5, label='실제 물가지수 변화율')

        # Y값이 0인 지점에 점선(-) 긋기
        ax.plot([0]*len(Y_target), color='red', linestyle='--', label='기준선(0)')
        ax.set_xlabel("6개월 기준")
        ax.set_ylabel("물가지수 변화율")
        ax.set_title("과거 물가지수 변화율 분포")
        ax.set_xticks(indices[::6]) # 6개 단위로 축 표시(6개월 단위)
        ax.legend()
        st.pyplot(fig)
    
    # **시각화자료 추가예정

    # 3. 예측 인터페이스 (사용자 직접 입력)
    st.markdown("---")
    st.write("### 🔮 미래 가격 상승률 예측해보기")
    st.info("경제 지표 변화율을 직접 입력하세요.")

    col1, col2, col3 = st.columns(3)
    with col1:
        in_exchange = st.number_input("환율 변화율 (%)", value=11.3)
    with col2:
        in_money = st.number_input("(원)통화 변화율 (%)", value=4.4)
    with col3:
        in_oil = st.number_input("유가 변화율 (%)", value=8.3)

    # 예측 계산
    user_inputs = np.array([[in_exchange, in_money, in_oil]])
    prediction = model.predict(user_inputs)[0][0]

    # 결과 출력
    st.metric(label="내년 예상 물가 상승률", value=f"{prediction:.3f} %", delta=f"{prediction - 2.2:.3f} % (전년비)")
    
    if prediction > 2.0:
        st.warning(f"⚠️ 예측 결과, 물가가 약 **{prediction:.2f}%** 상승할 것으로 보입니다. 미리 주의가 필요합니다.")
    else:
        st.success(f"✅ 예측 결과, 물가 상승이 **{prediction:.2f}%**로 안정적일 것으로 보입니다.")
    