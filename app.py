import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Ames 智能房价预测系统", layout="wide")


# --- 1. 加载模型与模板 ---
@st.cache_resource
def load_assets():
    lasso = joblib.load('lasso_model.pkl')
    xgb = joblib.load('xgb_model.pkl')
    lgb = joblib.load('lgb_model.pkl')
    template = joblib.load('template_house.pkl')  # 加载带有 284 列的模板房
    return lasso, xgb, lgb, template


lasso, xgb, lgb, template_house = load_assets()

# --- 2. 侧边栏：用户交互 ---
st.sidebar.header("🏠 调整核心房屋参数")

# 提取模板房的原始数值作为滑动条的默认值
default_area = int(template_house['GrLivArea'].values[0])
default_bsmt = int(template_house['TotalBsmtSF'].values[0])
default_qual = int(template_house['OverallQual'].values[0])
default_year = int(template_house['YearBuilt'].values[0])

gr_liv_area = st.sidebar.slider("地上总面积 (GrLivArea)", 500, 4000, default_area)
total_bsmt_sf = st.sidebar.slider("地下室面积 (TotalBsmtSF)", 0, 3000, default_bsmt)
overall_qual = st.sidebar.slider("总体房屋质量 (OverallQual)", 1, 10, default_qual)
year_built = st.sidebar.slider("建造年份 (YearBuilt)", 1870, 2010, default_year)

# --- 3. 预测与还原逻辑 ---
st.header("🔮 基于异构模型集成的房价预测")

if st.button("开始计算最终售价"):
    # a. 克隆一套完整的 284 列模板房
    input_df = template_house.copy()

    # b. 用网页上的滑动条数据，覆盖模板房对应的值
    input_df['GrLivArea'] = gr_liv_area
    input_df['TotalBsmtSF'] = total_bsmt_sf
    input_df['OverallQual'] = overall_qual
    input_df['YearBuilt'] = year_built

    # c. 【极其关键】同步更新你的衍生特征！(完美对应你的 add_features 逻辑)
    input_df['TotalSF'] = input_df['GrLivArea'] + input_df['TotalBsmtSF']
    input_df['HouseAge'] = input_df['YrSold'] - input_df['YearBuilt']
    input_df['Qual_Area_Cross'] = input_df['OverallQual'] * input_df['GrLivArea']

    # d. 分别使用三个模型进行预测 (此时 input_df 是完美的 284 列矩阵)
    p_lasso = lasso.predict(input_df)
    p_xgb = xgb.predict(input_df)
    p_lgb = lgb.predict(input_df)

    # e. 加权融合 (沿用你第 7 个 Cell 的黄金比例)
    final_log_price = 0.4 * p_xgb + 0.4 * p_lgb + 0.2 * p_lasso
    final_price = np.expm1(final_log_price)[0]

    # --- 4. 展示结果 ---
    st.success(f"### 🎯 最终加权预测售价: **${final_price:,.2f}**")

    st.markdown("#### 🤖 底层子模型预测参考：")
    col1, col2, col3 = st.columns(3)
    col1.metric("Lasso (稳健线性)", f"${np.expm1(p_lasso)[0]:,.0f}")
    col2.metric("XGBoost (非线性残差)", f"${np.expm1(p_xgb)[0]:,.0f}")
    col3.metric("LightGBM (树模型辅助)", f"${np.expm1(p_lgb)[0]:,.0f}")