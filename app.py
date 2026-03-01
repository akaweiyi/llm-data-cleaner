# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 20:05:29 2026

@author: 32042
"""

import streamlit as st
import pandas as pd
import re
import json
import io

# --- 页面配置 ---
st.set_page_config(page_title="AI 语料清洗工作台", layout="wide")

st.title("🤖 AI 语料一键清洗工作台")
st.markdown("""
这是一个专为大模型训练数据准备的清洗工具。
上传您的原始评论数据，自定义清洗规则，一键生成高质量的 JSONL 语料。
""")

# --- 侧边栏：配置清洗规则 ---
st.sidebar.header("⚙️ 清洗规则配置")

do_strip = st.sidebar.checkbox("去除首尾空格", value=True)
do_lower = st.sidebar.checkbox("统一转小写", value=False) # 默认不开启，中文场景可能不需要
do_remove_html = st.sidebar.checkbox("去除 HTML 标签 (<br>等)", value=True)
do_remove_url = st.sidebar.checkbox("去除 URL 链接", value=True)
do_remove_emoji = st.sidebar.checkbox("去除表情和特殊符号", value=True)
do_remove_ads = st.sidebar.checkbox("过滤广告/黑名单关键词", value=True)

# 黑名单设置
if do_remove_ads:
    blacklist_input = st.sidebar.text_area(
        "黑名单关键词 (用逗号分隔)", 
        "加v信,大礼包,垃圾游戏,滚,广告"
    )
    blacklist = [w.strip() for w in blacklist_input.split(',')]
else:
    blacklist = []

# --- 主界面：文件上传 ---
uploaded_file = st.file_uploader("📂 上传 CSV 或 Excel 文件", type=["csv", "xlsx"])

if uploaded_file is not None:
    # 1. 读取数据
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.success("✅ 文件读取成功！")
        
        # 显示原始数据预览
        with st.expander("👀 查看原始数据预览"):
            st.dataframe(df.head())
            st.write(f"原始行数: {len(df)}")
            
        # 确保有 'content' 列，如果没有则让用户选择
        if 'content' not in df.columns:
            text_col = st.selectbox("请选择包含文本内容的列:", df.columns)
            df.rename(columns={text_col: 'content'}, inplace=True)
        
        # 2. 执行清洗逻辑
        if st.button("🚀 开始清洗", type="primary"):
            with st.spinner('正在疯狂清洗中...'):
                df_clean = df.copy()
                
                # 基础清洗
                if do_strip:
                    df_clean['content'] = df_clean['content'].astype(str).str.strip()
                
                if do_lower:
                    df_clean['content'] = df_clean['content'].str.lower()
                
                # 正则清洗
                if do_remove_html:
                    df_clean['content'] = df_clean['content'].str.replace(r'<.*?>', '', regex=True)
                
                if do_remove_url:
                    df_clean['content'] = df_clean['content'].str.replace(r'http\S+|www.\S+', '', regex=True)
                
                if do_remove_emoji:
                    # 保留中文、英文、数字、常见标点
                    df_clean['content'] = df_clean['content'].str.replace(r'[^\u4e00-\u9fa5a-z0-9,.!? ]', '', regex=True)
                
                # 清理多余空格
                df_clean['content'] = df_clean['content'].str.replace(r'\s+', ' ', regex=True).str.strip()
                
                # 业务过滤
                removed_count = 0
                if do_remove_ads and len(blacklist) > 0:
                    pattern = '|'.join([re.escape(w) for w in blacklist])
                    mask = df_clean['content'].str.contains(pattern, regex=True, na=False)
                    removed_count = mask.sum()
                    df_clean = df_clean[~mask]
                
                # 删除空行
                df_clean = df_clean[df_clean['content'].str.len() > 0]
                
                st.success(f"✨ 清洗完成！共移除 {removed_count} 条风险数据，剩余有效数据 {len(df_clean)} 条。")
                
                # 3. 展示结果
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("清洗后预览")
                    st.dataframe(df_clean[['content']].head(10))
                
                with col2:
                    st.subheader("统计信息")
                    st.metric("原始行数", len(df))
                    st.metric("清洗后行数", len(df_clean))
                    st.metric("留存率", f"{len(df_clean)/len(df)*100:.1f}%")

                # 4. 下载功能
                # 转换为 JSONL 格式
                jsonl_output = io.StringIO()
                records = df_clean[['content']].to_dict(orient='records')
                for record in records:
                    jsonl_output.write(json.dumps(record, ensure_ascii=False) + '\n')
                
                st.download_button(
                    label="📥 下载清洗后的 JSONL 文件",
                    data=jsonl_output.getvalue(),
                    file_name="cleaned_data.jsonl",
                    mime="text/jsonl"
                )
                
                # 也可以下载 CSV
                csv_output = df_clean.to_csv(index=False).encode('utf-8-sig')
                st.download_button(
                    label="📥 下载清洗后的 CSV 文件",
                    data=csv_output,
                    file_name="cleaned_data.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"❌ 发生错误: {e}")

else:
    st.info("👆 请在上方上传文件以开始工作。")

# 页脚
st.markdown("---")
st.caption("Powered by Streamlit & Pandas | 专为 AI 数据工程师打造")