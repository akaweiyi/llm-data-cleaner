import streamlit as st
import pandas as pd
import re
import json
import io
import time

# --- 页面配置 ---
st.set_page_config(
    page_title="AI 语料智能清洗工作台", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 自定义 CSS (可选，美化界面) ---
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)

st.title("🤖 AI 语料智能清洗与标注工作台")
st.markdown("""
专为大模型微调数据准备打造。支持**自动化清洗**、**规则过滤**及**LLM 智能情感/意图标注**。
数据输出格式兼容 DeepSeek, Llama, ChatGLM 等主流模型。
""")

# --- 侧边栏：配置清洗规则 ---
st.sidebar.header("⚙️ 清洗规则配置")

do_strip = st.sidebar.checkbox("去除首尾空格", value=True)
do_lower = st.sidebar.checkbox("统一转小写 (英文场景)", value=False)
do_remove_html = st.sidebar.checkbox("去除 HTML 标签 (<br>, <div>)", value=True)
do_remove_url = st.sidebar.checkbox("去除 URL 链接 (http/www)", value=True)
do_remove_emoji = st.sidebar.checkbox("去除表情和特殊符号", value=True)
do_remove_ads = st.sidebar.checkbox("过滤广告/黑名单关键词", value=True)

# 黑名单设置
blacklist_default = "加v信,大礼包,垃圾游戏,滚,广告,刷单,兼职"
if do_remove_ads:
    blacklist_input = st.sidebar.text_area(
        "🚫 黑名单关键词 (用逗号分隔)", 
        value=blacklist_default,
        help="包含这些词的评论将被直接删除"
    )
    blacklist = [w.strip() for w in blacklist_input.split(',') if w.strip()]
else:
    blacklist = []

st.sidebar.markdown("---")
st.sidebar.info("💡 **提示**：\n1. 上传 CSV 或 Excel 文件。\n2. 配置右侧规则。\n3. 点击开始清洗。\n4. (可选) 配置 API Key 进行 AI 标注。")

# --- 主界面：文件上传 ---
uploaded_file = st.file_uploader("📂 上传数据文件 (CSV / Excel)", type=["csv", "xlsx"])

if uploaded_file is not None:
    # 1. 读取数据
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.success(f"✅ 文件读取成功！共 {len(df)} 行数据。")
        
        # 显示原始数据预览
        with st.expander("👀 查看原始数据预览"):
            st.dataframe(df.head())
            
        # 确保有文本列
        text_col_options = list(df.columns)
        default_col = 'content' if 'content' in df.columns else text_col_options[0]
        
        text_col = st.selectbox("请选择包含文本内容的列:", text_col_options, index=text_col_options.index(default_col) if default_col in text_col_options else 0)
        
        # 重命名选定列为 'content' 以便后续统一处理
        if text_col != 'content':
            df.rename(columns={text_col: 'content'}, inplace=True)
        
        # 确保 content 是字符串类型
        df['content'] = df['content'].astype(str)

        # --- 2. 执行清洗逻辑 ---
        if st.button("🚀 开始数据清洗", type="primary"):
            with st.spinner('正在清洗数据...'):
                df_clean = df.copy()
                original_count = len(df_clean)
                
                # A. 基础清洗
                if do_strip:
                    df_clean['content'] = df_clean['content'].str.strip()
                
                if do_lower:
                    df_clean['content'] = df_clean['content'].str.lower()
                
                # B. 正则清洗
                if do_remove_html:
                    df_clean['content'] = df_clean['content'].str.replace(r'<.*?>', '', regex=True)
                
                if do_remove_url:
                    df_clean['content'] = df_clean['content'].str.replace(r'http\S+|www.\S+', '', regex=True)
                
                if do_remove_emoji:
                    # 保留中文、英文、数字、常见标点
                    df_clean['content'] = df_clean['content'].str.replace(r'[^\u4e00-\u9fa5a-z0-9,.!? ]', '', regex=True)
                
                # C. 清理多余空格 (将连续空格变为单个)
                df_clean['content'] = df_clean['content'].str.replace(r'\s+', ' ', regex=True).str.strip()
                
                # D. 业务过滤 (黑名单)
                removed_ads_count = 0
                if do_remove_ads and len(blacklist) > 0:
                    pattern = '|'.join([re.escape(w) for w in blacklist])
                    mask = df_clean['content'].str.contains(pattern, regex=True, na=False)
                    removed_ads_count = mask.sum()
                    df_clean = df_clean[~mask]
                
                # E. 删除空行
                df_clean = df_clean[df_clean['content'].str.len() > 0]
                df_clean = df_clean[df_clean['content'] != 'nan'] # 处理可能的 'nan' 字符串
                
                final_count = len(df_clean)
                removed_empty = original_count - len(df_clean) - removed_ads_count # 粗略估算
                
                st.success(f"✨ **清洗完成！**\n- 原始数据：{original_count} 条\n- 移除广告/风险：{removed_ads_count} 条\n- 移除空值/无效：{original_count - final_count - removed_ads_count} 条\n- **有效数据：{final_count} 条**")

                # --- 3. AI 智能分析模块 ---
                st.divider()
                st.subheader("🧠 AI 智能标注 (情感 & 意图)")
                st.markdown("调用大模型 API 对清洗后的数据进行自动化标注。")
                
                # 尝试从 secrets 加载 Key
                api_key = ""
                if "DEEPSEEK_API_KEY" in st.secrets:
                    api_key = st.secrets["DEEPSEEK_API_KEY"]
                    st.success("🔑 已自动加载配置文件中的 API Key (安全模式)")
                else:
                    st.warning("⚠️ 未在 `secrets.toml` 中找到 API Key。请手动输入或使用模拟模式。")
                
                manual_key = st.text_input("🔑 手动输入 API Key (可选，覆盖配置)", type="password", placeholder="sk-...")
                if manual_key:
                    api_key = manual_key
                
                use_mock = False
                if not api_key:
                    st.info("ℹ️ 未检测到 API Key，将自动切换到**模拟演示模式** (随机生成标注结果)。")
                    use_mock = True
                
                if st.button("🤖 开始 AI 标注"):
                    # 限制处理数量以防超时 (演示用)
                    max_rows = st.number_input("最大处理行数 (防止超时)", min_value=1, max_value=len(df_clean), value=min(10, len(df_clean)))
                    sample_df = df_clean.head(max_rows).copy()
                    
                    sentiments = []
                    intents = []
                    errors = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # 导入 requests (如果在本地运行可能需要安装)
                    if not use_mock:
                        try:
                            import requests
                        except ImportError:
                            st.error("❌ 缺少 `requests` 库。请在终端运行: `pip install requests`")
                            st.stop()

                    system_prompt = "你是一个游戏数据分析师。请分析以下玩家评论的情感倾向（正面/负面/中性）和主要意图（建议/投诉/咨询/其他）。严格只返回 JSON 格式，例如：{\"sentiment\": \"正面\", \"intent\": \"建议\"}。不要包含 Markdown 标记或其他文字。"

                    for i, row in sample_df.iterrows():
                        text = row['content']
                        current_sent = "未知"
                        current_intent = "未知"
                        
                        if use_mock:
                            import random
                            time.sleep(0.1) # 模拟延迟
                            current_sent = random.choice(["正面", "负面", "中性"])
                            current_intent = random.choice(["建议", "投诉", "咨询", "其他"])
                        else:
                            try:
                                url = "https://api.deepseek.com/v1/chat/completions"
                                headers = {
                                    "Content-Type": "application/json",
                                    "Authorization": f"Bearer {api_key}"
                                }
                                payload = {
                                    "model": "deepseek-chat",
                                    "messages": [
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": f"评论内容：{text}"}
                                    ],
                                    "temperature": 0.1,
                                    "max_tokens": 50
                                }
                                
                                response = requests.post(url, json=payload, headers=headers, timeout=15)
                                response.raise_for_status()
                                result = response.json()
                                content = result['choices'][0]['message']['content']
                                
                                # 清理可能的 Markdown 代码块标记
                                content = content.replace("```json", "").replace("```", "").strip()
                                
                                analysis = json.loads(content)
                                current_sent = analysis.get("sentiment", "未知")
                                current_intent = analysis.get("intent", "未知")
                                
                            except Exception as e:
                                current_sent = "API错误"
                                current_intent = str(e)[:20]
                                errors.append(str(e))
                        
                        sentiments.append(current_sent)
                        intents.append(current_intent)
                        progress_bar.progress((i + 1) / len(sample_df))
                        status_text.text(f"正在分析第 {i+1}/{len(sample_df)} 条...")
                    
                    status_text.text("✅ 分析完成！")
                    progress_bar.empty()
                    
                    # 更新 DataFrame
                    # 注意：只更新被处理的那部分行
                    df_clean.loc[sample_df.index, 'AI_情感'] = sentiments
                    df_clean.loc[sample_df.index, 'AI_意图'] = intents
                    
                    if errors:
                        st.warning(f"⚠️ 有 {len(errors)} 条数据调用失败，已标记为错误。")
                    
                    # 展示结果
                    st.subheader("📊 标注结果预览")
                    display_cols = ['content', 'AI_情感', 'AI_意图']
                    st.dataframe(df_clean[display_cols].head(10))
                    
                    # 统计图表
                    if not use_mock or len(errors) == 0:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**❤️ 情感分布**")
                            if 'AI_情感' in df_clean.columns:
                                st.bar_chart(df_clean['AI_情感'].value_counts())
                        with col2:
                            st.write("**🎯 意图分布**")
                            if 'AI_意图' in df_clean.columns:
                                st.bar_chart(df_clean['AI_意图'].value_counts())

                # --- 4. 下载区域 ---
                st.divider()
                st.subheader("💾 导出数据")
                
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    # CSV 下载
                    csv_buffer = io.StringIO()
                    df_clean.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="📥 下载清洗后数据 (CSV)",
                        data=csv_buffer.getvalue(),
                        file_name="cleaned_data.csv",
                        mime="text/csv"
                    )
                
                with col_d2:
                    # JSONL 下载 (LLM 训练专用)
                    jsonl_buffer = io.StringIO()
                    # 选择要导出的列
                    export_cols = ['content']
                    if 'AI_情感' in df_clean.columns:
                        export_cols.append('AI_情感')
                    if 'AI_意图' in df_clean.columns:
                        export_cols.append('AI_意图')
                    
                    records = df_clean[export_cols].to_dict(orient='records')
                    for record in records:
                        jsonl_buffer.write(json.dumps(record, ensure_ascii=False) + '\n')
                    
                    st.download_button(
                        label="📥 下载训练语料 (JSONL)",
                        data=jsonl_buffer.getvalue(),
                        file_name="training_data.jsonl",
                        mime="text/jsonl"
                    )
                    
    except Exception as e:
        st.error(f"❌ 处理过程中发生错误: {str(e)}")
        st.info("请检查文件格式是否正确，或联系开发者。")

else:
    st.info("👆 请在上方上传 CSV 或 Excel 文件以开始工作。")
    
    # 示例数据下载
    st.markdown("### 没有数据？下载示例文件试试")
    sample_data = {
        'content': [
            "这游戏真好玩！！！😍😍",
            "垃圾游戏，充钱才能变强！！！💢",
            "AD: 加V信领大礼包 www.xxx.com",
            "体验一般般... <br> 卡顿严重",
            "   ",
            "GREAT GAME! VERY GOOD!",
            "希望能增加一个新角色，现在的太少了。"
        ]
    }
    sample_df = pd.DataFrame(sample_data)
    csv_sample = sample_df.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 下载示例数据 (CSV)",
        data=csv_sample,
        file_name="sample_data.csv",
        mime="text/csv"
    )

# 页脚
st.markdown("---")
st.caption("Powered by Streamlit | Built for AI Data Engineers")
