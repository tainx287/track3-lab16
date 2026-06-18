import streamlit as st
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import subprocess

st.set_page_config(page_title="AI Agent Benchmark Dashboard", layout="wide")

st.title("🏆 AI Agent Benchmark Dashboard")
st.markdown("Dashboard phân tích chuyên sâu hiệu năng của ReAct vs Reflexion Agent.")

# ---- SIDEBAR ----
st.sidebar.header("Cấu hình & Tùy chọn")

model_cost = st.sidebar.number_input("Chi phí mô hình ($/1M Tokens)", value=0.50, step=0.10)
dataset_choice = st.sidebar.selectbox("Chọn Dataset", ["hotpot_test.json", "hotpot_mini.json", "golden_test.json"])

if st.sidebar.button("🚀 Chạy Benchmark Mới"):
    with st.spinner("Đang chạy benchmark... Vui lòng đợi (có thể mất vài phút)."):
        # Chạy script run_benchmark.py
        result = subprocess.run(["python", "run_benchmark.py"], capture_output=True, text=True)
        if result.returncode == 0:
            st.sidebar.success("Chạy thành công!")
        else:
            st.sidebar.error("Có lỗi xảy ra khi chạy benchmark!")
            st.sidebar.code(result.stderr)

# ---- MAIN CONTENT ----
report_path = os.path.join("outputs", "real_run", "report.json")

if not os.path.exists(report_path):
    st.warning("Chưa có dữ liệu Benchmark. Vui lòng bấm 'Chạy Benchmark Mới' ở thanh bên trái.")
else:
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Calculate custom cost if changed from UI (default in reporting.py is 0.50)
    for agent in ["react", "reflexion"]:
        if agent in data:
            data[agent]["cost_estimate_usd"] = (data[agent]["total_tokens"] / 1_000_000) * model_cost

    # Thống kê Tổng quan (Metrics)
    st.header("📊 Thống kê Tổng quan")
    
    col1, col2 = st.columns(2)
    
    for idx, agent_type in enumerate(["react", "reflexion"]):
        if agent_type not in data:
            continue
        stats = data[agent_type]
        col = col1 if idx == 0 else col2
        
        with col:
            st.subheader(f"🤖 {agent_type.upper()} Agent")
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Exact Match (EM)", f"{stats['em']*100:.1f}%")
            m2.metric("Total Cost", f"${stats['cost_estimate_usd']:.4f}")
            m3.metric("Hallucination Rate", f"{stats.get('hallucination_rate', 0)*100:.1f}%")
            
            m4, m5, m6 = st.columns(3)
            m4.metric("Avg Attempts", f"{stats['avg_attempts']}")
            m5.metric("P95 Latency", f"{stats.get('p95_latency_ms', 0):.0f} ms")
            m6.metric("Token Efficiency", f"{stats.get('token_efficiency', 0):.0f} t/correct")
            
            # Token distribution text
            st.caption(f"Tokens Range: {stats.get('min_tokens', 0)} - {stats.get('max_tokens', 0)} (Total: {stats['total_tokens']})")
            
            st.divider()
            
    # Bảng Benchmark Table
    st.header("📈 Benchmark Table So sánh")
    df = pd.DataFrame([
        {"Agent": "ReAct", "EM Score": data.get("react", {}).get("em", 0), "Cost ($)": data.get("react", {}).get("cost_estimate_usd", 0), "Tokens": data.get("react", {}).get("total_tokens", 0), "P95 Latency": data.get("react", {}).get("p95_latency_ms", 0)},
        {"Agent": "Reflexion", "EM Score": data.get("reflexion", {}).get("em", 0), "Cost ($)": data.get("reflexion", {}).get("cost_estimate_usd", 0), "Tokens": data.get("reflexion", {}).get("total_tokens", 0), "P95 Latency": data.get("reflexion", {}).get("p95_latency_ms", 0)},
    ])
    st.dataframe(df, use_container_width=True)

    # Biểu đồ Plotly
    st.header("📉 Phân tích Trực quan")
    c1, c2 = st.columns(2)
    
    with c1:
        # Biểu đồ EM
        fig_em = px.bar(df, x="Agent", y="EM Score", color="Agent", title="Exact Match Score (Higher is better)")
        st.plotly_chart(fig_em, use_container_width=True)
        
    with c2:
        # Biểu đồ Cost
        fig_cost = px.bar(df, x="Agent", y="Cost ($)", color="Agent", title="Total Cost (Lower is better)")
        st.plotly_chart(fig_cost, use_container_width=True)

    st.markdown("""
    ### 💡 Các chỉ số đo lường AI (AI Metrics) đề xuất:
    1. **Exact Match (EM)**: Tỷ lệ câu trả lời khớp chính xác hoàn toàn với đáp án.
    2. **Total Cost**: Ước tính chi phí gọi API, phụ thuộc trực tiếp vào số Token tiêu thụ.
    3. **Token Efficiency**: Số token tiêu thụ trung bình để đổi lấy **1 câu trả lời đúng**. Thước đo xem việc bắt LLM "suy nghĩ thêm" có xứng đáng với số tiền bỏ ra không.
    4. **P95 Latency**: Độ trễ ở mức phân vị 95%. Cho biết 95% các truy vấn được giải quyết trong khoảng thời gian này. Đây là chỉ số thực tế hơn so với trung bình (Avg) vì nó loại bỏ ảnh hưởng của các Request bị treo/timeout.
    5. **Hallucination Rate**: Tỷ lệ phần trăm các câu trả lời bị Evaluator phát hiện chứa *thông tin bịa đặt* (Spurious Claims). Agent tốt phải giảm thiểu chỉ số này.
    6. **Min/Max Tokens Range**: Khoảng chênh lệch Token giữa câu hỏi dễ nhất và khó nhất, giúp phát hiện các truy vấn bị "mắc kẹt" trong vòng lặp vô tận.
    """)
