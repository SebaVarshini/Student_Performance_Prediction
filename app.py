import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from database import (
    load_dataset,
    add_student,
    get_dataset_statistics,
    CRITERIA
)

from model import (
    calculate_performance,
    train_cluster_model,
    load_cluster_model,
    get_clustered_data
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="EduPredict AI | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# LIGHT THEME + PURPLE / BLUE STYLING
# =========================================================

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 50% 0%, rgba(25,75,145,.18), transparent 38%), #070D1B;
    color: #E8EEF9;
}
[data-testid="stHeader"] { background: rgba(7,13,27,.92); }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1,h2,h3,h4 { color: #F4F7FF !important; font-weight: 750 !important; letter-spacing: -.35px; }
h1 {
    background: linear-gradient(90deg,#FFFFFF 15%,#65A5FF 90%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
h2,h3 { color: #DCE9FF !important; }
p,label,.stMarkdown,[data-testid="stCaptionContainer"] { color: #AAB7CB; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0D1729 0%,#101D33 100%);
    border-right: 1px solid #1D2D47;
}
[data-testid="stSidebar"] * { color: #E4ECFA !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,.035); border: 1px solid transparent;
    border-radius: 10px; padding: 9px 12px; margin-bottom: 5px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(38,115,235,.15); border-color: #244D83;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg,#111D30,#0D1728);
    border: 1px solid #263852; border-radius: 15px; padding: 17px 19px;
    box-shadow: 0 8px 24px rgba(0,0,0,.18);
}
[data-testid="stMetricLabel"] { color: #9EADC3 !important; }
[data-testid="stMetricValue"] { color: #F4F7FF !important; }
[data-testid="stMetricDelta"] { color: #8EBBFF !important; }
.stTextInput input,.stNumberInput input,.stTextArea textarea {
    background: #0A1424 !important; color: #F4F7FF !important;
    border: 1px solid #2A3B55 !important; border-radius: 10px !important;
}
.stTextInput input:focus,.stNumberInput input:focus,.stTextArea textarea:focus {
    border-color: #347FF0 !important; box-shadow: 0 0 0 1px #347FF0 !important;
}
[data-baseweb="select"] > div {
    background: #0A1424 !important; border-color: #2A3B55 !important; color: #F4F7FF !important;
}
[data-baseweb="select"] * { color: #F4F7FF !important; }
div[data-testid="stForm"],div[data-testid="stExpander"],div[data-testid="stDataFrame"] {
    background: #0E192A; border: 1px solid #263852; border-radius: 15px;
}
div[data-testid="stForm"] { padding: 18px; }
.stButton > button,.stFormSubmitButton > button,.stDownloadButton > button {
    background: linear-gradient(100deg,#1768E8 0%,#398BFF 100%);
    color: #FFFFFF !important; border: 0 !important; border-radius: 10px !important;
    padding: .62rem 1.05rem; font-weight: 700;
    box-shadow: 0 7px 18px rgba(25,105,232,.20); transition: all .18s ease;
}
.stButton > button:hover,.stFormSubmitButton > button:hover,.stDownloadButton > button:hover {
    background: linear-gradient(100deg,#0F5DD8 0%,#287BEF 100%);
    color: #FFFFFF !important; border: 0 !important; transform: translateY(-1px);
}
.stTabs [data-baseweb="tab"] { color: #B9C7DA; }
.stTabs [aria-selected="true"] { color: #72ABFF !important; border-bottom-color: #347FF0 !important; }
hr { border-color: #24354E; }
.hero-card {
    background: linear-gradient(135deg,#111F34 0%,#101B2D 55%,#10213B 100%);
    border: 1px solid #2A4262; border-radius: 17px; padding: 21px 23px;
    margin-bottom: 18px; box-shadow: 0 10px 30px rgba(0,0,0,.16);
}
.section-card { background: #0E192A; border: 1px solid #263852; border-radius: 15px; padding: 18px; }
.small-muted { color: #91A2BA; font-size: .92rem; }
[data-testid="stAlert"] { background: #111F34; border: 1px solid #2A4262; color: #E8EEF9; border-radius: 11px; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

@st.cache_data
def get_data():
    return load_dataset()


@st.cache_resource
def get_cluster_model(data):
    """Load the saved K-Means model, or train it if it is missing."""
    saved_model = load_cluster_model()

    if saved_model is not None:
        return saved_model

    kmeans, scaler = train_cluster_model(data)

    return {
        "model": kmeans,
        "scaler": scaler,
        "features": list(CRITERIA.keys())
    }


def style_chart(ax):
    """Keep chart labels readable on the light dashboard."""
    ax.set_facecolor("#FFFFFF")
    ax.tick_params(colors="#50566D", labelsize=9)
    ax.xaxis.label.set_color("#50566D")
    ax.yaxis.label.set_color("#50566D")
    ax.title.set_color("#30265F")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def page_heading(title, description):
    st.title(title)
    st.markdown(
        f'<p class="small-muted">{description}</p>',
        unsafe_allow_html=True
    )


# =========================================================
# LOAD DATA
# =========================================================

try:
    df = get_data()
except Exception as e:
    st.error(f"Dataset Error: {e}")
    st.info(
        "Check that dataset/student_assessments.csv exists "
        "and contains the required assessment columns."
    )
    st.stop()


# =========================================================
# LOAD / TRAIN ML MODEL
# =========================================================

try:
    cluster_data = get_cluster_model(df)
except Exception as e:
    st.error(f"ML Model Error: {e}")
    st.info(
        "The dataset loaded, but the clustering model could not be "
        "loaded or trained. Check model.py and the models folder."
    )
    st.stop()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 4px 18px 4px;">
            <div style="font-size: 2rem;">🎓</div>
            <div style="font-size: 1.35rem; font-weight: 800;">
                EduPredict AI
            </div>
            <div style="font-size: 0.82rem; opacity: 0.78;">
                Student Performance Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("#### MAIN MENU")

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Student Assessment",
            "Dataset Analysis",
            "ML Analysis",
            "Student Records"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="
            background: rgba(255,255,255,0.10);
            padding: 13px;
            border-radius: 12px;
            font-size: 0.82rem;
            line-height: 1.5;">
            <b>System status</b><br>
            <span style="color:#B8FFD8;">●</span> Dataset connected<br>
            <span style="color:#B8FFD8;">●</span> ML model ready
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")
    st.caption("Built with Python · Streamlit · Scikit-learn")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    page_heading(
        "Student Performance Dashboard",
        "A clear overview of student assessments, results and skill performance."
    )

    info = get_dataset_statistics(df)

    st.markdown(
        """
        <div class="hero-card">
            <div style="font-size:1.12rem; font-weight:750; color:#30265F;">
                Welcome to EduPredict AI
            </div>
            <div style="color:#59617A; margin-top:5px;">
                Track assessment outcomes and explore patterns across
                the eight evaluation criteria.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("👥 Total Students", info["total_students"])
    c2.metric("📈 Average Marks", f'{info["average_marks"]}/100')
    c3.metric("🏆 Highest Marks", info["highest_marks"])

    c4, c5, c6 = st.columns(3)
    c4.metric("📉 Lowest Marks", info["lowest_marks"])
    c5.metric("✅ Students Scoring 50+", info["pass_count"])
    c6.metric("📌 Below 50", info["support_count"])

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Performance Distribution")

        performance_order = [
            "Excellent",
            "Very Good",
            "Good",
            "Average",
            "Needs Improvement",
            "Requires Training"
        ]

        performance_counts = (
            df["performance_level"]
            .value_counts()
            .reindex(performance_order)
            .dropna()
        )

        fig, ax = plt.subplots(figsize=(8, 4.2))
        sns.barplot(
            x=performance_counts.index,
            y=performance_counts.values,
            ax=ax,
            color="#7655E8"
        )
        ax.set_xlabel("Performance Level")
        ax.set_ylabel("Number of Students")
        ax.tick_params(axis="x", rotation=28)
        style_chart(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.subheader("Total Marks Distribution")

        fig, ax = plt.subplots(figsize=(8, 4.2))
        sns.histplot(
            data=df,
            x="total_marks",
            bins=15,
            kde=True,
            color="#3984E8",
            ax=ax
        )
        ax.set_xlabel("Total Marks")
        ax.set_ylabel("Number of Students")
        style_chart(ax)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.caption(
        "Performance categories follow the assessment grading scale "
        "defined for this project."
    )


# =========================================================
# STUDENT ASSESSMENT
# =========================================================

elif page == "Student Assessment":

    page_heading(
        "Student Assessment",
        "Enter a student's marks for each evaluation criterion. "
        "The system calculates the total and grade automatically."
    )

    st.markdown(
        """
        <div class="hero-card">
            <b style="color:#30265F;">How to use this page</b>
            <div style="color:#59617A; margin-top:5px;">
                1. Enter a unique Student ID.<br>
                2. Award marks for all eight criteria.<br>
                3. Select Save &amp; Evaluate to calculate and store the result.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("student_assessment_form", clear_on_submit=False):

        st.subheader("Student Details")
        student_id = st.text_input(
            "Student ID",
            placeholder="Example: STU501"
        )

        st.markdown("---")
        st.subheader("Evaluation Criteria")
        st.caption("Enter whole-number marks within each maximum limit.")

        marks = {}
        criteria_items = list(CRITERIA.items())

        for start in range(0, len(criteria_items), 2):
            cols = st.columns(2)

            for offset, (column, maximum) in enumerate(
                criteria_items[start:start + 2]
            ):
                with cols[offset]:
                    marks[column] = st.number_input(
                        f"{column.replace('_', ' ').title()} (Max: {maximum})",
                        min_value=0,
                        max_value=int(maximum),
                        value=0,
                        step=1,
                        key=f"assessment_{column}"
                    )

        submitted = st.form_submit_button(
            "Save & Evaluate Student",
            use_container_width=True
        )

    if submitted:

        clean_id = student_id.strip()

        if not clean_id:
            st.error("Please enter a Student ID.")

        elif clean_id in df["student_id"].astype(str).values:
            st.error("This Student ID already exists. Please use a unique ID.")

        else:
            total, grade, performance = calculate_performance(marks)

            record = {
                "student_id": clean_id,
                **marks,
                "total_marks": total,
                "grade": grade,
                "performance_level": performance,
                "data_type": "Trainer Assessment"
            }

            try:
                add_student(record)

                # Refresh cached dataset and clustering model
                get_data.clear()
                get_cluster_model.clear()

                st.success("Assessment saved successfully!")

                st.markdown("---")
                st.subheader("Student Performance Result")

                r1, r2, r3 = st.columns(3)
                r1.metric("Total Marks", f"{total}/100")
                r2.metric("Grade", grade)
                r3.metric("Performance", performance)

                if total < 50:
                    st.warning(
                        "This student may benefit from additional training "
                        "and academic support."
                    )
                elif total < 60:
                    st.warning(
                        "Further improvement in the evaluation criteria "
                        "is recommended."
                    )
                else:
                    st.success("Performance evaluation completed.")

                st.info(
                    "The assessment has been added to Student Records."
                )

            except Exception as e:
                st.error(f"Could not save the assessment: {e}")


# =========================================================
# DATASET ANALYSIS
# =========================================================

elif page == "Dataset Analysis":

    page_heading(
        "Dataset Analysis",
        "Inspect the assessment dataset, summary statistics and relationships "
        "between evaluation criteria."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", df.shape[0])
    c2.metric("Total Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    with st.expander("View Dataset Records", expanded=True):
        st.dataframe(df, use_container_width=True, hide_index=True)

    with st.expander("View Statistical Summary"):
        st.dataframe(
            df.describe(include="all").transpose(),
            use_container_width=True
        )

    st.subheader("Evaluation Criteria Correlation")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(
        df[list(CRITERIA.keys())].corr(),
        annot=True,
        cmap="Purples",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )
    ax.set_title("Correlation Between Assessment Criteria")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Average Marks by Criteria")

    average_marks = df[list(CRITERIA.keys())].mean().sort_values(
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        x=average_marks.values,
        y=[name.replace("_", " ").title() for name in average_marks.index],
        ax=ax,
        color="#4384E8"
    )
    ax.set_xlabel("Average Marks")
    ax.set_ylabel("Evaluation Criteria")
    style_chart(ax)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# MACHINE LEARNING ANALYSIS
# =========================================================

elif page == "ML Analysis":

    page_heading(
        "Machine Learning Analysis",
        "Explore groups of students with similar assessment-score patterns "
        "using K-Means clustering."
    )

    st.markdown(
        """
        <div class="hero-card">
            <b style="color:#30265F;">What does this ML model do?</b>
            <div style="color:#59617A; margin-top:5px;">
                K-Means is an unsupervised learning algorithm. It groups
                students with similar skill-score patterns. Cluster numbers
                are not grades or predictions of future performance.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        clustered_df = get_clustered_data(df, cluster_data)

        cluster_counts = (
            clustered_df["Skill Cluster"]
            .value_counts()
            .sort_index()
        )

        st.subheader("Student Groups")

        cluster_cols = st.columns(len(cluster_counts))
        for i, (cluster_number, count) in enumerate(cluster_counts.items()):
            cluster_cols[i].metric(
                f"Cluster {int(cluster_number)}",
                int(count),
                help="Number of students assigned to this skill-pattern group."
            )

        st.markdown("---")

        left, right = st.columns(2)

        with left:
            st.subheader("Cluster Distribution")

            fig, ax = plt.subplots(figsize=(7, 4))
            sns.countplot(
                data=clustered_df,
                x="Skill Cluster",
                color="#7655E8",
                ax=ax
            )
            ax.set_xlabel("Skill Cluster")
            ax.set_ylabel("Number of Students")
            style_chart(ax)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right:
            st.subheader("Average Total Marks by Cluster")

            cluster_total = (
                clustered_df.groupby("Skill Cluster")["total_marks"]
                .mean()
                .reset_index()
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(
                data=cluster_total,
                x="Skill Cluster",
                y="total_marks",
                color="#3984E8",
                ax=ax
            )
            ax.set_xlabel("Skill Cluster")
            ax.set_ylabel("Average Total Marks")
            style_chart(ax)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.subheader("Average Skill Scores by Cluster")

        profile = (
            clustered_df.groupby("Skill Cluster")[list(CRITERIA.keys())]
            .mean()
            .round(2)
        )

        profile.columns = [
            column.replace("_", " ").title()
            for column in profile.columns
        ]

        st.dataframe(profile, use_container_width=True)

        st.subheader("Explore a Cluster")

        selected_cluster = st.selectbox(
            "Choose a cluster to view its students",
            options=sorted(clustered_df["Skill Cluster"].unique()),
            format_func=lambda value: f"Cluster {int(value)}"
        )

        selected_students = clustered_df[
            clustered_df["Skill Cluster"] == selected_cluster
        ]

        st.dataframe(
            selected_students[
                ["student_id", "total_marks", "grade", "performance_level"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Interpretation tip: compare the average criterion scores in each "
            "cluster to identify relative strengths and areas for improvement. "
            "Cluster IDs are arbitrary and may change when the model is retrained."
        )

    except Exception as e:
        st.error(f"Could not display ML analysis: {e}")


# =========================================================
# STUDENT RECORDS
# =========================================================

elif page == "Student Records":

    page_heading(
        "Student Records",
        "Search, review and download saved student assessment records."
    )

    search = st.text_input(
        "Search by Student ID",
        placeholder="Type an ID such as STU501"
    )

    display_df = df.copy()

    if search.strip():
        display_df = display_df[
            display_df["student_id"]
            .astype(str)
            .str.contains(search.strip(), case=False, na=False)
        ]

    st.caption(f"Showing {len(display_df)} of {len(df)} student records.")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Records as CSV",
        data=csv_data,
        file_name="student_assessments.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#858BA0; font-size:0.82rem;">
        EduPredict AI · Student Performance Evaluation Platform<br>
        Built with Python, Streamlit, Pandas and Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)
