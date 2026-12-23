from flask import Flask, request, redirect, url_for, flash, render_template_string
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================================================
# FLASK APPLICATION CONFIGURATION
# =========================================================

app = Flask(__name__)
app.secret_key = "change-this-secret-key-before-deployment"

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "student_assessments.csv"

CRITERIA = {
    "ai_ml_fundamentals": 10,
    "python_programming": 15,
    "data_preprocessing": 10,
    "ml_algorithms": 15,
    "model_training_testing": 15,
    "mini_project_development": 20,
    "presentation_communication": 10,
    "attendance_participation": 5,
}

PERFORMANCE_ORDER = [
    "Excellent", "Very Good", "Good",
    "Average", "Needs Improvement", "Requires Training"
]

# =========================================================
# DATA AND PERFORMANCE HELPERS
# =========================================================

def ensure_dataset():
    """Check that the expected dataset exists before the app is used."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}. "
            "Make sure dataset/student_assessments.csv exists."
        )


def load_dataset():
    """Load the project's student assessment CSV."""
    ensure_dataset()
    df = pd.read_csv(DATASET_PATH)

    required_columns = ["student_id", *CRITERIA.keys(),
                        "total_marks", "grade", "performance_level"]
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df


def calculate_performance(marks):
    """Calculate total marks, grade and performance from the eight criteria."""
    total = int(sum(int(marks[name]) for name in CRITERIA))

    if total >= 90:
        grade, performance = "A+", "Excellent"
    elif total >= 80:
        grade, performance = "A", "Very Good"
    elif total >= 70:
        grade, performance = "B", "Good"
    elif total >= 60:
        grade, performance = "C", "Average"
    elif total >= 50:
        grade, performance = "D", "Needs Improvement"
    else:
        grade, performance = "F", "Requires Training"

    return total, grade, performance


def save_student(record):
    """Append a newly assessed student to the existing CSV dataset."""
    df = load_dataset()

    if str(record["student_id"]).strip() in df["student_id"].astype(str).values:
        raise ValueError("That Student ID already exists.")

    new_row = pd.DataFrame([record])
    updated = pd.concat([df, new_row], ignore_index=True)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(DATASET_PATH, index=False)


def get_dashboard_stats(df):
    total_students = len(df)
    average_marks = float(df["total_marks"].mean()) if total_students else 0
    highest_marks = int(df["total_marks"].max()) if total_students else 0
    lowest_marks = int(df["total_marks"].min()) if total_students else 0

    return {
        "total_students": total_students,
        "average_marks": round(average_marks, 2),
        "highest_marks": highest_marks,
        "lowest_marks": lowest_marks,
        "pass_count": int((df["total_marks"] >= 50).sum()),
        "support_count": int((df["total_marks"] < 50).sum()),
    }


def make_cluster_summary(df):
    """Create K-Means groups from the eight criterion scores.

    This is exploratory clustering, not a grade-prediction classifier.
    """
    if len(df) < 3:
        return None, None, None

    features = df[list(CRITERIA.keys())].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    cluster_count = min(3, len(df))
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    clustered = df.copy()
    clustered["cluster"] = labels

    distribution = (
        clustered["cluster"].value_counts().sort_index().to_dict()
    )
    profile = (
        clustered.groupby("cluster")[list(CRITERIA.keys())]
        .mean().round(2)
    )

    return clustered, distribution, profile


# =========================================================
# SHARED PAGE TEMPLATE AND DARK NAVY / ELECTRIC BLUE THEME
# =========================================================

BASE_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ page_title }} | EduPredict AI</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg: #070D1B;
            --sidebar: #0D1729;
            --panel: #0E192A;
            --panel-2: #111F34;
            --border: #263852;
            --text: #F4F7FF;
            --muted: #91A2BA;
            --blue: #347FF0;
            --blue-light: #65A5FF;
            --green: #39C98A;
            --red: #F07878;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            min-height: 100vh;
            font-family: Inter, Segoe UI, Arial, sans-serif;
            background: radial-gradient(circle at 55% 0%, rgba(25,75,145,.18), transparent 36%), var(--bg);
            color: var(--text);
        }
        .layout { display: flex; min-height: 100vh; }
        .sidebar {
            width: 252px; flex-shrink: 0; padding: 28px 18px;
            background: linear-gradient(180deg, #0D1729 0%, #101D33 100%);
            border-right: 1px solid #1D2D47;
        }
        .brand { padding: 5px 9px 25px; }
        .brand-icon { font-size: 32px; }
        .brand h2 { margin: 8px 0 4px; font-size: 21px; }
        .brand p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.5; }
        .nav-label {
            color: #71839D; font-size: 10px; font-weight: 800;
            letter-spacing: 1.5px; padding: 12px 10px;
        }
        .nav a {
            display: block; text-decoration: none; color: #B9C7DA;
            padding: 12px 13px; margin: 5px 0; border-radius: 10px;
            border: 1px solid transparent; font-size: 14px; transition: .2s;
        }
        .nav a:hover, .nav a.active {
            color: white; background: rgba(38,115,235,.14);
            border-color: #244D83;
        }
        .status {
            margin: 30px 5px 0; padding: 13px; border-radius: 12px;
            background: rgba(255,255,255,.055); border: 1px solid var(--border);
            color: #B8C7DB; font-size: 12px; line-height: 1.9;
        }
        .dot { color: #59D69B; }
        .main { flex: 1; min-width: 0; padding: 36px clamp(20px, 4vw, 58px); }
        .topline {
            display: flex; justify-content: space-between; align-items: center;
            gap: 15px; margin-bottom: 28px;
        }
        .eyebrow { color: var(--blue-light); font-size: 11px; font-weight: 800; letter-spacing: 1.6px; text-transform: uppercase; }
        h1 {
            margin: 8px 0 9px; font-size: clamp(27px, 3vw, 37px);
            letter-spacing: -.8px; color: white;
        }
        h1 span { color: var(--blue-light); }
        h2 { font-size: 19px; margin: 0 0 15px; color: #E6EEFC; }
        h3 { font-size: 15px; color: #DCE9FF; margin: 0 0 12px; }
        p.lead { color: var(--muted); margin: 0; line-height: 1.65; max-width: 760px; }
        .hero {
            background: linear-gradient(135deg, #111F34 0%, #101B2D 55%, #10213B 100%);
            border: 1px solid #2A4262; border-radius: 17px; padding: 23px 25px;
            margin-bottom: 22px; box-shadow: 0 10px 30px rgba(0,0,0,.16);
        }
        .hero strong { font-size: 17px; }
        .hero p { color: #AABBD1; margin: 8px 0 0; line-height: 1.6; }
        .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 15px; margin: 18px 0; }
        .grid.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .card {
            background: linear-gradient(145deg, #111D30, #0D1728);
            border: 1px solid var(--border); border-radius: 15px; padding: 19px;
            box-shadow: 0 8px 24px rgba(0,0,0,.14); min-width: 0;
        }
        .metric-label { color: #9EADC3; font-size: 12px; margin-bottom: 10px; }
        .metric-value { color: #F4F7FF; font-size: 27px; font-weight: 750; }
        .metric-note { color: #6F87A7; font-size: 11px; margin-top: 7px; }
        .section { margin-top: 23px; }
        .section-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
        .muted { color: var(--muted); font-size: 13px; line-height: 1.6; }
        .chart-card { min-height: 300px; }
        .chart-wrap { height: 245px; position: relative; }
        label { display: block; color: #C6D3E5; font-size: 13px; margin: 0 0 7px; }
        input, select {
            width: 100%; background: #0A1424; border: 1px solid #2A3B55;
            color: #F4F7FF; border-radius: 9px; padding: 11px 12px;
            outline: none; font: inherit;
        }
        input:focus, select:focus { border-color: var(--blue); box-shadow: 0 0 0 2px rgba(52,127,240,.15); }
        input[type=number] { appearance: textfield; }
        .form-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 15px; }
        .field { margin-bottom: 14px; }
        .hint { color: #7186A3; font-size: 11px; margin-top: 5px; }
        .btn {
            display: inline-block; border: 0; cursor: pointer; text-decoration: none;
            background: linear-gradient(100deg, #1768E8 0%, #398BFF 100%);
            color: white; border-radius: 10px; padding: 12px 18px;
            font-weight: 750; font-size: 13px; box-shadow: 0 7px 18px rgba(25,105,232,.20);
        }
        .btn:hover { background: linear-gradient(100deg, #0F5DD8, #287BEF); transform: translateY(-1px); }
        .btn.secondary { background: #172943; border: 1px solid #2B4568; box-shadow: none; }
        .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }
        table { width: 100%; border-collapse: collapse; min-width: 700px; font-size: 12px; }
        th { text-align: left; color: #9DB5D4; background: #13233A; padding: 12px; white-space: nowrap; }
        td { color: #D3DEED; padding: 11px 12px; border-top: 1px solid #1E3049; white-space: nowrap; }
        tr:hover td { background: rgba(50,110,190,.07); }
        .badge { display: inline-block; padding: 5px 9px; border-radius: 20px; font-size: 11px; background: #17365B; color: #91C2FF; }
        .flash { padding: 12px 15px; margin: 0 0 15px; border-radius: 10px; border: 1px solid #2A4262; background: #111F34; color: #DCE9FF; font-size: 13px; }
        .flash.error { border-color: #713B4A; color: #FFC0C0; background: #291722; }
        .flash.success { border-color: #245D4B; color: #B9F5D7; background: #10271F; }
        .result { border: 1px solid #2A4262; background: linear-gradient(135deg,#111F34,#10213B); border-radius: 14px; padding: 18px; margin-top: 18px; }
        .result-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 12px; }
        .result strong { display: block; font-size: 24px; margin-top: 5px; }
        .footer { color: #637894; font-size: 11px; margin-top: 35px; padding-top: 17px; border-top: 1px solid #1C2B41; }
        .empty { padding: 24px; text-align: center; color: var(--muted); }
        @media (max-width: 900px) {
            .sidebar { width: 210px; }
            .grid { grid-template-columns: repeat(2,minmax(0,1fr)); }
        }
        @media (max-width: 680px) {
            .layout { display: block; }
            .sidebar { width: 100%; padding: 14px; border-right: 0; border-bottom: 1px solid var(--border); }
            .brand { padding: 4px 8px 10px; }
            .brand-icon { display: none; }
            .nav { display: flex; flex-wrap: wrap; gap: 5px; }
            .nav-label, .status { display: none; }
            .nav a { padding: 9px 10px; font-size: 12px; margin: 0; }
            .main { padding: 24px 15px; }
            .grid, .grid.two, .form-grid { grid-template-columns: 1fr; }
            .result-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
<div class="layout">
    <aside class="sidebar">
        <div class="brand">
            <div class="brand-icon">🎓</div>
            <h2>EduPredict AI</h2>
            <p>Student Performance Analytics</p>
        </div>
        <div class="nav-label">MAIN MENU</div>
        <nav class="nav">
            <a href="{{ url_for('dashboard') }}" class="{{ 'active' if active == 'dashboard' else '' }}">▦ &nbsp; Dashboard</a>
            <a href="{{ url_for('assessment') }}" class="{{ 'active' if active == 'assessment' else '' }}">✎ &nbsp; Student Assessment</a>
            <a href="{{ url_for('dataset_analysis') }}" class="{{ 'active' if active == 'dataset' else '' }}">▤ &nbsp; Dataset Analysis</a>
            <a href="{{ url_for('ml_analysis') }}" class="{{ 'active' if active == 'ml' else '' }}">◈ &nbsp; ML Analysis</a>
            <a href="{{ url_for('student_records') }}" class="{{ 'active' if active == 'records' else '' }}">☷ &nbsp; Student Records</a>
        </nav>
        <div class="status">
            <strong>System status</strong><br>
            <span class="dot">●</span> Dataset connected<br>
            <span class="dot">●</span> Flask application active
        </div>
    </aside>
    <main class="main">
        <div class="topline">
            <div>
                <div class="eyebrow">AI &amp; ML STUDENT EVALUATION</div>
                <h1>{{ page_title }}</h1>
                <p class="lead">{{ description }}</p>
            </div>
            <span class="badge">● &nbsp; System active</span>
        </div>

        {% with messages = get_flashed_messages(with_categories=true) %}
            {% for category, message in messages %}
                <div class="flash {{ category }}">{{ message }}</div>
            {% endfor %}
        {% endwith %}

        {{ content|safe }}

        <div class="footer">EduPredict AI &nbsp;·&nbsp; Student Performance Evaluation &nbsp;·&nbsp; Built with Python, Flask and Scikit-learn</div>
    </main>
</div>
</body>
</html>
"""

def render_page(active, page_title, description, content, **context):
    # Render the page-specific HTML first so its Jinja variables are evaluated.
    rendered_content = render_template_string(content, **context)

    # Then insert the completed page content into the shared layout.
    return render_template_string(
        BASE_TEMPLATE,
        active=active,
        page_title=page_title,
        description=description,
        content=rendered_content
    )


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
@app.route("/dashboard")
def dashboard():
    df = load_dataset()
    stats = get_dashboard_stats(df)

    performance_counts = (
        df["performance_level"].value_counts()
        .reindex(PERFORMANCE_ORDER, fill_value=0)
    )

    content = """
    <div class="hero">
        <strong>Welcome to EduPredict AI</strong>
        <p>Track student assessment outcomes and explore patterns across the eight evaluation criteria.</p>
    </div>

    <div class="grid">
        <div class="card"><div class="metric-label">👥 TOTAL STUDENTS</div><div class="metric-value">{{ total }}</div><div class="metric-note">Students in the dataset</div></div>
        <div class="card"><div class="metric-label">📈 AVERAGE MARKS</div><div class="metric-value">{{ average }}</div><div class="metric-note">Out of 100</div></div>
        <div class="card"><div class="metric-label">🏆 HIGHEST MARKS</div><div class="metric-value">{{ highest }}</div><div class="metric-note">Top recorded score</div></div>
        <div class="card"><div class="metric-label">📉 LOWEST MARKS</div><div class="metric-value">{{ lowest }}</div><div class="metric-note">Lowest recorded score</div></div>
        <div class="card"><div class="metric-label">✓ SCORED 50 OR ABOVE</div><div class="metric-value">{{ passed }}</div><div class="metric-note">Students scoring 50+</div></div>
        <div class="card"><div class="metric-label">! BELOW 50</div><div class="metric-value">{{ support }}</div><div class="metric-note">May benefit from support</div></div>
    </div>

    <div class="grid two">
        <div class="card chart-card">
            <h2>Performance Distribution</h2>
            <div class="chart-wrap"><canvas id="performanceChart"></canvas></div>
        </div>
        <div class="card chart-card">
            <h2>Total Marks Distribution</h2>
            <div class="chart-wrap"><canvas id="marksChart"></canvas></div>
        </div>
    </div>
    <script>
    const chartText = '#AABBD1';
    new Chart(document.getElementById('performanceChart'), {
        type: 'bar',
        data: {
            labels: {{ performance_labels|tojson }},
            datasets: [{ label: 'Students', data: {{ performance_values|tojson }},
                backgroundColor: '#347FF0', borderRadius: 7 }]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { ticks: { color: chartText }, grid: { display: false } },
                      y: { beginAtZero: true, ticks: { color: chartText }, grid: { color: '#203149' } } } }
    });
    new Chart(document.getElementById('marksChart'), {
        type: 'bar',
        data: {
            labels: {{ marks_labels|tojson }},
            datasets: [{ label: 'Students', data: {{ marks_values|tojson }},
                backgroundColor: '#39A0FF', borderRadius: 7 }]
        },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { ticks: { color: chartText }, grid: { display: false } },
                      y: { beginAtZero: true, ticks: { color: chartText }, grid: { color: '#203149' } } } }
    });
    </script>
    """

    # Ten-mark score ranges for the histogram-like chart.
    bins = list(range(0, 101, 10))
    counts, edges = np.histogram(df["total_marks"], bins=bins)
    marks_labels = [f"{int(edges[i])}-{int(edges[i+1])-1}" for i in range(len(counts))]

    return render_page(
        "dashboard", "Student Performance Dashboard",
        "A clear overview of student assessments, results and skill performance.",
        content,
        total=stats["total_students"], average=stats["average_marks"],
        highest=stats["highest_marks"], lowest=stats["lowest_marks"],
        passed=stats["pass_count"], support=stats["support_count"],
        performance_labels=performance_counts.index.tolist(),
        performance_values=performance_counts.astype(int).tolist(),
        marks_labels=marks_labels, marks_values=counts.astype(int).tolist()
    )


# =========================================================
# STUDENT ASSESSMENT
# =========================================================

@app.route("/assessment", methods=["GET", "POST"])
def assessment():
    result = None

    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()

        if not student_id:
            flash("Please enter a Student ID.", "error")
        else:
            try:
                current_df = load_dataset()
                if student_id in current_df["student_id"].astype(str).values:
                    raise ValueError("This Student ID already exists. Please use a unique ID.")

                marks = {}
                for column, maximum in CRITERIA.items():
                    raw_value = request.form.get(column, "")
                    value = int(raw_value)
                    if value < 0 or value > maximum:
                        raise ValueError(
                            f"{column.replace('_', ' ').title()} must be between 0 and {maximum}."
                        )
                    marks[column] = value

                total, grade, performance = calculate_performance(marks)
                record = {
                    "student_id": student_id,
                    **marks,
                    "total_marks": total,
                    "grade": grade,
                    "performance_level": performance,
                    "data_type": "Trainer Assessment"
                }
                save_student(record)
                result = {
                    "student_id": student_id,
                    "total": total,
                    "grade": grade,
                    "performance": performance
                }
                flash("Assessment saved successfully!", "success")

            except ValueError as error:
                flash(str(error), "error")
            except Exception as error:
                flash(f"Could not save the assessment: {error}", "error")

    content = """
    <div class="hero">
        <strong>How to use this page</strong>
        <p>Enter a unique Student ID, award marks for all eight criteria, then select Save &amp; Evaluate Student. The system calculates the total and grade automatically.</p>
    </div>
    <div class="card">
        <form method="POST">
            <h2>Student Details</h2>
            <div class="field">
                <label for="student_id">Student ID</label>
                <input id="student_id" name="student_id" type="text" placeholder="Example: STU501" required>
            </div>
            <div class="section">
                <h2>Evaluation Criteria</h2>
                <p class="muted">Enter whole-number marks within each maximum limit.</p>
                <div class="form-grid">
                    {% for column, maximum in criteria.items() %}
                    <div class="field">
                        <label for="{{ column }}">{{ column.replace('_', ' ').title() }} <span class="muted">(Max: {{ maximum }})</span></label>
                        <input id="{{ column }}" name="{{ column }}" type="number" min="0" max="{{ maximum }}" value="0" required>
                    </div>
                    {% endfor %}
                </div>
            </div>
            <button class="btn" type="submit">Save &amp; Evaluate Student</button>
        </form>
    </div>
    {% if result %}
    <div class="result">
        <h2>Student Performance Result</h2>
        <p class="muted">Assessment saved for {{ result.student_id }}.</p>
        <div class="result-grid">
            <div><span class="muted">TOTAL MARKS</span><strong>{{ result.total }}/100</strong></div>
            <div><span class="muted">GRADE</span><strong>{{ result.grade }}</strong></div>
            <div><span class="muted">PERFORMANCE</span><strong style="font-size:19px">{{ result.performance }}</strong></div>
        </div>
        <p class="muted">{{ advice }}</p>
    </div>
    {% endif %}
    """
    advice = ""
    if result:
        if result["total"] < 50:
            advice = "This student may benefit from additional training and academic support."
        elif result["total"] < 60:
            advice = "Further improvement in the evaluation criteria is recommended."
        else:
            advice = "Performance evaluation completed."

    return render_page(
        "assessment", "Student Assessment",
        "Enter a student's marks for each evaluation criterion.",
        content, criteria=CRITERIA, result=result, advice=advice
    )


# =========================================================
# DATASET ANALYSIS
# =========================================================

@app.route("/dataset-analysis")
def dataset_analysis():
    df = load_dataset()
    summary = df[list(CRITERIA.keys()) + ["total_marks"]].describe().round(2)
    averages = df[list(CRITERIA.keys())].mean().round(2).sort_values(ascending=False)

    table_columns = df.columns.tolist()
    rows = df.head(100).to_dict(orient="records")
    summary_rows = [
        {"statistic": str(index), **row.to_dict()}
        for index, row in summary.iterrows()
    ]

    content = """
    <div class="grid">
        <div class="card"><div class="metric-label">TOTAL ROWS</div><div class="metric-value">{{ row_count }}</div></div>
        <div class="card"><div class="metric-label">TOTAL COLUMNS</div><div class="metric-value">{{ column_count }}</div></div>
        <div class="card"><div class="metric-label">MISSING VALUES</div><div class="metric-value">{{ missing }}</div></div>
    </div>
    <div class="card section">
        <div class="section-head"><h2>Dataset Preview</h2><span class="badge">First 100 records</span></div>
        <div class="table-wrap"><table>
            <thead><tr>{% for col in columns %}<th>{{ col.replace('_',' ').title() }}</th>{% endfor %}</tr></thead>
            <tbody>{% for row in rows %}<tr>{% for col in columns %}<td>{{ row[col] }}</td>{% endfor %}</tr>{% endfor %}</tbody>
        </table></div>
    </div>
    <div class="grid two">
        <div class="card">
            <h2>Average Marks by Criteria</h2>
            <div class="chart-wrap"><canvas id="averageChart"></canvas></div>
        </div>
        <div class="card">
            <h2>Statistical Summary</h2>
            <div class="table-wrap"><table>
                <thead><tr><th>Statistic</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th></tr></thead>
                <tbody>{% for row in summary_rows %}<tr><td>{{ row.statistic }}</td><td>{{ row.get('mean','') }}</td><td>{{ row.get('std','') }}</td><td>{{ row.get('min','') }}</td><td>{{ row.get('max','') }}</td></tr>{% endfor %}</tbody>
            </table></div>
        </div>
    </div>
    <script>
    new Chart(document.getElementById('averageChart'), {
        type: 'bar',
        data: { labels: {{ average_labels|tojson }},
            datasets: [{ label: 'Average marks', data: {{ average_values|tojson }},
                backgroundColor: '#347FF0', borderRadius: 6 }] },
        options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { beginAtZero: true, ticks: { color: '#AABBD1' }, grid: { color: '#203149' } },
                      y: { ticks: { color: '#AABBD1' }, grid: { display: false } } } }
    });
    </script>
    """

    return render_page(
        "dataset", "Dataset Analysis",
        "Inspect the assessment dataset, summary statistics and evaluation criteria.",
        content,
        row_count=len(df), column_count=len(df.columns),
        missing=int(df.isnull().sum().sum()),
        columns=table_columns, rows=rows, summary_rows=summary_rows,
        average_labels=[name.replace("_", " ").title() for name in averages.index],
        average_values=averages.astype(float).tolist()
    )


# =========================================================
# MACHINE LEARNING ANALYSIS
# =========================================================

@app.route("/ml-analysis")
def ml_analysis():
    df = load_dataset()
    clustered, distribution, profile = make_cluster_summary(df)

    if clustered is None:
        flash("At least three student records are needed for clustering.", "error")
        return redirect(url_for("dashboard"))

    cluster_labels = [f"Cluster {int(key)}" for key in distribution.keys()]
    cluster_values = [int(value) for value in distribution.values()]

    profile_rows = []
    for cluster_id, row in profile.iterrows():
        profile_rows.append({
            "cluster": f"Cluster {cluster_id}",
            "averages": [round(float(row[column]), 2) for column in CRITERIA]
        })

    content = """
    <div class="hero">
        <strong>K-Means Student Skill Clustering</strong>
        <p>The model groups students with similar scores across the eight assessment criteria. These clusters describe score patterns; they are not predicted grades or validated risk labels.</p>
    </div>
    <div class="grid two">
        <div class="card chart-card">
            <h2>Cluster Distribution</h2>
            <div class="chart-wrap"><canvas id="clusterChart"></canvas></div>
        </div>
        <div class="card">
            <h2>Cluster Summary</h2>
            {% for item in profile_rows %}
            <div style="padding:12px 0;border-bottom:1px solid #203149">
                <strong>{{ item.cluster }}</strong>
                <p class="muted">Average marks across all eight criteria are calculated from the students in this group.</p>
                <div class="muted">{{ item.averages|join(' · ') }}</div>
            </div>
            {% endfor %}
        </div>
    </div>
    <div class="card section">
        <h2>Student Cluster Assignments</h2>
        <div class="table-wrap"><table>
            <thead><tr><th>Student ID</th><th>Total Marks</th><th>Grade</th><th>Performance</th><th>Cluster</th></tr></thead>
            <tbody>{% for row in cluster_rows %}<tr><td>{{ row.student_id }}</td><td>{{ row.total_marks }}</td><td>{{ row.grade }}</td><td>{{ row.performance_level }}</td><td><span class="badge">Cluster {{ row.cluster }}</span></td></tr>{% endfor %}</tbody>
        </table></div>
    </div>
    <script>
    new Chart(document.getElementById('clusterChart'), {
        type: 'doughnut',
        data: { labels: {{ cluster_labels|tojson }},
            datasets: [{ data: {{ cluster_values|tojson }},
                backgroundColor: ['#347FF0','#39A0FF','#7668E8'], borderColor: '#0E192A', borderWidth: 4 }] },
        options: { responsive: true, maintainAspectRatio: false,
            plugins: { legend: { position: 'bottom', labels: { color: '#AABBD1' } } } }
    });
    </script>
    """

    cluster_rows = clustered[
        ["student_id", "total_marks", "grade", "performance_level", "cluster"]
    ].to_dict(orient="records")

    return render_page(
        "ml", "Machine Learning Analysis",
        "Explore groups of students with similar assessment-score patterns.",
        content, cluster_labels=cluster_labels, cluster_values=cluster_values,
        profile_rows=profile_rows, cluster_rows=cluster_rows
    )


# =========================================================
# STUDENT RECORDS
# =========================================================

@app.route("/student-records")
def student_records():
    df = load_dataset()
    search_term = request.args.get("search", "").strip()

    if search_term:
        mask = df["student_id"].astype(str).str.contains(
            search_term, case=False, na=False
        )
        filtered = df[mask]
    else:
        filtered = df

    columns = df.columns.tolist()
    rows = filtered.to_dict(orient="records")

    content = """
    <div class="card">
        <div class="section-head">
            <h2>Student Records</h2>
            <span class="badge">{{ count }} records</span>
        </div>
        <form method="GET" class="form-grid" style="align-items:end">
            <div class="field">
                <label for="search">Search by Student ID</label>
                <input id="search" name="search" value="{{ search_term }}" placeholder="Enter Student ID">
            </div>
            <div class="field">
                <button class="btn" type="submit">Search Records</button>
                <a class="btn secondary" href="{{ url_for('student_records') }}">Clear</a>
            </div>
        </form>
        {% if rows %}
        <div class="table-wrap"><table>
            <thead><tr>{% for col in columns %}<th>{{ col.replace('_',' ').title() }}</th>{% endfor %}</tr></thead>
            <tbody>{% for row in rows %}<tr>{% for col in columns %}<td>{{ row[col] }}</td>{% endfor %}</tr>{% endfor %}</tbody>
        </table></div>
        {% else %}
        <div class="empty">No matching student records found.</div>
        {% endif %}
    </div>
    """
    return render_page(
        "records", "Student Records",
        "View and search student assessment records stored in the dataset.",
        content, columns=columns, rows=rows, count=len(filtered),
        search_term=search_term
    )


# =========================================================
# ERROR HANDLERS
# =========================================================

@app.errorhandler(FileNotFoundError)
def handle_missing_dataset(error):
    return (
        "<h2>Dataset file not found</h2>"
        "<p>Check that dataset/student_assessments.csv exists inside your project folder.</p>"
        f"<p>{error}</p>",
        500
    )


@app.errorhandler(Exception)
def handle_general_error(error):
    app.logger.exception("Application error")
    return (
        "<h2>Something went wrong</h2>"
        "<p>Check the PowerShell terminal for the detailed error message.</p>",
        500
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    app.run(debug=True)
