import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from adjustText import adjust_text
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIG
# ============================================================


ONET_ZIP_URL = "https://www.onetcenter.org/dl_files/database/db_30_3_text.zip"

DATA_DIR = Path("data/onet")
ZIP_PATH = DATA_DIR / "onet_30_3_text.zip"
EXTRACT_DIR = DATA_DIR / "onet_30_3_text"

OUTPUT_DIR = Path("outputs_main_figures")
FIGURE_DIR = OUTPUT_DIR / "figures"

FORCE_DOWNLOAD = False

RANDOM_STATE = 42

K_RANGE = range(2, 9)

# 避免選到產生極小群的 k。
MIN_CLUSTER_SIZE = 3

# PCA 圖上最多標出幾個代表性職業名稱。
TOP_OCCUPATION_LABELS = 18

# 15-：Computer and Mathematical Occupations
# 17-：Architecture and Engineering Occupations
TECH_SOC_PREFIXES = ["15-", "17-"]

#用來篩選 17- 的職業。
TECH_TITLE_KEYWORDS = [
    "software", "computer", "database", "network", "web",
    "developer", "programmer", "systems", "data scientist",
    "data science", "machine learning", "artificial intelligence",
    "ai", "ml", "cloud", "devops", "embedded", "firmware",
    "statistician", "statistics", "mathematician",
    "operations research", "optimization", "industrial engineer",
]

# Career Directions 是後續解讀用的標籤。
CAREER_DIRECTIONS: Dict[str, List[str]] = {
    "Software Engineering": [
        "software developer", "software engineer", "web developer",
        "computer programmer", "application developer",
        "frontend", "front-end", "backend", "back-end", "full stack",
        "full-stack", "mobile developer", "app developer",
        "applications software", "software quality assurance",
        "software qa", "quality assurance analyst",
        "test engineer", "developer",
        "programmer analyst",
    ],

    "Data / AI": [
        "data scientist", "data science", "data engineer", "data analyst",
        "machine learning", "machine learning engineer",
        "artificial intelligence", "ai engineer", "deep learning",
        "analytics", "research scientist", "computer and information research",
        "database architect", "business intelligence analyst",
        "business intelligence", "bi analyst",
        "database administrator", "database", "data warehousing",
        "data mining", "statistical analyst",
        "predictive analytics", "natural language processing",
        "nlp", "computer vision",
    ],

    "Algorithms / Quantitative Computing": [
        "operations research", "optimization", "algorithm", "algorithms",
        "quantitative", "computational", "simulation", "numerical",
        "statistician", "statistics", "mathematician",
        "mathematical science", "operations analyst",
        "modeling", "modelling", "decision science",
        "industrial engineer", "systems engineer",
        "computational scientist", "applied mathematician",
    ],

    "Systems / Infrastructure": [
        "network", "systems administrator", "computer systems analyst",
        "cloud", "infrastructure", "devops", "platform engineer",
        "system engineer", "systems engineer",
        "network architect", "network administrator",
        "computer network architect",
        "systems analyst", "information systems",
        "site reliability", "sre",
        "security analyst", "information security",
        "cybersecurity", "computer security",
        "embedded", "firmware",
        "systems software",
    ],
}


# ============================================================
# BASIC UTILITIES
# ============================================================

def ensure_dirs() -> None:

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(x: object) -> str:

    if pd.isna(x):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def get_code_col(df: pd.DataFrame) -> str:

    for col in df.columns:
        if "O*NET-SOC Code" in col:
            return col
    raise KeyError("Cannot find O*NET-SOC Code column.")


def shorten_label(text: str, max_len: int = 32) -> str:

    text = str(text)
    return text if len(text) <= max_len else text[:max_len - 3] + "..."


# ============================================================
# DATA LOADING
# ============================================================

def download_onet_database() -> None:

    ensure_dirs()

    # 如果 zip 檔不存在，或設定為強制重新下載，就從 O*NET 網站下載資料。
    if not ZIP_PATH.exists() or FORCE_DOWNLOAD:
        print("[Download] Downloading O*NET database...")
        response = requests.get(ONET_ZIP_URL, timeout=120)
        response.raise_for_status()
        ZIP_PATH.write_bytes(response.content)  # zip 檔是 binary data，所以用 write_bytes 寫入。

    # 如果尚未解壓縮，或設定為強制重新解壓縮，就把 zip 內容解開。
    if not EXTRACT_DIR.exists() or FORCE_DOWNLOAD:
        print("[Extract] Extracting O*NET database...")
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)


def find_file(filename: str) -> Path:
    target = filename.lower()
    for path in EXTRACT_DIR.rglob("*"):
        if path.is_file() and path.name.lower() == target:
            return path
    raise FileNotFoundError(f"Cannot find {filename} in extracted O*NET files.")


def read_onet_txt(filename: str) -> pd.DataFrame:
    path = find_file(filename)
    print(f"[Read] {path}")

    # O*NET 的 .txt 檔是用 tab 分隔，因此 sep="\t"。
    # dtype=str 可以保留 SOC code 等欄位的原始格式。
    return pd.read_csv(path, sep="\t", encoding="utf-8", dtype=str, low_memory=False)


def load_onet_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """一次載入本專題需要的三張 O*NET 資料表。"""
    occupations = read_onet_txt("Occupation Data.txt")
    essential_skills = read_onet_txt("Essential Skills.txt")
    abilities = read_onet_txt("Abilities.txt")
    return occupations, essential_skills, abilities


# ============================================================
# DATA PREPARATION
# ============================================================

def filter_target_occupations(occupations: pd.DataFrame) -> pd.DataFrame:
    """從所有 O*NET 職業中篩選出本專題要分析的科技相關職業。"""
    code_col = get_code_col(occupations)

    def is_target(row: pd.Series) -> bool:
        """判斷單一職業是否屬於本專題的分析範圍。"""
        code = clean_text(row[code_col])
        title = clean_text(row["Title"]).lower()

        # 先排除不是 15- 或 17- 開頭的職業大類。
        if not any(code.startswith(prefix) for prefix in TECH_SOC_PREFIXES):
            return False

        # 15- 本身就是 Computer and Mathematical Occupations，因此全部保留。
        if code.startswith("15-"):
            return True

        # 17- 工程類職業較廣，所以再用職稱關鍵字篩選科技相關職業。
        if code.startswith("17-"):
            return any(keyword in title for keyword in TECH_TITLE_KEYWORDS)

        return False

    # apply(..., axis=1) 代表逐列判斷每個職業是否要保留。
    result = occupations[occupations.apply(is_target, axis=1)].copy()

    # 後續分析只需要職業代碼與職稱。
    result = result[[code_col, "Title"]].drop_duplicates()
    result.columns = ["soc_code", "occupation_title"]
    return result.sort_values(["soc_code", "occupation_title"]).reset_index(drop=True)


def map_occupations_to_directions(target_occupations: pd.DataFrame) -> pd.DataFrame:
    """依照職稱關鍵字，將職業標記到一個或多個 Career Directions。"""
    rows: List[dict] = []

    for _, occ in target_occupations.iterrows():
        title = str(occ["occupation_title"]).lower()

        # 檢查職稱是否包含各方向設定的關鍵字。
        # 若符合多個方向，該職業會同時被標記到多個 directions。
        matched = [
            direction
            for direction, keywords in CAREER_DIRECTIONS.items()
            if any(keyword.lower() in title for keyword in keywords)
        ]

        # 沒有符合任何方向時，保留為 Other Tech，避免資料消失。
        if not matched:
            matched = ["Other Tech"]

        # 將每個「職業－方向」對應存成一列。
        for direction in matched:
            rows.append({
                "soc_code": occ["soc_code"],
                "occupation_title": occ["occupation_title"],
                "career_direction": direction,
            })

    return pd.DataFrame(rows)


def prepare_foundation_table(
    df: pd.DataFrame,
    target_occupations: pd.DataFrame,
    domain_name: str,
) -> pd.DataFrame:
    """整理 Essential Skills 或 Abilities，建立後續能力矩陣需要的 long table。"""
    code_col = get_code_col(df)

    # 只保留目標科技職業的能力資料。
    temp = df[df[code_col].isin(target_occupations["soc_code"])].copy()

    # 將 O*NET 的 Data Value 轉成數字，無法轉換者變成 NaN 後移除。
    temp["data_value"] = pd.to_numeric(temp["Data Value"], errors="coerce")
    temp = temp.dropna(subset=["data_value"])

    # 統一欄位名稱，讓後面程式更好讀。
    temp = temp.rename(columns={
        "Element Name": "capability",
        "Scale ID": "scale_name",
    })

    # 只保留 Importance 分數，因為本專題要分析能力的重要性。
    temp["scale_name"] = temp["scale_name"].map({"IM": "Importance", "LV": "Level"})
    temp = temp[temp["scale_name"] == "Importance"].copy()

    # 合併職業名稱，讓能力資料同時有 SOC code 與 occupation title。
    temp = temp.merge(
        target_occupations,
        left_on=code_col,
        right_on="soc_code",
        how="left",
    )

    # 加上資料來源 domain，避免 Essential Skills 與 Abilities 的能力名稱混淆。
    temp["domain"] = domain_name
    temp["capability"] = temp["capability"].apply(clean_text)
    temp["capability_full"] = temp["domain"] + " | " + temp["capability"]

    return temp[[
        "soc_code", "occupation_title", "domain",
        "capability", "capability_full", "data_value",
    ]].drop_duplicates()


def build_foundation_matrix(foundation_long: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """將 long table 轉成 occupation-capability matrix，並產生原始與標準化版本。"""
    matrix_raw = foundation_long.pivot_table(
        index=["soc_code", "occupation_title"],
        columns="capability_full",
        values="data_value",
        aggfunc="mean",
    )

    # 處理無限值與缺失值：先用各能力欄位平均補值，若整欄仍缺失則補 0。
    matrix_raw = matrix_raw.replace([np.inf, -np.inf], np.nan)
    matrix_raw = matrix_raw.fillna(matrix_raw.mean()).fillna(0)

    # KMeans、PCA 與距離計算使用標準化後的矩陣，避免某些能力尺度影響過大。
    matrix_scaled = pd.DataFrame(
        StandardScaler().fit_transform(matrix_raw),
        index=matrix_raw.index,
        columns=matrix_raw.columns,
    )

    return matrix_raw, matrix_scaled


# ============================================================
# ANALYSIS FOR MAIN FIGURES
# ============================================================

def choose_best_k(matrix_scaled: pd.DataFrame) -> int:
    """測試多個 k，並用 silhouette score 與最小群大小選出較合適的群數。"""
    rows: List[dict] = []
    n_samples = matrix_scaled.shape[0]

    for k in K_RANGE:
        # K 不可以大於或等於樣本數，否則分群沒有意義。
        if k >= n_samples:
            continue

        # 對目前的 k 執行一次 KMeans，並取得每個職業的群標籤。
        labels = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=30,
        ).fit_predict(matrix_scaled)

        # 統計每一群有多少職業，避免選到只有極少數樣本的小群。
        counts = pd.Series(labels).value_counts()
        rows.append({
            "k": k,
            "silhouette_score": silhouette_score(matrix_scaled, labels),
            "min_cluster_size": counts.min(),
        })

    result = pd.DataFrame(rows)

    # 先排除最小群數量太少的 k。
    valid = result[result["min_cluster_size"] >= MIN_CLUSTER_SIZE]
    if valid.empty:
        valid = result

    # 在符合條件的 k 中，選 silhouette score 最高者。
    return int(valid.sort_values("silhouette_score", ascending=False).iloc[0]["k"])


def run_kmeans(matrix_scaled: pd.DataFrame, k: int) -> pd.DataFrame:
    """使用選出的最佳 k 進行最終 KMeans 分群，並整理成職業對應群集表。"""
    labels = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=30,
    ).fit_predict(matrix_scaled)

    # matrix_scaled 的 index 是 (soc_code, occupation_title)，轉回欄位方便後續 merge。
    result = matrix_scaled.index.to_frame(index=False)
    result.columns = ["soc_code", "occupation_title"]
    result["cluster"] = labels
    return result


def run_pca(matrix_scaled: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """使用 PCA 將高維能力矩陣降成二維，供職業能力空間圖視覺化。"""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(matrix_scaled)

    # 將 PCA 座標與原本職業代碼、職稱對回來。
    pca_df = matrix_scaled.index.to_frame(index=False)
    pca_df.columns = ["soc_code", "occupation_title"]
    pca_df["PC1"] = coords[:, 0]
    pca_df["PC2"] = coords[:, 1]

    # 記錄 PC1、PC2 分別解釋多少原始變異量。
    variance_df = pd.DataFrame({
        "component": ["PC1", "PC2"],
        "explained_variance_ratio": pca.explained_variance_ratio_,
    })

    return pca_df, variance_df


def build_direction_distance(
    matrix_scaled: pd.DataFrame,
    direction_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """計算不同 Career Directions 之間的能力距離。"""
    centroids = []

    for direction in CAREER_DIRECTIONS:
        # 取出屬於目前 direction 的職業。
        part = direction_mapping[direction_mapping["career_direction"] == direction]

        # 建立可用來索引 matrix_scaled 的 key：(soc_code, occupation_title)。
        keys = sorted({
            (row["soc_code"], row["occupation_title"])
            for _, row in part.iterrows()
            if (row["soc_code"], row["occupation_title"]) in matrix_scaled.index
        })

        if keys:
            # centroid 代表該 direction 的平均能力向量。
            centroid = matrix_scaled.loc[keys].mean(axis=0)
            centroid.name = direction
            centroids.append(centroid)

    centroid_df = pd.DataFrame(centroids)

    # 用 cosine distance 比較各 direction centroid 的能力結構差異。
    distance = cosine_distances(centroid_df.values)
    return pd.DataFrame(distance, index=centroid_df.index, columns=centroid_df.index)


def build_capability_roles(
    matrix_raw: pd.DataFrame,
    direction_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """計算每項 capability 的通用性與專精性，並分類其能力角色。"""
    direction_means = []

    for direction in CAREER_DIRECTIONS:
        part = direction_mapping[direction_mapping["career_direction"] == direction]
        keys = sorted({
            (row["soc_code"], row["occupation_title"])
            for _, row in part.iterrows()
            if (row["soc_code"], row["occupation_title"]) in matrix_raw.index
        })

        if keys:
            # 使用原始 Importance 分數計算各方向的平均能力需求，方便解釋能力本身的重要性。
            mean_row = matrix_raw.loc[keys].mean(axis=0)
            mean_row.name = direction
            direction_means.append(mean_row)

    direction_means = pd.DataFrame(direction_means)

    rows = []
    for capability in direction_means.columns:
        # values 是某一項能力在不同 Career Directions 中的平均分數。
        values = direction_means[capability].to_numpy(dtype=float)
        rows.append({
            "capability": capability,
            "capability_name": capability.split(" | ", 1)[1],
            "universality_score": float(np.mean(values)),          # 平均越高，代表越普遍重要。
            "specialization_score": float(np.std(values, ddof=0)), # 標準差越高，代表越能區分方向。
        })

    result = pd.DataFrame(rows)

    # 使用分位數建立相對門檻，避免手動指定固定分數。
    high_universality = result["universality_score"].quantile(0.70)
    high_specialization = result["specialization_score"].quantile(0.70)
    low_specialization = result["specialization_score"].quantile(0.35)
    median_universality = result["universality_score"].median()

    def classify(row: pd.Series) -> str:
        """根據 universality 與 specialization 將能力分成不同角色。"""
        if row["universality_score"] >= high_universality and row["specialization_score"] <= low_specialization:
            return "Universal Core"
        if row["specialization_score"] >= high_specialization and row["universality_score"] >= median_universality:
            return "Specialized Differentiator"
        if row["specialization_score"] >= high_specialization:
            return "Niche Differentiator"
        return "Peripheral / Supporting"

    result["capability_role"] = result.apply(classify, axis=1)
    return result


# ============================================================
# MAIN FIGURES
# ============================================================

def plot_pca_by_cluster(
    pca_df: pd.DataFrame,
    cluster_assignments: pd.DataFrame,
    variance_df: pd.DataFrame,
) -> None:
    """繪製主圖一：PCA 二維能力空間，並用顏色標示 KMeans 群集。"""
    data = pca_df.merge(cluster_assignments, on=["soc_code", "occupation_title"])

    plt.figure(figsize=(11, 8))
    ax = plt.gca()

    # 每個 cluster 用不同顏色畫出。
    for cluster_id, group in data.groupby("cluster"):
        ax.scatter(
            group["PC1"],
            group["PC2"],
            label=f"Cluster {cluster_id}",
            alpha=0.75,
            s=55,
        )

    # 只標出距離中心較遠的代表性職業，避免整張圖文字過多。
    data["distance_from_origin"] = np.sqrt(data["PC1"] ** 2 + data["PC2"] ** 2)
    label_df = data.sort_values("distance_from_origin", ascending=False).head(TOP_OCCUPATION_LABELS)

    texts = [
        ax.text(row["PC1"], row["PC2"], shorten_label(row["occupation_title"]), fontsize=8)
        for _, row in label_df.iterrows()
    ]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    # 在座標軸標籤中顯示 PC1、PC2 的解釋變異比例。
    pc1 = variance_df.loc[variance_df["component"] == "PC1", "explained_variance_ratio"].iloc[0]
    pc2 = variance_df.loc[variance_df["component"] == "PC2", "explained_variance_ratio"].iloc[0]

    ax.set_xlabel(f"PC1 ({pc1:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pc2:.1%} variance)")
    ax.set_title("PCA Map of Foundation Capability Space by Natural Clusters")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "pca_foundation_by_cluster.png", dpi=220)
    plt.close()


def plot_direction_distance_heatmap(distance_matrix: pd.DataFrame) -> None:
    """繪製主圖二：Career Directions 之間的 cosine distance 熱圖。"""
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    image = ax.imshow(distance_matrix.values, aspect="auto")
    plt.colorbar(image, ax=ax, label="Cosine distance")

    ax.set_xticks(np.arange(distance_matrix.shape[1]))
    ax.set_yticks(np.arange(distance_matrix.shape[0]))
    ax.set_xticklabels(distance_matrix.columns, rotation=35, ha="right")
    ax.set_yticklabels(distance_matrix.index)

    # 在每個格子中央標上距離數值，方便直接讀圖。
    for i in range(distance_matrix.shape[0]):
        for j in range(distance_matrix.shape[1]):
            ax.text(j, i, f"{distance_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)

    ax.set_title("Capability Distance Between Career Directions")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "direction_distance_foundation.png", dpi=220)
    plt.close()


def plot_capability_role_quadrant(capability_roles: pd.DataFrame) -> None:
    """繪製主圖三：用 universality 與 specialization 呈現能力角色。"""
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # 不同能力角色用不同顏色呈現。
    for role, group in capability_roles.groupby("capability_role"):
        ax.scatter(
            group["specialization_score"],
            group["universality_score"],
            label=role,
            alpha=0.75,
            s=55,
        )

    # 虛線是中位數參考線，用來輔助讀圖；實際分類使用的是前面 quantile 門檻。
    ax.axvline(capability_roles["specialization_score"].median(), color="gray", linestyle="--", linewidth=1)
    ax.axhline(capability_roles["universality_score"].median(), color="gray", linestyle="--", linewidth=1)

    # 挑選最具代表性的能力標籤，避免所有點都標字造成圖面擁擠。
    label_df = pd.concat([
        capability_roles[capability_roles["capability_role"] == "Universal Core"]
        .sort_values("universality_score", ascending=False)
        .head(6),
        capability_roles[capability_roles["capability_role"] == "Specialized Differentiator"]
        .sort_values("specialization_score", ascending=False)
        .head(6),
        capability_roles[capability_roles["capability_role"] == "Niche Differentiator"]
        .sort_values("specialization_score", ascending=False)
        .head(4),
    ]).drop_duplicates("capability")

    texts = [
        ax.text(
            row["specialization_score"],
            row["universality_score"],
            shorten_label(row["capability_name"], 28),
            fontsize=8,
        )
        for _, row in label_df.iterrows()
    ]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    ax.set_xlabel("Specialization score: variation across directions")
    ax.set_ylabel("Universality score: average importance across directions")
    ax.set_title("Capability Roles: Universal Core vs Specialized Differentiators")
    ax.grid(True, alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout(rect=[0, 0, 0.82, 1])
    plt.savefig(FIGURE_DIR / "capability_role_quadrant.png", dpi=220)
    plt.close()


# ============================================================
# PIPELINE
# ============================================================

def run_pipeline() -> None:
    """主流程：從下載資料到輸出三張主圖。"""
    ensure_dirs()
    download_onet_database()

    # 1. 讀取 O*NET 原始資料。
    occupations, essential_skills, abilities = load_onet_tables()

    # 2. 篩選科技相關職業，並建立職業到 Career Directions 的對應。
    target_occupations = filter_target_occupations(occupations)
    direction_mapping = map_occupations_to_directions(target_occupations)

    # 3. 整理 Essential Skills 與 Abilities，合併成 Foundation Capability 資料。
    essential_long = prepare_foundation_table(essential_skills, target_occupations, "Essential Skills")
    abilities_long = prepare_foundation_table(abilities, target_occupations, "Abilities")
    foundation_long = pd.concat([essential_long, abilities_long], ignore_index=True)

    # 4. 建立原始與標準化能力矩陣。
    foundation_raw, foundation_scaled = build_foundation_matrix(foundation_long)

    # 5. 分析職業層次：選 k、執行 KMeans、做 PCA。
    best_k = choose_best_k(foundation_scaled)
    cluster_assignments = run_kmeans(foundation_scaled, best_k)
    pca_df, variance_df = run_pca(foundation_scaled)

    # 6. 分析方向層次與能力層次。
    direction_distance = build_direction_distance(foundation_scaled, direction_mapping)
    capability_roles = build_capability_roles(foundation_raw, direction_mapping)

    # 7. 輸出三張主圖。
    plot_pca_by_cluster(pca_df, cluster_assignments, variance_df)
    plot_direction_distance_heatmap(direction_distance)
    plot_capability_role_quadrant(capability_roles)

    print("Done.")
    print(f"Best k: {best_k}")
    print(f"Main figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    run_pipeline()
