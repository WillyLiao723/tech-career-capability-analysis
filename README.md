# Tech Career Capability Mapping with O*NET

This project analyzes the capability structure of technology-related careers using O*NET Essential Skills and Abilities data.

It builds a foundation capability space for tech occupations and explores career clusters, direction distances, and core capabilities.

## Project Overview

Traditional career categories often rely on job titles such as Software Engineer, Data Scientist, or Systems Engineer.

However, job titles do not always reveal the underlying capability structure behind different career paths.

This project represents each technology-related occupation as a capability vector and uses clustering, dimensionality reduction, and distance analysis to answer:

1. What capabilities are commonly required across technology careers?
2. How close are different career directions such as Software Engineering, Data / AI, Algorithms, and Systems?
3. Which capabilities are universal core skills, and which are specialized differentiators?

## Data Source

The analysis uses the O*NET text database, including:

- `Occupation Data.txt`
- `Essential Skills.txt`
- `Abilities.txt`

Only the Importance scale from Essential Skills and Abilities is used.

## Methodology

The project follows these steps:

1. Download and load O*NET data
2. Filter technology-related occupations
3. Build an occupation-capability matrix
4. Standardize capability scores using `StandardScaler`
5. Apply KMeans clustering
6. Use PCA for 2D visualization
7. Calculate cosine distance between career direction centroids
8. Analyze capability roles using universality and specialization scores

## Main Results

### 1. Foundation Capability Space

![PCA Map](outputs_main_figures/figures/pca_foundation_by_cluster.png)

Technology-related occupations show interpretable clusters based on capability structure.

Software, data, mathematical, and analytical roles tend to group differently from systems, network, and engineering-oriented roles.

### 2. Career Direction Distance

![Direction Distance](outputs_main_figures/figures/direction_distance_foundation.png)

Cosine distance is used to compare the capability structure between career directions.

A smaller distance indicates more similar capability requirements.

### 3. Capability Role Analysis

![Capability Role Quadrant](outputs_main_figures/figures/capability_role_quadrant.png)

Capabilities such as Critical Thinking, Oral Comprehension, Written Comprehension, and Deductive Reasoning appear as universal core capabilities.

Mathematics, Mathematical Reasoning, and Number Facility are more specialized differentiators.

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- adjustText
- O*NET Database

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt

```

Run the analysis:

```bash
python main.py
```

The generated figures will be saved in:

```text
outputs_main_figures/figures/
```

## Project Structure

```text
.
├── README.md
├── report.md
├── main.py
├── requirements.txt
├── data/
└── outputs_main_figures/
    └── figures/
```

## Full Report

The full Chinese project report is available in [`report.md`](report.md).

## Limitations

- Career directions are assigned using job title keywords.
- O*NET reflects occupational data, not real-time job market demand.
- PCA is a two-dimensional projection and does not preserve all high-dimensional structure.
- KMeans is used as an exploratory clustering method.

## Future Work

Future improvements could include real-time job posting data from platforms such as 104, LinkedIn, or other job boards.

The analysis could also incorporate job descriptions, work activities, or skill text to reduce reliance on title-based classification.