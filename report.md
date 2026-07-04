\# 科技職涯能力結構分析：以 O\\\*NET 建立職涯能力地圖

\### 以 Essential Skills 與 Abilities 探討科技職涯的群聚、方向距離與核心能力



\---



\## 一、基本資料



| 項目 | 內容 |

|---|---|

| 專題題目 | 科技職涯能力結構分析：以 O\\\*NET 建立職涯能力地圖 |

| 組員姓名 | 廖文瑜 |

| 學號 | 11311248 |

| 課程名稱 | 大數據資料分析 |

| 使用工具 | Python、pandas、NumPy、scikit-learn、matplotlib、adjustText、O\\\*NET Database |

| Colab 連結 | https://colab.research.google.com/drive/1K7KJlNE8W7ILHa02sBjkmG4vf\_31KzFj?usp=sharing |



\---



\## 二、專題動機與研究問題



科技業常見的分類方式通常是直接以職稱區分，例如 Software Engineer、Data Scientist、Machine Learning Engineer、System Engineer 等。但這種分類方式容易停留在職稱表面，很難進一步說明不同科技職涯背後的基礎能力是否相似，以及哪些能力能區分不同方向。



因此，本專題使用 O\*NET Database 中的 Essential Skills 與 Abilities，將每個科技職業表示成一個能力向量，建立 Foundation Capability Space，並透過分群、降維、方向距離與能力角色分析，觀察科技職涯的能力結構。





本專題主要回答以下三個問題：



1\. 不同科技職涯背後需要的基礎能力是否有相同之處？又有哪些不同之處？

2\. 資料科學、演算法、系統、軟體工程等方向之間，能力結構是否接近？

3\. 哪些能力是多數科技職涯共同需要的通用核心？哪些能力較能區分不同職涯方向？



\---



\## 三、資料來源與分析範圍



\### 3.1 資料來源



本專題使用 O\\\*NET text database。程式會自動下載 O\\\*NET 資料庫 zip 檔，並讀取以下資料表：



\- `Occupation Data.txt`

\- `Essential Skills.txt`

\- `Abilities.txt`



其中，`Essential Skills` 與 `Abilities` 是本專題建立 Foundation Capability Space 的主要資料來源。



\### 3.2 分析範圍



本專題主要分析科技相關職業，篩選條件包含：



\- O\\\*NET-SOC Code 以 `15-` 開頭的 Computer and Mathematical Occupations

\- O\\\*NET-SOC Code 以 `17-` 開頭，且職稱包含科技、系統、資料、數學、最佳化等關鍵字的工程類職業





\---



\## 四、研究方法

本專題的分析流程分為三個部分：首先建立職業－能力矩陣，並使用 KMeans 與 PCA 觀察科技職業在能力空間中的分布；接著依照職稱關鍵字建立 Career Directions，計算不同方向 centroid 之間的 cosine distance；最後以 universality score 與 specialization score 分析各項能力在不同科技方向中的角色。





\### 4.1 建立 Foundation Capability Space



程式會先將 Essential Skills 與 Abilities 整理成長格式資料表，並只保留 O\*NET 中代表能力重要程度的 Importance scale（重要性分數）。接著建立 occupation-capability matrix（職業－能力矩陣）。



矩陣概念如下：



| occupation | capability 1 | capability 2 | capability 3 | ... |

|---|---:|---:|---:|---:|

| Software Developer | 4.1 | 3.8 | 3.7 | ... |

| Data Scientist | 4.2 | 4.5 | 4.3 | ... |

| Systems Analyst | 3.9 | 3.5 | 3.8 | ... |



每一列代表一個職業，每一欄代表一項能力，每一格代表該能力對該職業的重要性分數。



接著使用 `StandardScaler` 將能力分數標準化，讓每個 capability 在分析中具有較公平的尺度。



\---



\### 4.2 KMeans Clustering



為了回答 RQ1，本專題使用 KMeans 對職業能力向量進行探索式分群。程式會在內部比較不同的 k 值，並選擇較合適的群數作為後續 PCA 圖中的 cluster 標籤。





\---



\### 4.3 PCA 降維與主圖一：職業能力空間分布圖



由於原始能力空間是高維度資料，不容易直接觀察，因此本專題使用 PCA 將職業能力向量投影到二維平面。



PCA 圖的解讀方式如下：



\- 每個點代表一個科技職業。

\- 兩個點越接近，通常代表它們在主要能力變異方向上的結構越相似。

\- 不同顏色代表 KMeans 分出的不同 cluster。

\- 圖上的文字標籤只標出距離中心較遠、較有代表性的職業，避免整張圖文字過多。





\---



\### 4.4 Direction Distance 與主圖二：職涯方向距離熱圖



為了回答 RQ2，本專題使用 Career Directions 作為比較不同科技方向能力結構所設定的解讀標籤。這些方向可以用來理解能力空間中的職涯方向關係，但它們不是拿來決定 KMeans 分群。



本專題使用四個主要方向：



| Career Direction | 說明 |

|---|---|

| Software Engineering | 軟體開發、系統設計與產品實作 |

| Data / AI | 資料處理、機器學習、模型分析與資料驅動決策 |

| Algorithms / Quantitative Computing | 演算法、最佳化、統計、數值方法與量化問題求解 |

| Systems / Infrastructure | 網路、雲端、平台、系統管理與基礎架構 |





程式會先計算每個方向的能力中心點，也就是 centroid，再使用 cosine distance 計算不同方向之間的距離。



Cosine distance 的解讀方式如下：



\- 距離越小：兩個方向的能力結構越相似。

\- 距離越大：兩個方向的能力結構差異越明顯。





\---



\### 4.5 Capability Role Analysis 與主圖三：能力角色象限圖



為了回答 RQ3，本專題將 capability 依照兩個指標分析：



| 指標 | 意義 |

|---|---|

| universality score | 該能力在不同方向中的平均重要性 |

| specialization score | 該能力在不同方向中的差異程度 |



如果一項能力平均分數高，而且在不同方向之間差異小，代表它可能是 Universal Core。  

如果一項能力在不同方向之間差異大，代表它可能較能區分不同職涯方向。



能力角色大致分為：



| 角色 | 意義 |

|---|---|

| Universal Core | 多數科技方向都需要的通用核心能力 |

| Specialized Differentiator | 重要且能區分不同方向的專精能力 |

| Niche Differentiator | 偏特定方向需要的區辨能力 |

| Peripheral / Supporting | 較偏輔助性的能力 |





\---



\## 五、分析結果與討論



\### 5.1 RQ1：科技職涯在能力空間中的分布

> Q : 科技職涯是否會依照基礎能力需求呈現可解讀的分布？



!\[pca foundation by cluster](https://hackmd.io/\_uploads/HktFrNt-zg.png)





圖一使用 PCA 將科技職業的高維能力資料投影到二維平面中，並搭配 KMeans 分群結果呈現職業之間的能力相似性。每個點代表一個職業，顏色代表 KMeans 根據能力特徵分出的群組。



從圖中可以看到，科技職業大致被分成兩群。Cluster 0 主要包含軟體開發、資料、數學、統計與分析相關職業，例如 Software Developers、Computer Programmers、Web Developers、Mathematicians、Statisticians、Operations Research Analysts 等。Cluster 1 則較多包含系統、網路與工程應用相關職業，例如 Network and Computer Systems、Telecommunications Engineering、Microsystems Engineers、Solar Energy Systems Engineers 等。



這表示科技職涯雖然同屬科技相關領域，但仍能依照基礎能力需求觀察到不同類型的能力結構。



\---



\### 5.2 RQ2：不同 Career Directions 的能力距離

> Q : 不同科技職涯方向在能力結構上有多接近？



!\[direction distance foundation](https://hackmd.io/\_uploads/SkA\_r4FWfe.png)





圖二用 cosine distance 比較不同職涯方向之間的能力距離。距離越小，代表兩個方向的能力結構越相似；距離越大，代表能力需求差異越明顯。



從圖中可以看到，Software Engineering 和 Data / AI 的距離最小，數值為 0.50，表示這兩個方向在基礎能力需求上最接近。這可能是因為兩者都涉及程式設計、問題分析與運算思維等能力。



比較意外的是，Data / AI 和 Algorithms / Quantitative Computing 的距離為 1.44，並沒有像直覺中那樣接近，表示兩者雖然都和科技分析有關，但在能力結構上仍有差異。而 Software Engineering 和 Algorithms / Quantitative Computing 的距離最大，數值為 1.75，代表這兩個方向雖然都屬於科技職涯，但能力需求差異最明顯。



因此，圖二可以幫助我們從能力距離的角度理解不同 Career Directions 之間的相對關係，而不是單純依職稱名稱判斷職涯是否相近。



\---



\### 5.3 RQ3：通用核心能力與專精區辨能力

>Q : 哪些能力是多數科技職涯共同需要的核心能力，哪些能力比較能區分不同職涯方向 ？



!\[capability role quadrant](https://hackmd.io/\_uploads/r1HOrVKbfg.png)





圖三以 universality score 與 specialization score 分析能力角色。縱軸代表能力在不同方向中的平均重要性，橫軸代表能力在不同方向之間的差異程度。



結果顯示，Critical Thinking、Oral Comprehension、Written Comprehension、Deductive Reasoning 等能力位於左上方，表示它們平均重要性高，且在不同方向之間差異較小，因此可視為多數科技職涯共同需要的通用核心能力。



Mathematics、Mathematical Reasoning、Number Facility 等能力則位於右上方，表示這些能力不只具有一定重要性，也在不同方向之間呈現較明顯差異，因此較能作為區分特定科技方向的能力特徵。







\---



\## 六、主要語法解析與討論



\### 6.1 `Path` 與資料夾管理



```python

DATA\_DIR = Path("data/onet")

ZIP\_PATH = DATA\_DIR / "onet\_30\_3\_text.zip"

EXTRACT\_DIR = DATA\_DIR / "onet\_30\_3\_text"

```



程式使用 `pathlib.Path` 管理檔案路徑。這種寫法比直接用字串組合路徑更清楚，也比較不容易因作業系統差異而出錯。



\---



\### 6.2 `ensure\_dirs()`



```python

def ensure\_dirs() -> None:

&#x20;   DATA\_DIR.mkdir(parents=True, exist\_ok=True)

&#x20;   FIGURE\_DIR.mkdir(parents=True, exist\_ok=True)

```



這個函式負責建立必要資料夾。`parents=True` 代表如果上層資料夾不存在，會一起建立；`exist\_ok=True` 代表資料夾已存在也不會報錯。



\---



\### 6.3 `clean\_text()`



```python

def clean\_text(x: object) -> str:

&#x20;   if pd.isna(x):

&#x20;       return ""

&#x20;   return re.sub(r"\\s+", " ", str(x)).strip()

```



這個函式用來清理文字資料。它會先處理缺失值，再把多個空白、換行或 tab 轉成單一空格，最後去掉前後空白。



\---



\### 6.4 pandas 資料讀取



```python

pd.read\_csv(path, sep="\\t", encoding="utf-8", dtype=str, low\_memory=False)

```



雖然函式名稱是 `read\_csv()`，但只要指定 `sep="\\t"`，就可以讀取以 tab 分隔的文字檔。`dtype=str` 可以避免職業代碼被 pandas 誤判成數字。



\---



\### 6.5 建立 Pivot Table



```python

matrix\_raw = foundation\_long.pivot\_table(

&#x20;   index=\["soc\_code", "occupation\_title"],

&#x20;   columns="capability\_full",

&#x20;   values="data\_value",

&#x20;   aggfunc="mean",

)

```



這段將 long table 轉成 matrix。每一列是職業，每一欄是能力，每格是能力重要性分數。這是後續 KMeans、PCA 與 distance analysis 的基礎。



\---



\### 6.6 StandardScaler



```python

matrix\_scaled = pd.DataFrame(

&#x20;   StandardScaler().fit\_transform(matrix\_raw),

&#x20;   index=matrix\_raw.index,

&#x20;   columns=matrix\_raw.columns,

)

```



`StandardScaler` 會將每個能力欄位標準化，使其平均值約為 0、標準差約為 1。這樣可以避免某些能力因分數尺度或分布差異而過度影響 KMeans 與 PCA。



\---



\### 6.7 KMeans 與 群數選擇



```python

labels = KMeans(

&#x20;   n\_clusters=k,

&#x20;   random\_state=RANDOM\_STATE,

&#x20;   n\_init=30,

).fit\_predict(matrix\_scaled)

```

KMeans 用來將職業依照能力結構分群。程式會在 `k = 2` 到 `k = 8` 中測試不同群數，並使用 silhouette score 評估分群品質，同時檢查最小群集大小，避免選到只有極少數職業的小群。最後選出較合適的 `best\_k` 作為 PCA 圖中的 cluster 標籤。







\---



\### 6.8 PCA



```python

pca = PCA(n\_components=2, random\_state=RANDOM\_STATE)

coords = pca.fit\_transform(matrix\_scaled)

```



PCA 用來將高維能力資料壓縮到二維，方便視覺化。需要注意的是，PCA 圖只是高維資料的投影，不應過度解讀單一平面距離。



\---



\### 6.9 Cosine Distance



```python

distance = cosine\_distances(centroid\_df.values)

```



Cosine distance 用來衡量不同 career direction centroid 的方向差異。距離越小，代表兩個方向的能力結構越相似。



\---



\### 6.10 Capability Role Classification



程式根據 `universality\_score` 與 `specialization\_score` 將能力分為不同角色。分類時使用分位數作為門檻，例如前 30% 的 `universality\_score` 代表平均重要性較高，前 30% 的 `specialization\_score` 代表方向差異較明顯。



概念上：



\- 高 universality、低 specialization：通用核心能力

\- 高 universality、高 specialization：重要且具有方向區辨性的能力

\- 高 specialization、但 universality 較低：偏特定方向的區辨能力

\- 低 universality、低 specialization：輔助能力



這使分析能進一步討論「能力在職涯結構中扮演什麼角色」。



\---



\## 七、執行方式與程式流程



\### 7.1 執行方式





本專題主要在 Google Colab 中執行。由於圖表標籤調整需要使用 `adjustText`，因此先安裝此套件：



```python

!pip install adjustText

```

安裝完成後，依序執行 Colab 中的程式碼區塊即可完成分析。





\### 7.2 程式流程



程式主要流程如下：



1\. 下載並解壓縮 O\\\*NET 資料

2\. 讀取職業資料、必要技能與能力資料

3\. 篩選科技相關職業

4\. 建立職業與能力矩陣

5\. 執行 KMeans、PCA、方向距離與能力角色分析

6\. 輸出三張主要分析圖表



\---



\### 7.3 主要輸出檔案



本專題會輸出三張主圖：



```text

outputs\_main\_figures/

└── figures/

&#x20;   ├── pca\_foundation\_by\_cluster.png

&#x20;   ├── direction\_distance\_foundation.png

&#x20;   └── capability\_role\_quadrant.png

```







\---



\## 八、心得與反思



這次專題讓我理解到，資料分析不只是把資料丟進模型，而是需要先想清楚研究問題、資料結構與分析邏輯。從 O\*NET 資料建立能力矩陣的過程中，我學到如何將原始資料整理成適合分析的形式，並進一步使用 KMeans、PCA 與 cosine distance 觀察職涯之間的關係。



我原本較習慣用職稱理解科技職涯，但這次分析讓我發現，從能力結構觀察可以得到更細緻的結果。不同科技方向之間既有共同的基礎能力，也有能區分方向差異的能力特徵。



此外，這次實作也讓我練習將 pandas 資料整理、scikit-learn 模型與視覺化圖表整合成完整流程。比起單純呼叫套件，更重要的是理解每一步為什麼要做，以及結果可以如何被合理解讀。



\---



\## 九、限制與未來改進



本專題仍有一些限制：



1\. Career Directions 是用職稱關鍵字標記，因此分類仍有近似性。

2\. O\\\*NET 描述的是職業資料，不一定完全等於即時職缺市場需求。

3\. PCA 是二維投影，無法保留所有高維能力結構。

4\. KMeans 分群是探索性方法，不代表科技職涯只能分成某幾類。





未來可以加入即時職缺資料，例如 104、LinkedIn 或其他 job posting 資料，進一步比較 O\\\*NET 職業能力資料與實際市場需求是否一致。也可以改用職業描述、工作任務或技能文字進行更細緻的文本分析，減少單純依靠職稱關鍵字分類所造成的限制。







