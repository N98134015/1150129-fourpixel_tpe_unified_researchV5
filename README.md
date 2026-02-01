# Four-Pixel TPE 圖像加密研究整合平台 V2：3px 與 4px 演算法深度剖析（含 MCML/IJ-CML 與審稿回應實驗管線）

> 專案名稱：`fourpixel_tpe_unified_research_V2`  
> 目標讀者：高年級大學生／研究新生（具備基本 Python、影像處理、機率統計與密碼學概念）  
> 研究主題：**Thumbnail-Preserving Encryption (TPE)** 與其核心元件 **Sum-Preserving Encryption (SPE)** 的 3px 與 4px 變體比較  
> 本平台宗旨：把「核心加解密 + 多種混沌/PRNG + 指標計算 + 參數化批次實驗 + 圖表輸出 + 審稿回應輔助」整合到同一套可重現程式碼

---

## 摘要（先用一段話抓住研究全貌）

本研究關注的 TPE（縮圖可見加密）是一種**刻意保留低解析度預覽（thumbnail）**的影像加密：密文在視覺上像雜訊，但在「以區塊平均值形成的縮圖」層級仍能保留粗略輪廓，用於瀏覽、索引或監控等需求。

Four-Pixel TPE 的核心是 SPE（和值保留加密）：在小像素群組（3 或 4 個像素）內做**可逆擾動**，並保證群組像素總和不變。因為縮圖像素通常是區塊均值（總和 / 面積），所以只要每個區塊的像素和被保留，縮圖就會被保留。

本整合專案的目標不是「再寫一次論文」，而是建立一個**統一比較框架**，讓你可以在同一條實驗管線中切換：

- **SPE 模式**：3px vs 4px  
- **混沌/PRNG**：Logistic（基準）/ CML / MCML / IJ-CML / ChaCha20  
- **seed/金鑰排程策略**：fixed / continuous / per_block  
- **區塊大小**：8 / 16 / 32 / 64（或自行指定）

並輸出一組完整指標（Entropy、Correlation、Histogram χ²、NPCR/UACI（global/local/diff）、Key Sensitivity、Thumbnail leakage、Runtime、Robustness curves），以回應審稿意見中對「Logistic 不安全、擴散不足、縮圖洩漏、實用穩健性」等疑慮。

---

## 0. 事實檢查與資料邊界（Fact-check Thinking）

### 0.1 我「確實用到」且可直接查核的資料來源

本 repo 內建（`docs/pdfs/`）並已實際解析的 PDF：

- `FourPixel Sum Preserving Encryption.pdf`：論文手稿（算法背景、指標章節、3px/4px對比敘述、4px SPE 的分段公式與推導）
- `Reviewer Comments.pdf`：期刊審稿與編輯意見（重點關切：1D Logistic 的安全性、縮圖洩漏、擴散性、實驗完整性等）
- `1150124-論文修改與回應策略(第一版中文).pdf` 與 `1150123-論文修改與回應策略(第一版).pdf`：逐點回應 52 條審查意見的修改方向與新增實驗規劃
- `1150124-程式碼功能與審查意見對應分析.pdf`：將「統一參數搜尋實驗」與各審稿關切點對應（明確提到：global/local NPCR/UACI、robustness 的 noise/crop/JPEG、4px 密文採 int16 並用 `--robust-cipher-as-u8` 模擬 8-bit 傳輸）

本 repo 的程式碼來源（可直接查核）：

- 你提供的「前一天最後執行版本」Python 程式：`spe_core.py / tpe.py / keystream.py / metrics.py / cli.py` 與 `experiments/*.py`  
  這些檔案構成了本 repo 的主幹；我做的工作是**系統化封裝、補齊缺漏模組（`io_utils.py`）、把論文/審稿要求的指標補齊並寫入實驗管線**。

### 0.2 我「沒有足夠資料」可以直接驗證的部分

使用公開網路（含一般 GitHub 網頁）無法檢索到你列出的四個 repo（推測為私有或未被索引），因此本 repo 無法做到：

- 逐 commit / tag 的歷史考古與差異比對
- 直接搬運 `patch_gpu_cudaV1` 的 CUDA kernel（若要 GPU 版，需要你另外提供 kernel 檔或以 zip 匯入）

因此本 README 中「研究演進圖」是以：
1) repo 命名、2) 你提供的實際可執行程式、3) PDF 文件中對 `fourpixel_tpe_unified_mcml_full_plot_compare_v2` 的描述  
所做的**有根據重建**。若你後續提供四個 repo 的完整匯出（或開放可讀權限），我可以進一步把 GPU 與舊版腳本完整整合。

---

## 1. 研究歷程與專案模組解構

### 1.1 四個 repo 的「技術標籤」與研究階段定位（基於可查核資訊）

> 下列標籤是為了幫新加入的同學快速建立「研究地圖」。若某 repo 細節目前無法由程式/文件驗證，會明確標註。

1. **`N98134015/1140918`（奠基階段：算法原型 / SPE 核心推導與驗證）**  
   - 依據你提供的 `spe_core.py` 檔頭註記：4 個核心函式（3px/4px 的 encrypt/decrypt）是從 `1140918.ipynb` 擷取並保留。  
   - 技術標籤：**早期演算法原型 / SPE 核心公式實作與正確性驗證**

2. **`N98134015/1150124-fourpixel_tpe_patch_gpu_cudaV1`（效能突破：GPU 加速）**  
   - 技術標籤：**GPU 加速實作（CUDA）**  
   - 可查核程度：**不足**（本環境無法取到 repo 內容；本 repo 目前未內建 CUDA kernel）

3. **`N98134015/1150124-fourpixel_tpe_unified_mcml_full_plot_compareV1`（系統化評估框架建立）**  
   - 從命名推定：開始把 MCML 與 full plot compare 納入，形成「跑實驗 + 生圖表」的框架。  
   - 可查核程度：**部分**（本 repo 內建的實驗腳本已具備該精神，但無法與 V1 逐檔比對）

4. **`N98134015/1150124-fourpixel_tpe_unified_mcml_full_plot_compareV2`（增強型：全面參數搜尋 + 指標/視覺化強化）**  
   - `1150124-程式碼功能與審查意見對應分析.pdf` 明確描述 V2 的設計：全面參數搜尋、比較 3px/4px、block size、logistic/ChaCha20/MCML/IJ-CML、seed 重置策略，並輸出安全/魯棒性指標。  
   - 技術標籤：**綜合指標分析框架 V2 / 回應審稿導向的實驗自動化**

### 1.2 本 repo 的整合架構（你應該先看懂這張「模組地圖」）

```
fourpixel_tpe_unified_research_V2/
  src/fourpixel_tpe/              # 研究核心（可被 import）
    spe_core.py                   # SPE：3px/4px 的像素群組可逆「和值保留」加/解密
    keystream.py                  # 金鑰排程 & permutation（logistic/CML/MCML/IJ-CML/ChaCha20）
    tpe.py                        # Block-wise TPE：區塊切割 + permutation + SPE + 邊界區塊支援
    metrics.py                    # Entropy/Correlation/NPCR-UACI/PSNR/SSIM + global/local/diff 擴充
    io_utils.py                   # 讀寫/NPZ 儲存/preview/robustness 擾動（noise/crop/JPEG）
    cli.py                        # 一般使用者入口（加密/解密/儲存/預覽）
    __init__.py                   # 套件入口（version, exports）

  experiments/                    # 實驗與論文圖表生產線（可直接執行）
    run_comprehensive_experiment.py  # 參數搜尋主腳本：輸出一組 CSV（security/thumbnail/cpa/keysens/robustness/runtime）
    benchmark_runtime.py             # 與 AES/ChaCha20 等 baseline 的 runtime 比較（研究用途）
    plot_all_figures.py              # 生圖總入口（轉呼叫 experiments/_legacy/*.py）
    generate_response_letter.py      # 依 mapping 產生「審稿回應草稿骨架」
    _legacy/                        # 圖表腳本（保持 CLI 穩定、避免 repo root 雜亂）

  docs/
    pdfs/                          # 你提供的論文/審稿/回應策略文件（避免分散）
    response_mapping_52.json        # 52 條 comment 的證據對應表（模板，可自行完善）

  tests/                           # 單元測試：round-trip 正確性、block sum 保留等
```

---

## 2. 技術核心深度剖析（教授式講解：先把概念建起來）

### 2.1 TPE 的「縮圖保留」本質：你在保留什麼？你在洩漏什麼？

- 把影像切成 `b×b` 區塊（block）。
- 縮圖常用做法：每個 block 取平均值（或總和）作為一個縮圖像素。
- 若加密保證每個 block 的像素總和不變：  
  **block mean（平均）不變 → thumbnail 不變**。

這也是審稿者關切的重點之一：  
> 「thumbnail leakage」不是 bug，而是 TPE 的設計 trade-off。你必須量化它、界定它、並說明你的安全目標。

本 repo 的做法是**把洩漏當成一個可量測指標**：  
我們計算 plaintext thumbnail 與 ciphertext thumbnail 的 PSNR/SSIM（`thumbnail_mean.csv`），並且在 CPA 測試中也輸出 thumbnail SSIM 作為洩漏 proxy。

---

### 2.2 Four-Pixel / Three-Pixel SPE：和值保留加密的核心思想

SPE（Sum-Preserving Encryption）的目標是：

- 在像素群組內做可逆變換（加密/解密）
- 變換前後群組像素值之和不變

本 repo 在 `src/fourpixel_tpe/spe_core.py` 提供四個核心函式（來源註記：由 1140918 原型抽出）：

- `encrypt_block_3pixel`, `decrypt_block_3pixel`
- `encrypt_block_4pixel`, `decrypt_block_4pixel`

並提供對一個 block（flatten 後）以 3 或 4 為步長處理的 wrapper：

- `spe_encrypt_3px_block` / `spe_decrypt_3px_block`（輸入/輸出皆 uint8）
- `spe_encrypt_4px_block` / `spe_decrypt_4px_block`（4px 輸出 int16，解密回 uint8）

> **重要：4px 為何是 int16？**  
> 在 `1150124-程式碼功能與審查意見對應分析.pdf` 中明確指出：四像素密文默認為 16 位帶符號，原因是某些像素和運算會超出 8-bit 範圍，為了避免截斷造成不可逆失真，因此需用 int16 儲存。

---

### 2.3 Block-wise TPE：把「permutation」與「SPE」串成縮圖保留加密

在 `src/fourpixel_tpe/tpe.py` 的 `encrypt_image`/`decrypt_image` 中，整體流程可用以下 pseudo-code 表示：

```
for each block B in image (ceil-tiling, border blocks allowed):
  k  = key_schedule(block_index)
  π  = permutation_indices(block_size = |B|, block_index, k)

  B_flat = flatten(B)
  B_perm = B_flat[π]                  # 先置亂（提高擴散與去相關）
  C_perm = SPE_Encrypt(B_perm, k)      # 以 3px 或 4px SPE 對群組做和值保留擾動
  C_flat = C_perm[π^{-1}]              # 再把結果放回原位置（保留 block 的空間結構）
  write C_flat back to cipher image
```

**這樣做的效果是：**

- 因為 SPE 是和值保留，所以 block 的總和保持不變 → block mean 不變 → thumbnail 可被保留。
- 因為 block 內先做 permutation，SPE 作用的像素鄰近關係被打亂，可顯著降低水平/垂直/對角相關性。

---

### 2.4 金鑰排程與混沌序列：Logistic → CML/MCML/IJ-CML → ChaCha20

審稿意見與回應策略文件一再強調：  
**1D Logistic map 已被視為不符合現代密碼安全標準，需要升級或給出嚴格理由。**

本 repo 在 `src/fourpixel_tpe/keystream.py` 把「產生金鑰序列」與「產生 permutation 序列」抽象成兩個工廠函式：

- `make_key_schedule(kind, cfg)`：輸出每個 block 的 key（0~255）
- `make_permutation(kind, cfg)`：輸出每個 block 的 permutation 與 inverse permutation

支援的 kind（依程式碼註解與審稿回應文件）包含：

- `logistic`：基準（baseline）
- `cml`, `mcml`, `ijcml`：高維耦合映射格子（用於回應「更強混沌」的要求）
- `chacha20`：標準密碼 PRNG（用於回應「使用強 PRNG 時是否仍有效」）

同時支援三種 seed/key 生成策略：

- `fixed`：每個 block 都使用相同 seed（對照/消融用，通常不建議）
- `per_block`：每個 block 重新同步種子（可用於檢驗「局部擴散」）
- `continuous`：跨 block 延續狀態（常用於加強跨區塊擴散）

這三種策略正對應 `1150124-程式碼功能與審查意見對應分析.pdf` 中對「全球/局部擴散」的敘述。

---

## 3. 3px vs 4px：核心比較與你應該怎麼讀結果

### 3.1 兩者共同點（先建立公平比較前提）

- 都屬於 block-wise TPE：以 `b×b` 區塊為單位處理。
- 都使用 permutation（置亂）+ SPE（和值保留）組合，並可選擇不同的 chaotic/PRNG。
- 在「理想無失真傳輸」下，**decrypt 必須還原原圖像素（bit-exact）**。本 repo 的 `tests/` 已驗證 round-trip 正確性。

### 3.2 關鍵差異（你要會講出「差在哪裡」）

| 面向 | 3px SPE | 4px SPE |
|---|---|---|
| 群組大小 | 3 像素為一組 | 4 像素為一組 |
| 密文儲存型態 | uint8 | int16（避免溢位/截斷造成不可逆） |
| 「群組整除」問題 | 若 block 的像素數不是 3 的倍數，會有 residual pixels（本 repo 的 wrapper 會保留尾端像素不加密） | 若 block 像素數是 4 的倍數（例如 8×8=64），可完全無殘留 |
| 審稿導向論述 | 作為對照基準 | 主打方案；在審稿回應文件中多處以 4px 的優勢作說明 |

> **可查核推論（需你後續用更多圖片驗證統計穩健性）：**  
> 若 block_size=8，因為 8×8=64，64 mod 3 = 1，3px 會在每個 block 留下一個「不參與 SPE 的像素」（wrapper 直接保留），這可能導致更顯著的局部洩漏或特徵殘留；而 4px 在此設定下沒有殘留。

### 3.3 你應該看的指標（以及它們在本 repo 中的位置）

1) **安全性（Security）**  
對照檔案：`security_mean.csv`

- Shannon Entropy（資訊熵）：`Entropy`
- 鄰近像素相關係數（水平/垂直/對角）：`Corr_H`, `Corr_V`, `Corr_D`
- 直方圖均勻性（χ² 與 p-value）：`hist_chi_square`, `hist_chi_pvalue`
- plaintext vs cipher_preview 的可見擾動：`disrupt_psnr`, `disrupt_ssim`

2) **差分分析（Differential / CPA-style probe）**  
對照檔案：`cpa_mean.csv`

- `cpa_npcr_global`, `cpa_uaci_global`：整張圖 global diffusion
- `cpa_npcr_local`, `cpa_uaci_local`：只看「包含被改動像素」的那個 block（local diffusion）
- `cpa_npcr_diff`, `cpa_uaci_diff`：global − local，用於量化跨區塊擴散增強（continuous vs per_block）

> 注意：這裡的 local 定義採用 block 限定，對齊 `tpe.py` 的 ceil-tiling block 切割方式。

3) **金鑰敏感度（Key Sensitivity）**  
對照檔案：`keysens_mean.csv`

- `keysens_npcr`, `keysens_uaci`：key 只改 1-bit 時，密文差異是否接近隨機（理想：NPCR 接近 99.6%、UACI 接近 33%）

4) **縮圖洩漏（Thumbnail leakage）**  
對照檔案：`thumbnail_mean.csv`

- `thumb_psnr`, `thumb_ssim`：plaintext thumbnail vs cipher thumbnail 的相似度（理想：SSIM 越接近 0 越好）

5) **效能（Performance）**  
對照檔案：`runtime_mean.csv`（或 `benchmark_runtime.py`）

- `encrypt_ms`, `decrypt_ms`：每張圖加/解密時間（ms）
- `benchmark_runtime.py` 可與 AES/ChaCha20 baseline 對照（研究用途）

6) **魯棒性（Robustness：對非惡意失真容錯）**  
對照檔案：`robustness_mean.csv`

- 擾動類型：Gaussian noise / salt&pepper / center crop / JPEG round-trip
- 指標：解密後的 PSNR/SSIM

---

## 4. 如何使用本整合專案（新同學上手指南）

### 4.1 環境設定

建議使用 Python 3.10+：

```bash
cd fourpixel_tpe_unified_research_V2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 快速示範：加密 → 解密 → 檢查一致性

```bash
# 假設你有 images/astronaut.png
python -m fourpixel_tpe.cli encrypt \
  -i images/astronaut.png \
  -o out/cipher_astronaut.npz \
  --preview out/cipher_astronaut_preview.png \
  --spe-mode 4px --block-size 16 \
  --key-kind mcml --perm-kind ijcml \
  --key-mode continuous --perm-seed-mode continuous \
  --master-key-hex $(python -c "print('00'*32)")

python -m fourpixel_tpe.cli decrypt \
  -i out/cipher_astronaut.npz \
  -o out/dec_astronaut.png \
  --spe-mode 4px --block-size 16 \
  --key-kind mcml --perm-kind ijcml \
  --key-mode continuous --perm-seed-mode continuous \
  --master-key-hex $(python -c "print('00'*32)")
```

> 4px 會把 raw cipher（int16）存成 `cipher.npz`，避免 8-bit 格式截斷造成不可逆。

### 4.3 一鍵跑「全面參數搜尋」並產生 CSV（審稿回應導向；預設即包含 runtime/robustness，必要時可用 --skip-* 關閉）

```bash
python experiments/run_comprehensive_experiment.py \
  --input-dir images \
  --out-dir out/grid_run \
  --master-key-hex $(python -c "print('00'*32)")
```

輸出檔案（在 `out/grid_run/`）：

- `security.csv`, `security_mean.csv`
- `thumbnail.csv`, `thumbnail_mean.csv`
- `cpa.csv`, `cpa_mean.csv`
- `keysens.csv`, `keysens_mean.csv`
- `robustness.csv`, `robustness_mean.csv`
- `runtime.csv`, `runtime_mean.csv`

### 4.4 生圖（論文/回應信常用）

```bash
# robustness curves
python experiments/plot_all_figures.py robustness --in-dir out/grid_run --out-dir out/grid_run/fig_robust

# paper-style summary plots
python experiments/plot_all_figures.py paper --in-dir out/grid_run --out-dir out/grid_run/fig_paper

# security summary plots
python experiments/plot_all_figures.py security --grid-dir out/grid_run --out-dir out/grid_run/fig_security
```

---

## 5. 回應審稿意見：本 repo 對「52 條評論」的工程化對應

你提供的中文回應策略文件指出：你已逐點回應 52 條意見，並新增多項實驗（更強混沌、擴充指標、robustness 等）。  
本 repo 把這件事「工程化」成兩個機制：

1) `experiments/run_comprehensive_experiment.py`：用參數搜尋一次產出所有指標 CSV。  
2) `experiments/generate_response_letter.py`：用一份 mapping 檔產生 response letter 骨架，並自動檢查證據檔是否存在。

### 5.1 生成 Response Letter 骨架（會標示 FOUND/MISSING）

```bash
python experiments/generate_response_letter.py --grid-dir out/grid_run
```

輸出：`out/grid_run/Response_Letter.md`

### 5.2 mapping 檔如何使用

- 檔案：`docs/response_mapping_52.json`
- 目前版本是「可執行的模板」：每一條 comment 都給出一組建議證據（CSV/圖表 pattern）
- 你可以把每一條 reviewer 原文貼回去，並把 evidence 改成你論文中對應的 Figure/Table 編號與檔名

---

## 6. 研究延伸與下一步（建議研究新生可以做的事情）

### 6.1 GPU 加速（對應 patch_gpu_cudaV1）

目前 repo 尚未內建 CUDA kernel。若你能提供 `patch_gpu_cudaV1` 的 kernel 或可讀 repo，本平台可採取以下整合路徑：

- 把 4px SPE block kernel 做成 `gpu/` 子模組（CUDA / CuPy RawKernel / Numba CUDA）
- 在 `tpe.encrypt_image` 中提供 `backend="cpu"|"gpu"` 切換
- 在 `benchmark_runtime.py` 中加入 GPU vs CPU 的公平 benchmark

### 6.2 更嚴格的安全性驗證

- 擴充到更多影像資料集與多尺寸統計（避免只看單一圖片）
- 加入更明確的 threat model（例如：CPA、KPA、Chosen-ciphertext 的可行性討論）
- 與其他輕量影像加密法做比較（而不只 3px baseline）

### 6.3 更完整的「縮圖洩漏」分析

目前用 block-mean thumbnail 的 PSNR/SSIM 做量化指標。你可以再做：

- 以低頻 DCT/FFT 能量泄漏作為替代或補充指標
- 以 downstream task（例如分類或檢索）量化 thumbnail 泄漏的實際危害

---

## 參考資料（本 repo 已內建於 docs/pdfs/）

1. FourPixel Sum Preserving Encryption.pdf（論文手稿）
2. Reviewer Comments.pdf（審稿意見）
3. 1150124-論文修改與回應策略(第一版中文).pdf（中文回應策略）
4. 1150123-論文修改與回應策略(第一版).pdf（英文回應策略）
5. 1150124-程式碼功能與審查意見對應分析.pdf（程式/實驗與審稿對應）
