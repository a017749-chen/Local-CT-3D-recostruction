# 本機 nnU-Net v2 肝臟與腫瘤 3D 重建專案 (`liver-3d-nnunet`)

本專案整合 **`a017749-chen/nnunet`**（`nnunetv2 2.5.2` + `geometry_guard.py` 幾何保護）與**本地去識別化 + 3D Marching Cubes + Plotly WebGL 互動式重建管線**，可完全於本機離線執行。

---

## 核心架構

1. **本地去識別化 (`liver3d/deidentify.py`)**
   - 支援 **DICOM 資料夾**、**NIfTI (`.nii` / `.nii.gz`)**、以及 **2D CT 切片圖檔 (`.jpg` / `.png`)**。
   - 自動清除 DICOM 病患標籤、NIfTI header metadata、以及 2D 切片邊角燒錄文字／檢查床／EXIF，並產出 `deidentification_audit.json`。
2. **分割引擎 (`liver3d/models.py`)**
   - **TotalSegmentator CT 模式 (`engine="totalsegmentator"`，預設適用於 DICOM / NIfTI CT)**：支援 `liver_combo`（肝臟・腫瘤・膽囊・門脈/肝內血管・IVC・主動脈）、`total` / `total_fast`、`liver_vessels`、`liver_lesions`、`liver_segments`（Couinaud S1–S8），本機 CUDA GPU 自動加速、權重隔離儲存於 `models/totalsegmentator/`，並預設停用遠端使用統計回報。
   - **nnU-Net v2 模式 (`engine="nnunet"`)**：支援自動下載並快取 `Xunqi/nnunet_segment_model` 預訓練權重（`liver_segment`、`livertumor_segment`、`couinaud_segment` 等），於本機 NVIDIA CUDA GPU（或 CPU）執行推論，並透過 `geometry_guard.require_same_grid` 嚴格驗證輸出遮罩與輸入影像網格完全一致。
   - **8-bit 影像快速重建模式 (`engine="heuristic_8bit"`)**：針對無原始 DICOM HU 數值的 8-bit 窗位化 JPEG/PNG 切片提供脊椎・實質自動校準的多器官／腫瘤／膽囊／血管重建。
3. **3D 重建與互動檢視 (`liver3d/reconstruct.py`)**
   - Z 軸各向同性升採樣 + 高斯平滑 + `Marching Cubes` 物理毫米網格萃取。
   - 輸出離線獨立互動式 3D WebGL (`3d_liver_tumor_viewer.html`)、量化摘要 (`reconstruction_summary.json`) 與標準 NIfTI 標籤檔 (`segmentation_labels.nii.gz`)。
4. **人工覆核後匯出至 LUS-Ablation 3D 規劃器 (`liver3d/lus_export.py`)**:
   - 完成分割並於 3D WebGL 檢視器人工確認無誤（勾選覆核確認或 CLI 傳入 `--reviewed`）後，可匯出不含 CT 像素之 `liverplan/anatomy-rle-1` (`.lpanatomy.json`) 至 `lus-ablation-planner` 進行腹腔鏡超音波模擬與進針規劃。
   - **重要聲明**：本橋接僅傳送去識別化二值幾何遮罩，不提供影像配準或臨床安全保證，不得直接用於臨床診斷或手術導航。

---

## 換新電腦一鍵安裝指南（New PC Setup）

1. **取得專案程式碼**
   ```powershell
   git clone https://github.com/a017749-chen/Local-CT-3D-recostruction.git
   cd Local-CT-3D-recostruction
   ```
2. **建立環境與安裝套件**
   - 直接雙擊 **`Install-Local-3D.cmd`**（或以 PowerShell 執行）：
     ```powershell
     # 自動安裝 uv、Python 3.12 .venv、nnU-Net v2、TotalSegmentator 與相應 GPU/CPU PyTorch
     powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_local_env.ps1

     # 若要同時預先下載 TotalSegmentator CT 肝臟／膽囊／血管／腫瘤權重（約 1.2 GB）
     powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_local_env.ps1 -DownloadWeights
     ```
   - 裝完後腳本會自動執行 `pytest tests tests_local -q` 與 `torch.cuda.is_available()` 檢查。
   - 亦可在無 GPU 的筆電／桌機加上 `-CpuOnly` 參數執行。

---

## 快速啟動

### 1. 圖形化本機網頁工作站（推薦）
雙擊 `Start-Local-3D.cmd`，或執行：
```powershell
.\.venv\Scripts\python.exe app.py
```
瀏覽器開啟 `http://127.0.0.1:5055` 即可輸入本機影像路徑、一鍵下載 HuggingFace 權重並檢視 3D 互動模型。

### 2. 命令列 (CLI) 執行
```powershell
# 8-bit 切片資料夾
.\.venv\Scripts\python.exe run_cli.py --input "C:\Antigravity\liver-3d-nnunet\images" --output ".\local_runs\case_images" --engine auto

# 真實 CT (DICOM 資料夾或 .nii.gz) 使用 TotalSegmentator + RTX 3060 GPU
.\.venv\Scripts\python.exe run_cli.py --input "D:\ct_dicom_folder" --output ".\local_runs\case_ct" --engine totalsegmentator --totalseg-task liver_combo --device cuda
```

### 3. 執行本機測試
```powershell
.\.venv\Scripts\python.exe -m pytest tests tests_local -q
```
